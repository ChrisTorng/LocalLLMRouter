#!/usr/bin/env python3
"""Local, config-driven OpenAI-compatible model router and launcher."""
from __future__ import annotations

import argparse
import contextlib
import copy
import fcntl
import errno
import hashlib
import http.client
import importlib.machinery
import importlib.util
import json
import logging
import math
import os
import pathlib
import re
import select
import shutil
import unicodedata
import signal
import socket
import socketserver
import subprocess
import sys
import termios
import threading
import tty
import time
import urllib.request
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit
from router_monitor import Telemetry, ResponseMetrics, snapshot, render, selection_line, status_lines, event_lines

LOG = logging.getLogger("local-llm-router")
MAX_REQUEST = 32 * 1024 * 1024
MAX_RESPONSE = 64 * 1024 * 1024
LOOPBACK = {"127.0.0.1", "::1", "localhost"}
RETRY_HINTS = ("out of memory", "cuda oom", "cuda error", "context length",
               "context_length_exceeded", "context window", "context size",
               "maximum context", "too many tokens", "prompt is too long",
               "prompt too long", "context overflow", "model worker is unavailable",
               "worker exited", "model not loaded", "server unavailable")
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class Blocked(RuntimeError):
    """A launcher safety constraint; never retry with another GPU allocation."""


class Retryable(RuntimeError):
    """Upstream failed before any semantic output was relayed."""


def local_url(url):
    u = urlsplit(url)
    if (u.scheme != "http" or u.hostname not in LOOPBACK or not u.port
            or u.username or u.password or u.query or u.fragment or u.path not in ("", "/")):
        raise ValueError("backend URLs must be plain loopback HTTP origins with a port")
    return u


def expand_path(value):
    return pathlib.Path(os.path.expandvars(os.path.expanduser(value))).resolve()


def argv(value):
    if not isinstance(value, list) or not value or not all(isinstance(x, str) and x for x in value):
        raise ValueError("commands must be nonempty arrays of strings")
    return [os.path.expandvars(os.path.expanduser(x)) for x in value]


class Config:
    def __init__(self, raw):
        self.raw = raw
        self.state_dir = expand_path(raw.get("state_dir", "~/.local/state/local-llm-router"))
        self.models = {}
        self.aliases = {}
        self.numbers = {}
        for item in raw.get("models", []):
            m = dict(item)
            ident = m["id"]
            if not isinstance(ident, str) or not ident or ident in self.models:
                raise ValueError("model IDs must be unique strings")
            local_url(m["base_url"])
            if int(m["context"]) <= 0:
                raise ValueError("model context must be positive")
            m["context"] = int(m["context"])
            m.setdefault("name", ident)
            m.setdefault("backend_model", ident)
            m.setdefault("vision", False)
            m.setdefault("tools", False)
            m.setdefault("image_tokens", 2048)
            m.setdefault("default_output", 8192)
            m.setdefault("driver", "legacy" if "legacy" in raw else "process")
            if m["driver"] not in ("legacy", "process"):
                raise ValueError("unknown driver")
            if m["driver"] == "legacy":
                if "legacy" not in raw or not m.get("legacy_model"):
                    raise ValueError("legacy models require a legacy adapter and legacy_model")
            else:
                argv(m["command"])
            cache = m.get("monitor_cache", {})
            if not isinstance(cache, dict) or set(cache) - {"ram_mib", "prefix_entries", "disk_path", "disk_mib"}:
                raise ValueError("invalid monitor_cache fields")
            for key in ("ram_mib", "prefix_entries", "disk_mib"):
                if key in cache and (type(cache[key]) is not int or cache[key] < 0):
                    raise ValueError("monitor cache capacities must be nonnegative integers")
            if "disk_path" in cache and not isinstance(cache["disk_path"], str):
                raise ValueError("monitor disk cache path must be a string")
            self.models[ident] = m
            for alias in m.get("aliases", []):
                if alias in self.aliases:
                    raise ValueError("duplicate model alias")
                self.aliases[alias] = ident
            if "number" in m:
                key = str(m["number"])
                if not key.isdecimal() or key == "0" or key in self.numbers:
                    raise ValueError("model number must be nonzero and unique")
                self.numbers[key] = ident
        if not self.models:
            raise ValueError("configure at least one model")
        self.profiles = {}
        for name, route in raw.get("profiles", {}).items():
            if not isinstance(route, list) or not route or len(set(route)) != len(route):
                raise ValueError("profiles require nonempty, unique ordered model IDs")
            if any(x not in self.models for x in route):
                raise ValueError("profile references unknown model")
            self.profiles[name] = tuple(route)
        self.numbered_profiles = raw.get("numbered_profiles", {})
        if not isinstance(self.numbered_profiles, dict):
            raise ValueError("numbered_profiles must map model numbers to Auto profiles")
        for number, profile in self.numbered_profiles.items():
            if number not in self.numbers or not isinstance(profile, str) or profile not in self.profiles:
                raise ValueError("numbered_profiles must reference configured numbers and profiles")
            if self.profiles[profile][0] != self.numbers[number]:
                raise ValueError("numbered Auto profile must start with its numbered model")
        self.current_profile = raw.get("current_profile")
        names = list(self.models) + list(self.aliases) + list(self.profiles)
        if self.current_profile:
            if self.current_profile not in names or "current" in names:
                raise ValueError("current_profile must reference an existing model, alias or profile without a current alias")
            names.append("current")
        self.selected_profile = raw.get("selected_profile")
        if self.selected_profile is not None:
            if self.selected_profile not in self.models and self.selected_profile not in self.profiles:
                raise ValueError("selected_profile must name a model or Auto profile")
            names.append("selected")
        if len(set(names)) != len(names):
            raise ValueError("model IDs, aliases and profile names cannot collide")
        self.max_attempts = int(raw.get("max_attempts", 2))
        if not 1 <= self.max_attempts <= 8:
            raise ValueError("max_attempts must be from 1 to 8")
        self.settle_after_unload = float(raw.get("settle_after_unload", 3))
        if not math.isfinite(self.settle_after_unload) or not 0 <= self.settle_after_unload <= 30:
            raise ValueError("settle_after_unload must be 0–30 seconds")
        self.resume_preflight_timeout = float(raw.get("resume_preflight_timeout", 5))
        if not math.isfinite(self.resume_preflight_timeout) or not 0 <= self.resume_preflight_timeout <= 30:
            raise ValueError("resume_preflight_timeout must be 0–30 seconds")
        for m in self.models.values():
            for key, maximum in (("settle_after_unload", 30), ("post_unload_timeout", 30)):
                if key in m and (not math.isfinite(float(m[key])) or not 0 <= float(m[key]) <= maximum):
                    raise ValueError(f"{key} must be 0–{maximum} seconds")
            if m.get("post_unload_preflight"):
                argv(m["post_unload_preflight"])
        self.timeout = float(raw.get("request_timeout", 600))
        self.max_sessions = max(1, min(10000, int(raw.get("max_sessions", 1000))))
        self.listen = raw.get("listen", {"host": "127.0.0.1", "port": 18086})
        if self.listen.get("host", "127.0.0.1") not in ("127.0.0.1", "localhost"):
            raise ValueError("HTTP listener must be loopback")
        if "legacy" in raw:
            argv(raw["legacy"]["command"])
            if not raw["legacy"].get("module") or not raw["legacy"].get("lock"):
                raise ValueError("legacy adapter requires module and lock")

    def resolve_choice(self, value, fixed=False):
        if value in self.numbers:
            return self.numbers[value] if fixed else self.numbered_profiles.get(value, self.numbers[value])
        ident = self.aliases.get(value, value)
        if ident not in self.models and (fixed or ident not in self.profiles):
            raise ValueError("unknown fixed model" if fixed else "unknown manual model or Auto profile")
        return ident

    @classmethod
    def load(cls, path):
        return cls(json.loads(pathlib.Path(path).read_text()))

    def public_models(self):
        models = []
        for m in self.models.values():
            for ident in [m["id"], *m.get("aliases", [])]:
                models.append({"id": ident, "object": "model", "owned_by": "local",
                               "name": m["name"], "context_length": m["context"],
                               "max_model_len": m["context"],
                               "input_modalities": ["text", "image"] if m["vision"] else ["text"]})
        for ident, ids in self.profiles.items():
            ctx = max(self.models[i]["context"] for i in ids)
            models.append({"id": ident, "object": "model", "owned_by": "local",
                           "name": ident, "context_length": ctx, "max_model_len": ctx,
                           "input_modalities": ["text", "image"] if any(self.models[i]["vision"] for i in ids) else ["text"]})
        if self.current_profile:
            models.append({"id":"current","object":"model","owned_by":"local",
                           "name":"Current resident or configured fallback",
                           "context_length":max(m["context"] for m in self.models.values()),
                           "max_model_len":max(m["context"] for m in self.models.values()),
                           "input_modalities":["text","image"] if any(m["vision"] for m in self.models.values()) else ["text"]})
        if self.selected_profile:
            models.append({"id":"selected","object":"model","owned_by":"local",
                           "name":"Terminal-selected model or Auto profile",
                           "context_length":max(m["context"] for m in self.models.values()),
                           "max_model_len":max(m["context"] for m in self.models.values()),
                           "input_modalities":["text","image"] if any(m["vision"] for m in self.models.values()) else ["text"]})
        return models


def prompt_features(payload):
    """Bounded local heuristic. Excludes base64/image URLs and counts every turn."""
    chars = 0.0
    images = 0
    tools = bool(payload.get("tools") or payload.get("functions"))
    def visit(v):
        nonlocal chars, images, tools
        if isinstance(v, str):
            ascii_count = sum(c.isascii() for c in v)
            # CJK/emoji generally tokenize more densely than English prose.
            chars += ascii_count / 3 + (len(v) - ascii_count) * 2
        elif isinstance(v, list):
            chars += len(v) * 3
            for x in v:
                visit(x)
        elif isinstance(v, dict):
            if v.get("type") in ("image_url", "input_image", "image") or "image_url" in v:
                images += 1
                return
            if v.get("role") == "tool" or v.get("tool_calls") or v.get("function_call"):
                tools = True
            for key, val in v.items():
                visit(key)
                visit(val)
        elif v is not None:
            chars += len(str(v)) / 3
    for key in ("messages", "prompt", "tools", "functions", "response_format", "tool_choice"):
        if key in payload:
            visit(payload[key])
    return max(1, int(chars * 1.25 + 64)), images, tools


def fits(m, payload, features):
    estimated, images, tools = features
    if (images and not m["vision"]) or (tools and not m["tools"]):
        return False
    image_budget = images * m["image_tokens"]
    if m.get("token_count_command"):
        # Optional local model-specific tokenizer returns total prompt tokens,
        # including wrappers, tools and image tokens. No content is logged.
        try:
            counted = subprocess.run(argv(m["token_count_command"]),
                input=json.dumps(payload), text=True, capture_output=True, timeout=10, check=True)
            total = int(counted.stdout.strip())
            if total > 0:
                estimated, image_budget = total, 0
        except (OSError, ValueError, subprocess.SubprocessError):
            pass  # conservative local heuristic remains available
    budget = payload.get("max_completion_tokens", payload.get("max_tokens", m["default_output"]))
    if budget is None:
        budget = m["default_output"]
    if not isinstance(budget, int) or isinstance(budget, bool) or budget < 1:
        raise ValueError("invalid output token limit")
    if m.get("max_output") and budget > m["max_output"]:
        return False
    return estimated + image_budget + budget <= m["context"]


def infer_session(payload):
    """Best-effort full-history affinity when a client cannot supply session IDs."""
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return None, False
    prefix = []
    for i, m in enumerate(messages):
        if not isinstance(m, dict):
            return None, False
        role = m.get("role")
        if role in ("system", "developer"):
            prefix.append(m)
            continue
        if role != "user":
            return None, False  # truncated/compacted history; no inference
        prefix.append(m)
        tail = messages[i + 1:]
        # Single initial user request resets a prior identical hash; only
        # continuations with assistant/tool history get sticky routing.
        continuation = any(isinstance(x, dict) and x.get("role") in ("assistant", "tool") for x in tail)
        if tail and not continuation:
            return None, False
        identity = hashlib.sha256(json.dumps(prefix, sort_keys=True, ensure_ascii=False,
                                             separators=(",", ":")).encode()).hexdigest()
        return "inferred:" + identity, not tail
    return None, False


class Planner:
    def __init__(self, config):
        self.cfg = config
        self.sessions = OrderedDict()

    def key(self, profile, session):
        return (profile, hashlib.sha256(session.encode()).hexdigest()) if session else None

    def plan(self, model, payload, session=None, reset=False, resident=None):
        c = self.cfg
        if model == "current" and c.current_profile:
            if resident in c.models and fits(c.models[resident], payload, prompt_features(payload)):
                return [resident], None
            result, _ = self.plan(c.current_profile, payload)
            return result, None
        if model not in c.profiles:
            actual = c.aliases.get(model, model)
            if actual not in c.models:
                raise ValueError("unknown model or auto profile")
            m = c.models[actual]
            _, images, tools = prompt_features(payload)
            if (images and not m["vision"]) or (tools and not m["tools"]):
                raise ValueError("selected model does not support requested input")
            return [actual], None
        path = c.profiles[model]
        key = self.key(model, session)
        if reset and key is not None:
            self.sessions.pop(key, None)
        minimum = self.sessions.get(key, 0) if key is not None else 0
        features = prompt_features(payload)
        candidates = [ident for ident in path[minimum:] if fits(c.models[ident], payload, features)]
        if not candidates:
            raise ValueError("no model satisfies estimated context, image and tool requirements")
        return candidates[:c.max_attempts], key

    def succeeded(self, profile, key, ident):
        if key is None:
            return
        self.sessions[key] = self.cfg.profiles[profile].index(ident)
        self.sessions.move_to_end(key)
        while len(self.sessions) > self.cfg.max_sessions:
            self.sessions.popitem(last=False)


def normalize(payload, model):
    body = copy.deepcopy(payload)
    body.pop("router_session", None)
    body.pop("router_new_session", None)
    body["model"] = model["backend_model"]
    if "max_completion_tokens" in body and model.get("max_tokens_field") == "max_tokens":
        body.setdefault("max_tokens", body.pop("max_completion_tokens"))
    style = model.get("thinking")
    if style == "muse":
        kwargs = body.pop("chat_template_kwargs", {})
        if not isinstance(kwargs, dict):
            raise ValueError("chat_template_kwargs must be an object")
        effort = kwargs.get("reasoning_effort", body.get("reasoning_effort"))
        body["reasoning_effort"] = {"none":"low","off":"low","minimal":"low","low":"low",
                                    "medium":"medium","high":"high"}.get(effort, "high" if effort else "low")
    elif style:
        effort = body.pop("reasoning_effort", None)
        kwargs = body.setdefault("chat_template_kwargs", {})
        if not isinstance(kwargs, dict):
            raise ValueError("chat_template_kwargs must be an object")
        effort = kwargs.pop("reasoning_effort", effort)
        if effort is not None:
            kwargs["enable_thinking"] = effort not in ("none", "off")
        else:
            kwargs.setdefault("enable_thinking", False)
        if style == "qwen4":
            kwargs["reasoning_effort"] = {"minimal":"low","low":"low","medium":"high","high":"high"}.get(effort,"xhigh") if kwargs["enable_thinking"] else "off"
        elif style == "qwen" and kwargs.get("enable_thinking"):
            kwargs["reasoning_effort"] = {"minimal":"low","low":"low","medium":"medium"}.get(effort,"xhigh") if effort else "medium"
    return body


def retry_error(status, data):
    if status in (502, 503, 504):
        return True
    if status not in (400, 413, 422, 500, 507):
        return False
    text = data[:65536].decode("utf-8", "replace").lower()
    return any(x in text for x in RETRY_HINTS) or (status == 500 and "executor failed to execute the batch" in text)


def proc_identity(pid):
    try:
        p = pathlib.Path("/proc") / str(pid)
        fields = (p / "stat").read_text().rsplit(")", 1)[1].split()
        if fields[0] == "Z":
            return None
        return {"pid": pid, "uid": p.stat().st_uid, "start": fields[19],
                "pgid": os.getpgid(pid)}
    except (OSError, IndexError, ValueError):
        return None


def same_process(saved):
    current = proc_identity(saved.get("pid", -1))
    return current is not None and current == saved and current["uid"] == os.getuid() and current["pgid"] == current["pid"]


def safe_write(path, data):
    tmp = path.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(data, f)
    os.replace(tmp, path)


class Controller:
    """Runs generic foreground processes or delegates to a verified host launcher."""
    def __init__(self, cfg):
        self.cfg = cfg
        cfg.state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(cfg.state_dir, 0o700)
        self.record = cfg.state_dir / "active.json"
        self.selection_record = cfg.state_dir / "selection.json"
        self.recovery_record = cfg.state_dir / "suspend.json"
        self.children = {}
        self.telemetry = Telemetry(cfg.state_dir)
        self.transition_reason = "manual / recovery"
        self._switching = False
        self.lock_path = cfg.state_dir / "router.lock"
        self.legacy = cfg.raw.get("legacy")
        self.legacy_module = None
        if self.legacy:
            path = str(expand_path(self.legacy["module"]))
            loader = importlib.machinery.SourceFileLoader("local_llm_host_launcher", path)
            spec = importlib.util.spec_from_loader(loader.name, loader)
            module = importlib.util.module_from_spec(spec)
            loader.exec_module(module)
            self.legacy_module = module

    @contextlib.contextmanager
    def exclusive(self, wait=True):
        with self.lock_path.open("a") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
            except BlockingIOError as exc:
                raise Blocked("model busy; wait for the current request") from exc
            yield

    def selected(self):
        if self.selection_record.exists():
            try:
                value = json.loads(self.selection_record.read_text())["selected"]
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise Blocked("invalid terminal selection record") from exc
            if value not in self.cfg.profiles and value not in self.cfg.models:
                raise Blocked("selected mode is no longer configured")
            return value
        return self.cfg.selected_profile

    def selection_generation(self):
        try:
            return str(json.loads(self.selection_record.read_text()).get("generation",0))
        except (OSError, ValueError):
            return "0"

    def recovery(self):
        if not self.recovery_record.exists():
            return None
        try:
            rec = json.loads(self.recovery_record.read_text())
            if rec["active"] is not None and rec["active"] not in self.cfg.models:
                raise ValueError("unknown saved model")
            if rec["selected"] is not None and rec["selected"] not in self.cfg.models and rec["selected"] not in self.cfg.profiles:
                raise ValueError("unknown saved selection")
            if rec["phase"] not in ("prepared", "unloaded"):
                raise ValueError("unknown phase")
            return rec
        except (OSError, TypeError, KeyError, ValueError) as exc:
            raise Blocked("invalid suspend recovery record; retain it for operator review") from exc

    def old_recovery(self):
        path = (self.legacy or {}).get("suspend_record")
        return bool(path and expand_path(path).is_file())

    def pending(self):
        return self.recovery() is not None or self.old_recovery()

    def ensure_resumed(self):
        if self.recovery() is not None or self.old_recovery():
            raise Blocked("suspended; run llm r first")

    def verify_known_active(self):
        active = self.active()
        if active is None and (self.process_state() or self.legacy_state()):
            raise Blocked("active host model is not configured; nothing changed")
        if active is not None and active not in self.cfg.models:
            raise Blocked("active model is not configured; nothing changed")
        return active

    def choose(self, ident, preload=True):
        self.ensure_resumed()
        if ident not in self.cfg.models and ident not in self.cfg.profiles:
            raise ValueError("unknown manual model or Auto profile")
        self.verify_known_active()
        previous = self.selected()
        if preload:
            self.activate(self.cfg.profiles[ident][0] if ident in self.cfg.profiles else ident)
        safe_write(self.selection_record, {"selected": ident, "generation": time.time_ns()})
        if previous != ident:
            self.telemetry.event("selection", previous, ident, "manual")

    def suspend(self):
        # Caller holds exclusive() throughout. Prefer established host recovery,
        # including unnumbered contexts and Ollama, when it owns the resident.
        if self.old_recovery() or (
            not self.recovery() and not self.process_state()
            and (self.legacy or {}).get("suspend_record")
            and hasattr(self.legacy_module, "loaded_selection")
            and self.legacy_module.loaded_selection()
        ):
            if self.recovery() is not None or self.process_state():
                raise Blocked("conflicting recovery or active native process")
            was_active = bool(self.legacy_module.loaded_selection()) if hasattr(self.legacy_module,"loaded_selection") else bool(self.legacy_state())
            self.command([*self.legacy["command"], "s"])
            if not self.old_recovery():
                raise Blocked("host suspend record was not saved")
            return {"unloaded":was_active}
        active = self.verify_known_active()
        rec = self.recovery()
        if rec is None:
            rec = {"active":active, "selected":self.selected(), "phase":"prepared",
                   "boot_id":pathlib.Path("/proc/sys/kernel/random/boot_id").read_text().strip()}
            safe_write(self.recovery_record, rec)
        elif active is not None and active != rec["active"]:
            raise Blocked("another model is active; recovery retained")
        if active is not None:
            self.unload()
        if self.verify_known_active() is not None:
            raise Blocked("model did not unload; recovery retained")
        rec["phase"] = "unloaded"
        safe_write(self.recovery_record, rec)
        return {"unloaded":active is not None}

    def resume(self):
        rec = self.recovery()
        if self.old_recovery():
            if rec is not None or self.process_state():
                raise Blocked("conflicting recovery or active native process")
            self.command([*self.legacy["command"], "r"])
            if self.old_recovery():
                raise Blocked("host recovery remains pending")
            return {"restored":bool(self.legacy_module.loaded_selection()) if hasattr(self.legacy_module,"loaded_selection") else bool(self.legacy_state())}
        if rec is None:
            return {"restored":False}
        if rec.get("boot_id") != pathlib.Path("/proc/sys/kernel/random/boot_id").read_text().strip():
            raise Blocked("recovery belongs to a previous boot; review checkpoint before restoring")
        active = self.verify_known_active()
        if active is not None and active != rec["active"]:
            raise Blocked("another model is active; recovery retained")
        if rec["active"] is not None:
            model = self.cfg.models[rec["active"]]
            if active is None and model.get("preflight"):
                # Resume can follow unload immediately. GPU utilization counters
                # may take a few seconds to settle, so retry only the read-only
                # configured safety check, never bypass it or retry a model load.
                deadline = time.monotonic() + self.cfg.resume_preflight_timeout
                while True:
                    try:
                        self.command(model["preflight"], timeout=min(30, max(.1, deadline-time.monotonic())))
                        break
                    except Blocked:
                        if time.monotonic() >= deadline:
                            raise
                        time.sleep(min(.5, max(0, deadline-time.monotonic())))
            self.activate(rec["active"])
            if self.active() != rec["active"] or not self.healthy(self.cfg.models[rec["active"]]):
                raise Blocked("restore verification failed; recovery retained")
        if rec["selected"] is not None:
            if self.selected() != rec["selected"]:
                safe_write(self.selection_record, {"selected":rec["selected"], "generation":time.time_ns()})
        else:
            self.selection_record.unlink(missing_ok=True)
        self.recovery_record.unlink()
        return {"restored":rec["active"] is not None}

    def process_state(self):
        try:
            saved = json.loads(self.record.read_text())
        except (OSError, ValueError):
            return None
        return saved if same_process(saved["identity"]) else None

    def legacy_state(self):
        if not self.legacy_module:
            return None
        states = self.legacy_module.managed_model_states()
        if len(states) > 1:
            raise Blocked("multiple host models are active")
        return states[0] if states else None

    def legacy_active(self):
        state = self.legacy_state()
        return state["model"] if state else None

    def active(self):
        process = self.process_state()
        legacy = self.legacy_state()
        if process and legacy:
            raise Blocked("two controllers report active processes")
        if process:
            return process["model"]
        if legacy:
            matches = [m for m in self.cfg.models.values() if m.get("legacy_model") == legacy["model"]]
            specific = next((m for m in matches if m.get("legacy_context") is not None and m["legacy_context"] == legacy.get("context")), None)
            generic = next((m for m in matches if m.get("legacy_context") is None), None)
            return (specific or generic or {}).get("id")
        return None

    def command(self, args, timeout=660, retry_on_failure=False):
        # Never emit command output, which may contain private configuration.
        try:
            p = subprocess.run(argv(args), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, timeout=timeout)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise Blocked("launcher command failed or timed out") from e
        if p.returncode:
            output = p.stdout[-65536:].decode("utf-8", "replace").lower()
            safety = ("cannot switch", "preflight", "insufficient vram", "gpu may be busy",
                      "another process", "not stopped", "not unloaded", "control lock", "already running")
            failure = ("out of memory", "cuda error", "exited during startup", "exited before becoming ready",
                       "did not become ready", "model worker is unavailable")
            if retry_on_failure and not any(x in output for x in safety) and any(x in output for x in failure):
                raise Retryable("host backend failed during startup")
            raise Blocked("launcher refused the operation")

    @contextlib.contextmanager
    def legacy_shared(self):
        if self.legacy:
            with expand_path(self.legacy["lock"]).open("r") as f:
                fcntl.flock(f, fcntl.LOCK_SH)
                yield
        else:
            yield

    def unload(self):
        old = self.active()
        self._unload()
        if old is not None and not self._switching:
            self.telemetry.event("unload", old, None, self.transition_reason)

    def _unload(self):
        state = self.process_state()
        if state:
            ident = state["identity"]
            if same_process(ident):
                os.killpg(ident["pid"], signal.SIGTERM)
                deadline = time.monotonic() + 30
                while same_process(ident) and time.monotonic() < deadline:
                    time.sleep(.1)
                if same_process(ident):
                    # Don't forcibly kill; leave state for the operator.
                    raise Blocked("managed process did not stop gracefully")
            self.record.unlink(missing_ok=True)
            child = self.children.pop(ident["pid"], None)
            if child:
                child.wait(timeout=1)
        for pid, child in list(self.children.items()):
            if child.poll() is not None:
                child.wait()
                del self.children[pid]
        if not state and self.legacy_active():
            self.command([*self.legacy["command"], *self.legacy.get("unload_args", ["0", "--no-wait"])])

    def healthy(self, m):
        try:
            endpoint = m.get("health_path", "/v1/models")
            if not endpoint.startswith("/") or endpoint.startswith("//"):
                return False
            with OPENER.open(m["base_url"].rstrip("/") + endpoint, timeout=2) as r:
                if r.status != 200:
                    return False
                if endpoint == "/v1/models":
                    d = json.load(r)
                    return any(x.get("id") == m["backend_model"] for x in d.get("data", []))
                return True
        except (OSError, ValueError, TypeError, AttributeError):
            return False

    def activate(self, ident):
        old = self.active()
        self._switching = True
        try:
            self._activate(ident, old)
        except (Blocked, Retryable):
            self.telemetry.event("switch failed", old, ident, self.transition_reason)
            raise
        finally:
            self._switching = False
        if old != ident:
            self.telemetry.event("switch", old, ident, self.transition_reason)

    def _activate(self, ident, old):
        m = self.cfg.models[ident]
        if old == ident and self.healthy(m):
            return
        if m["driver"] == "legacy":
            if m.get("preflight"):
                self.command(m["preflight"], timeout=30)
            if self.process_state():
                self.unload()
                # A just-exited native CUDA process can leave the GPU's sampled
                # utilization high briefly. Wait, then let the established
                # launcher perform its own actual (non-bypassed) GPU preflight.
                time.sleep(float(m.get("settle_after_unload", self.cfg.settle_after_unload)))
                if m.get("post_unload_preflight"):
                    deadline = time.monotonic() + float(m.get("post_unload_timeout", 5))
                    while True:
                        remaining = max(0.1, deadline - time.monotonic())
                        try:
                            self.command(m["post_unload_preflight"], timeout=min(2, remaining))
                            break
                        except Blocked:
                            if time.monotonic() >= deadline:
                                raise
                            time.sleep(min(.5, max(0, deadline - time.monotonic())))
            self.command([*self.legacy["command"], m["legacy_model"], *m.get("load_args", ["--no-wait"])], retry_on_failure=True)
            if self.active() != ident or not self.healthy(m):
                raise Blocked("host launcher did not verify the requested model")
            return
        # External preflight is optional; never signal an unknown listener.
        if m.get("preflight"):
            self.command(m["preflight"], timeout=30)
        u = local_url(m["base_url"])
        active = self.active()
        if active is None or self.cfg.models.get(active, {}).get("base_url") != m["base_url"]:
            with socket.socket() as probe:
                if probe.connect_ex(("127.0.0.1", u.port)) == 0:
                    raise Blocked("target port is occupied by an unmanaged listener")
        self.unload()
        # Guard startup and subsequent inference against the legacy CLI.
        with self.legacy_shared():
            if self.legacy_active():
                raise Blocked("host launcher activated another model during switch")
            self.start_process(m, ident, u.port)

    def start_process(self, m, ident, port):
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", port)) == 0:
                raise Blocked("target port is occupied")
        log_path = self.cfg.state_dir / "backend.log"
        try:
            fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "wb") as log:
                process = subprocess.Popen(argv(m["command"]), stdout=log, stderr=subprocess.STDOUT,
                                           stdin=subprocess.DEVNULL, start_new_session=True,
                                           cwd=expand_path(m["cwd"]) if m.get("cwd") else None)
        except OSError as exc:
            raise Retryable("backend process could not start") from exc
        self.children[process.pid] = process
        identity = proc_identity(process.pid)
        if not identity or identity["pgid"] != identity["pid"]:
            if process.poll() is not None:
                process.wait()
                self.children.pop(process.pid, None)
            raise Retryable("backend exited during startup")
        safe_write(self.record, {"model": ident, "identity": identity})
        deadline = time.monotonic() + float(m.get("startup_timeout", 120))
        while time.monotonic() < deadline:
            if process.poll() is not None:
                self.record.unlink(missing_ok=True)
                process.wait()
                self.children.pop(process.pid, None)
                raise Retryable("backend exited during startup")
            if self.healthy(m) and same_process(identity):
                return
            time.sleep(.25)
        self.unload()
        raise Retryable("backend startup timed out")

    @contextlib.contextmanager
    def lease(self, ident):
        # Keep the existing host launcher's shared lock through all inference,
        # including native process backends that the old CLI cannot manage.
        with self.legacy_shared():
            if self.active() != ident:
                raise Blocked("model changed before request")
            yield


def semantic_line(line):
    """Only OpenAI role-only/empty chunks are safe to buffer before commitment."""
    if not line.strip() or line.startswith(b":"):
        return False, False
    if not line.startswith(b"data:"):
        return True, False
    data = line[5:].strip()
    if data == b"[DONE]":
        return True, False
    try:
        obj = json.loads(data)
    except ValueError:
        return True, False
    if isinstance(obj, dict) and obj.get("error"):
        return False, True
    if not isinstance(obj, dict) or "choices" not in obj:
        return True, False
    for c in obj["choices"]:
        if c.get("finish_reason") or c.get("text"):
            return True, False
        delta = c.get("delta") or {}
        if any(v not in ("", None, [], {}) for k, v in delta.items() if k != "role"):
            return True, False
    return False, False


class App:
    def __init__(self, config, controller=None):
        self.config = config
        self.controller = controller or Controller(config)
        self.planner = Planner(config)
        self.telemetry = Telemetry(config.state_dir)
        self.lock = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    @property
    def app(self):
        return self.server.app

    def send_body(self, status, body, content_type="application/json", model=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        if model:
            self.send_header("X-LocalLLM-Model", model)
        self.send_header("Connection", "close")
        self.end_headers()
        self.committed = True
        self.close_connection = True
        self.wfile.write(body)

    def json(self, status, obj):
        self.send_body(status, json.dumps(obj).encode())

    def error(self, status, msg, code="local_router_error"):
        self.json(status, {"error": {"message": msg, "code": code, "type": "invalid_request_error" if status < 500 else "server_error"}})

    def do_GET(self):
        self.committed = False
        path = self.path.split("?", 1)[0]
        if path == "/health":
            self.json(200, {"status": "healthy"})
        elif path == "/v1/models":
            self.json(200, {"object": "list", "data": self.app.config.public_models()})
        else:
            self.error(404, "unknown endpoint")

    @contextlib.contextmanager
    def monitored(self, payload, requested):
        estimated, images, tools = prompt_features(payload)
        budget = payload.get("max_completion_tokens", payload.get("max_tokens"))
        self.monitor_features = estimated, images, tools
        known = self.app.config
        safe_requested = requested if requested in known.models or requested in known.aliases or requested in known.profiles or requested in ("selected","current") else "unknown model"
        self.app.telemetry.start(dict(requested=safe_requested, estimated_input=estimated,
                                      images=images, tools=tools,
                                      output_budget=budget if type(budget) is int else None))
        self.monitor_outcome = "failed"
        try:
            yield
        finally:
            self.app.telemetry.finish(self.monitor_outcome)
            if isinstance(self.app.controller, Controller):
                self.app.controller.transition_reason = "manual / recovery"

    def do_POST(self):
        self.committed = False
        path = self.path.split("?", 1)[0]
        if path not in ("/v1/chat/completions", "/v1/completions"):
            self.error(404, "unknown endpoint")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if self.headers.get("Transfer-Encoding") or not 0 < length <= MAX_REQUEST:
                raise ValueError("invalid request length")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict) or not isinstance(payload.get("model"), str):
                raise ValueError("expected a JSON object with model")
            session = self.headers.get("X-LocalLLM-Session") or payload.get("router_session")
            if session is not None and (not isinstance(session, str) or len(session) > 512):
                raise ValueError("invalid session identifier")
            reset = self.headers.get("X-LocalLLM-New-Session") == "1" or payload.get("router_new_session") is True
            if not session and self.app.config.raw.get("infer_session", True):
                session, inferred_reset = infer_session(payload)
                reset = reset or inferred_reset
        except (ValueError, TypeError):
            self.error(400, "invalid JSON or request metadata")
            return
        requested = payload["model"]
        app = self.app
        try:
            with app.lock, app.controller.exclusive(), self.monitored(payload, requested):
                if isinstance(app.controller, Controller):
                    app.controller.ensure_resumed()
                if requested == "selected" and app.config.selected_profile:
                    requested = app.controller.selected()
                    if session:
                        session = app.controller.selection_generation() + ":" + session
                    if not requested:
                        raise Blocked("no terminal selection")
                resident = app.controller.active() if requested == "current" and app.config.current_profile else None
                candidates, key = app.planner.plan(requested, payload, session, reset, resident)
                failure = None
                estimated, images, uses_tools = self.monitor_features
                for attempt, ident in enumerate(candidates, 1):
                    try:
                        model = app.config.models[ident]
                        # Validate normalization before changing any model.
                        body = normalize(payload, model)
                        budget = payload.get("max_completion_tokens", payload.get("max_tokens")) or model["default_output"]
                        app.telemetry.update(state="loading / routing", model=ident, attempt=attempt,
                            estimated_input=estimated + images * model["image_tokens"], output_budget=budget if type(budget) is int and budget > 0 else None,
                            context=model["context"], output_chars=0, input=None, output=None,
                            cached_tokens=None, pp=None, tg=None, ttft=None, observed_tg=None, observed_pp=None, metric_source=None, chars_per_second=None)
                        if isinstance(app.controller, Controller):
                            old = app.controller.active()
                            route = app.config.profiles.get(requested, ())
                            direction = ("upgrade" if route and old in route and route.index(ident)>route.index(old)
                                         else "downgrade" if route and old in route and route.index(ident)<route.index(old)
                                         else "route")
                            app.controller.transition_reason = f"{direction}: " + (
                                "retry before output" if attempt > 1 else
                                f"{'image, ' if images else ''}{'tools, ' if uses_tools else ''}context / session")
                        app.controller.activate(ident)
                        app.telemetry.update(state="generating")
                        with app.controller.lease(ident):
                            success = self.forward(path, body, model, ident)
                        if success:
                            self.monitor_outcome = "completed"
                            app.planner.succeeded(requested, key, ident)
                        return
                    except Retryable as exc:
                        if self.committed:
                            return
                        failure = exc
                        app.telemetry.event("retry", ident, None, "local failure before output")
                        LOG.info("Retryable local failure for %s", ident)
                self.error(503, "all eligible local attempts failed", "local_model_unavailable")
        except ValueError as e:
            if not self.committed:
                self.error(400, str(e))
        except Blocked as e:
            if not self.committed:
                self.error(503, str(e), "local_model_blocked")
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as e:
            LOG.warning("Request failed: %s", type(e).__name__)
            if not self.committed:
                self.error(503, "local request failed", "local_model_unavailable")
        finally:
            self.close_connection = True

    def forward(self, path, payload, model, ident):
        url = local_url(model["base_url"])
        conn = http.client.HTTPConnection(url.hostname, url.port, timeout=self.app.config.timeout)
        metrics = ResponseMetrics(self.app.telemetry, streaming=bool(payload.get("stream")))
        if model.get("monitor_muse_stats") and model["driver"] == "process":
            metrics.mark_log(self.app.config.state_dir / "backend.log")
        successful = False
        headers = {"Content-Type": "application/json"}
        observe_muse = model.get("monitor_muse_stats") and path == "/v1/chat/completions"
        # Verified native Muse timing header works for non-streaming requests.
        # For OpenAI SSE, opt in to usage internally and suppress its extra
        # usage-only chunk when the original caller did not request it.
        extra_usage = False
        upstream_payload = payload
        if observe_muse:
            headers["x-muse-inference-timings"] = "1"
            options = payload.get("stream_options")
            if payload.get("stream") and (options is None or isinstance(options, dict)) and not (options or {}).get("include_usage"):
                upstream_payload = dict(payload, stream_options={**(options or {}), "include_usage": True})
                extra_usage = True
        try:
            conn.request("POST", path, body=json.dumps(upstream_payload).encode(), headers=headers)
            r = conn.getresponse()
            if observe_muse and r.status == 200:
                metrics.muse_headers(r.getheader("x-muse-inference-timings"))
            ctype = r.getheader("Content-Type", "application/json")
            if r.status != 200 or not payload.get("stream") or "text/event-stream" not in ctype:
                body = r.read(MAX_RESPONSE + 1)
                if len(body) > MAX_RESPONSE:
                    raise Retryable("upstream response too large")
                if retry_error(r.status, body):
                    raise Retryable("upstream model failed")
                if r.status == 200:
                    try:
                        metrics.observe(json.loads(body))
                    except (ValueError, UnicodeError):
                        pass
                self.send_body(r.status, body, ctype, ident)
                successful = r.status == 200
                return successful
            # Don't forward even headers until content/terminal success is observed.
            pending = bytearray()
            while True:
                line = r.readline(MAX_RESPONSE + 1)
                if not line or len(line) > MAX_RESPONSE:
                    raise Retryable("upstream ended before output")
                pending += line
                metrics.line(line)
                semantic, error = semantic_line(line)
                if error:
                    raise Retryable("upstream streaming error")
                if semantic or len(pending) > 65536:
                    break
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("X-LocalLLM-Model", ident)
            self.send_header("Connection", "close")
            self.end_headers()
            self.committed = True
            self.wfile.write(pending)
            self.wfile.flush()
            completed = b"data: [DONE]" in pending
            failed = False
            metrics.publish()
            while line := r.readline(MAX_RESPONSE + 1):
                metrics.line(line)
                metrics.publish()
                if extra_usage and line.startswith(b"data:"):
                    try:
                        obj = json.loads(line[5:])
                        if isinstance(obj, dict) and obj.get("choices") == [] and isinstance(obj.get("usage"), dict):
                            continue
                    except (ValueError, UnicodeError):
                        pass
                self.wfile.write(line)
                self.wfile.flush()
                if semantic_line(line)[1]:
                    failed = True
                if line.strip() == b"data: [DONE]":
                    completed = True
            successful = completed and not failed
            return successful
        except Retryable:
            raise
        except (OSError, http.client.HTTPException) as e:
            if self.committed:
                self.close_connection = True
                return False
            raise Retryable("upstream connection failed") from e
        finally:
            if successful:
                metrics.log_stats()
            metrics.publish(force=True)
            conn.close()


class UnixServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True

    def __init__(self, path, app):
        self.app = app
        super().__init__(path, Handler)

    def server_bind(self):
        super().server_bind()
        os.chmod(self.server_address, 0o600)

    def get_request(self):
        conn, addr = super().get_request()
        return conn, ("local", 0)


def make_server(app, host="127.0.0.1", port=0):
    server = ThreadingHTTPServer((host, port), Handler)
    server.app = app
    return server


def serve(cfg):
    app = App(cfg)
    host, port = cfg.listen.get("host", "127.0.0.1"), int(cfg.listen.get("port", 18086))
    server = make_server(app, host, port)
    others = []
    sock = cfg.listen.get("unix_socket")
    if sock:
        p = expand_path(sock)
        p.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if p.exists() or p.is_symlink():
            # Never replace a foreign or live socket. A stale own socket after
            # a crash can be removed only when connect proves no listener.
            if p.is_symlink() or not p.is_socket() or p.stat().st_uid != os.getuid():
                raise SystemExit(f"Unix socket path is occupied: {p}")
            with socket.socket(socket.AF_UNIX) as probe:
                result = probe.connect_ex(str(p))
            if result != errno.ECONNREFUSED:
                raise SystemExit(f"Unix socket may be active: {p}")
            p.unlink()
        other = UnixServer(str(p), app)
        threading.Thread(target=other.serve_forever, daemon=True).start()
        others.append((other, p, p.stat().st_ino))
    def shutdown_handler(*_):
        # BaseServer.shutdown must be called from a different thread.
        threading.Thread(target=server.shutdown, daemon=True).start()
    previous = signal.signal(signal.SIGTERM, shutdown_handler)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        signal.signal(signal.SIGTERM, previous)
        for other, p, inode in others:
            other.shutdown()
            other.server_close()
            if p.exists() and not p.is_symlink() and p.stat().st_ino == inode:
                p.unlink()


def compact_context(n):
    if n % 1048576 == 0:
        return f"{n // 1048576}M"
    if n % 1024 == 0:
        return f"{n // 1024}K"
    return f"{n:,}"


def read_choice(cfg, timeout=None):
    if not sys.stdin.isatty() or any(len(n) > 1 for n in cfg.numbers):
        if timeout is not None:
            print("Select (Enter): ", end="", flush=True)
            if not select.select([sys.stdin.fileno()], [], [], timeout)[0]:
                return "f"
            return sys.stdin.readline().strip()
        return input("Select: ").strip()
    fd = sys.stdin.fileno()
    previous = termios.tcgetattr(fd)
    print("Select: ", end="", flush=True)
    try:
        tty.setcbreak(fd, termios.TCSANOW)
        while True:
            if timeout is not None and not select.select([fd], [], [], timeout)[0]:
                return "f"
            key = os.read(fd, 1).decode(errors="ignore")
            if not key or key == "\x04":
                raise EOFError
            if key == "\x1b" and select.select([fd], [], [], .08)[0]:
                second = os.read(fd, 1)
                if second in (b"[", b"O"):
                    while select.select([fd], [], [], .02)[0]:
                        tail = os.read(fd, 1)
                        if b"@" <= tail <= b"~":
                            break
                    continue
            if timeout is None:
                print("Esc" if key == "\x1b" else key if key.isprintable() else "")
            return key.lower()
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, previous)


def refresh_interval(value):
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        raise ValueError("refresh interval must be 0.5–300 seconds") from None
    if not math.isfinite(seconds) or not .5 <= seconds <= 300:
        raise ValueError("refresh interval must be 0.5–300 seconds")
    return seconds


def menu_rows(cfg, active):
    rows = [f"{'Use':<8} {'Key':<3} {'Model':<21} {'Context':>7} {'PP/s':>6} {'TG/s':>5} {'Image':<11} {'VRAM':>6} {'Mode':<6}"]
    for number, ident in sorted(cfg.numbers.items(), key=lambda x: int(x[0])):
        m = cfg.models[ident]
        use = str(m.get("purpose", "-"))[:8]
        ctx = str(m.get("context_label", compact_context(m["context"])))[:7]
        image = str(m.get("image_label", "Yes" if m["vision"] else "No"))[:11]
        status = ("Auto" if number in cfg.numbered_profiles else "Fixed") + ("*" if ident == active else "")
        rows.append(f"{use:<8} {number+'.':<3} {m['name'][:21]:<21} {ctx:>7} {str(m.get('prefill','-'))[:6]:>6} {str(m.get('generation','-'))[:5]:>5} {image:<11} {str(m.get('vram','-'))[:6]:>6} {status:<6}")
    return rows


def clip_row(row, width):
    # Avoid terminal wrapping, including CJK model labels and terminal controls.
    out, used = [], 0
    for ch in str(row):
        if unicodedata.category(ch).startswith("C"):
            ch = " "
        size = 0 if unicodedata.combining(ch) else 2 if unicodedata.east_asian_width(ch) in ("W","F") else 1
        if used+size > width:
            break
        out.append(ch)
        used += size
    return "".join(out)


def live_frame(cfg, state, columns, height, interval, notice=""):
    """Keep the menu and status at constant row offsets; never scroll on refresh."""
    width = max(1, columns-1)
    def divider(label):
        return "-- " + label + " " + "-"*max(0, width-len(label)-4)
    rows = [selection_line(state), divider("MODELS | configured benchmark PP/TG"),
            *menu_rows(cfg, state["active"]),
            "A Custom Auto | X Fixed | 0 Unload | S Suspend | R Resume | Q/Esc Exit",
            divider("SYSTEM / LATEST REQUEST"), *status_lines(state)]
    # Reserve a notice row and input row; recent events yield to the menu on short terminals.
    available = max(0, height-len(rows)-3)
    if available:
        rows += [divider("RECENT EVENTS"), *event_lines(state, min(3, available-1), pad=True)]
    rows += [notice or f"F Refresh | I Interval | auto {interval:g}s | * Active model"]
    visible = rows[:-1][:max(0,height-3)] + rows[-1:]
    return "\n".join(clip_row(row,width) for row in visible)


def menu(cfg, ctl, live=False, interval=5):
    if live:
        print("\x1b[?1049h",end="",flush=True)
    try:
        return _menu(cfg, ctl, live, interval)
    finally:
        if live:
            print("\x1b[?1049l",end="",flush=True)


def _menu(cfg, ctl, live, interval):
    notice = ""
    while True:
        if live:
            size = shutil.get_terminal_size((100, 30))
            try:
                state = snapshot(cfg, ctl)
                frame = live_frame(cfg, state, size.columns, size.lines, interval, notice)
            except Blocked as exc:
                frame = f"Controller status: {exc}"
            print("\x1b[H\x1b[J"+frame)
        else:
            try:
                active = ctl.active()
            except Blocked:
                active = None
            print(f"Selected: {ctl.selected() or 'none'}  |  Active: {active or 'none'}" + ("  |  Suspended" if ctl.recovery() or ctl.old_recovery() else ""))
            print("Configured benchmark rates")
            print("\n".join(menu_rows(cfg, active)))
            print("A Custom Auto | X Fixed | 0 Unload | S Suspend | R Resume | F Refresh | Q/Esc Exit")
        try:
            choice = read_choice(cfg, timeout=interval) if live else read_choice(cfg)
        except (EOFError, KeyboardInterrupt):
            return
        if choice in ("", "q", "esc", "\x1b", "\r", "\n"):
            return
        choice = choice.lower()
        if choice == "f":
            continue
        if choice == "i" and live:
            try:
                value = input(f"\nRefresh seconds [{interval:g}]: ").strip()
                if value:
                    interval = refresh_interval(value)
                notice = ""
            except ValueError as exc:
                notice = str(exc)
            except (EOFError, KeyboardInterrupt):
                notice = ""
            continue
        notice = ""
        if choice in ("a","x"):
            profile = choose_auto(cfg) if choice == "a" else choose_fixed(cfg)
            if profile is None:
                continue
            try:
                with ctl.exclusive(wait=not live):
                    if live:
                        print("Switching model; safety checks in progress…", flush=True)
                    ctl.choose(profile, preload=profile not in cfg.profiles or cfg.raw.get("preload_auto",True))
                if live:
                    continue
                return
            except (Blocked, Retryable) as exc:
                notice = f"Not switched: {exc}"
                if not live:
                    print(notice)
                continue
        try:
            with ctl.exclusive(wait=not live):
                if choice in ("s","r"):
                    (ctl.suspend if choice == "s" else ctl.resume)()
                    if live:
                        continue
                    return
                if choice == "0":
                    ctl.ensure_resumed()
                    ctl.verify_known_active()
                    ctl.unload()
                    if live:
                        continue
                    return
                if choice in cfg.numbers:
                    ident = cfg.resolve_choice(choice)
                    if live:
                        print("Switching model; safety checks in progress…", flush=True)
                    ctl.choose(ident, preload=ident not in cfg.profiles or cfg.raw.get("preload_auto",True))
                    if live:
                        continue
                    return
        except (Blocked, Retryable) as exc:
            notice = f"Not switched: {exc}"
            if not live:
                print(notice)


def choose_fixed(cfg):
    print("Fixed model (no automatic upgrade):")
    for number, ident in sorted(cfg.numbers.items(), key=lambda x:int(x[0])):
        print(f"  {number}. {cfg.models[ident]['name']}")
    try:
        choice = input("Fixed model [number or ID, Enter to cancel]: ").strip()
        return cfg.resolve_choice(choice, fixed=True) if choice else None
    except (EOFError, KeyboardInterrupt):
        return None
    except ValueError as exc:
        print(f"Not switched: {exc}")
        return None


def choose_auto(cfg):
    profiles = list(cfg.profiles)
    if not profiles:
        print("No Auto profiles configured")
        return None
    print("Auto start:")
    for idx, name in enumerate(profiles, 1):
        print(f"  {idx}. {name:<20} " + " → ".join(cfg.models[x]["name"] for x in cfg.profiles[name]))
    try:
        choice = input("Auto profile [number, Enter to cancel]: ").strip()
        return profiles[int(choice)-1] if choice.isdecimal() and 1 <= int(choice) <= len(profiles) else None
    except (EOFError, KeyboardInterrupt):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=os.environ.get("LOCAL_LLM_ROUTER_CONFIG", "~/.config/local-llm-router/config.json"))
    parser.add_argument("action", nargs="?", default="menu")
    parser.add_argument("model", nargs="?")
    parser.add_argument("--json", action="store_true", help="machine-readable suspend/resume result")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--interval", type=float, help="live refresh seconds (default: 5; config: monitor_interval)")
    parser.add_argument("--no-wait", action="store_true", help="compatibility; safety preflight remains enforced")

    args = parser.parse_args()
    if args.status:
        args.action = "status"
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        cfg = Config.load(expand_path(args.config))
        if args.action == "validate":
            print(f"Valid: {len(cfg.models)} models, {len(cfg.profiles)} profiles")
            return 0
        if args.action == "serve":
            serve(cfg)
            return 0
        ctl = Controller(cfg)
        if args.action == "menu":
            menu(cfg, ctl, live=sys.stdin.isatty() and sys.stdout.isatty(),
                 interval=refresh_interval(args.interval if args.interval is not None else cfg.raw.get("monitor_interval",5)))
        elif args.action == "watch":
            menu(cfg, ctl, live=sys.stdin.isatty() and sys.stdout.isatty(),
                 interval=refresh_interval(args.interval if args.interval is not None else cfg.raw.get("monitor_interval",5)))
        elif args.action == "status":
            state = snapshot(cfg, ctl)
            if args.json:
                # Never print private disk paths in machine-readable status.
                state["cache"] = {k:v for k,v in state["cache"].items() if k != "disk_path"}
                print(json.dumps(state))
            else:
                print(render(state, event_limit=15))
        elif args.action in ("a","auto-menu"):
            profile = choose_auto(cfg)
            if profile:
                with ctl.exclusive():
                    ctl.choose(profile, preload=profile not in cfg.profiles or cfg.raw.get("preload_auto",True))
        else:
            with ctl.exclusive():
                if args.action in ("unload","0","stop","off"):
                    ctl.ensure_resumed()
                    ctl.verify_known_active()
                    ctl.unload()
                elif args.action in ("s","suspend"):
                    result = ctl.suspend()
                    print(json.dumps(result) if args.json else ("Suspended" if result["unloaded"] else "Nothing to unload; recovery retained"))
                elif args.action in ("r","resume"):
                    result = ctl.resume()
                    print(json.dumps(result) if args.json else ("Restored" if result["restored"] else "Nothing to restore"))
                else:
                    fixed = args.action in ("fix","fixed")
                    requested = args.model if args.action in ("load","select","start","fix","fixed") else args.action
                    ident = cfg.resolve_choice(requested, fixed=fixed)
                    ctl.choose(ident, preload=ident not in cfg.profiles or cfg.raw.get("preload_auto",True))
        return 0
    except (ValueError, Blocked, Retryable, OSError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
