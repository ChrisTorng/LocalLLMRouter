"""Private bounded runtime telemetry and terminal status display (Linux)."""
from __future__ import annotations

import datetime
import fcntl
import json
import os
import pathlib
import re
import subprocess
import tempfile
import time

MAX_EVENTS = 60


def proc_start(pid):
    try:
        return pathlib.Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError):
        return None


def read_state(path):
    try:
        data = json.loads(path.read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


class Telemetry:
    def __init__(self, directory):
        self.directory = pathlib.Path(directory)
        self.path = self.directory / "monitor.json"

    def change(self, fn):
        # Metrics must never block or fail inference. Dedicated short-held lock,
        # entirely separate from the model lifecycle lock.
        try:
            self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            fd = os.open(self.directory / "monitor.lock",
                         os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "w") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                state = read_state(self.path)
                fn(state)
                with tempfile.NamedTemporaryFile(mode="w", dir=self.directory, delete=False) as out:
                    try:
                        json.dump(state, out, allow_nan=False)
                        out.flush()
                        os.replace(out.name, self.path)
                    finally:
                        pathlib.Path(out.name).unlink(missing_ok=True)
        except (OSError, ValueError, TypeError):
            pass

    def event(self, action, old=None, new=None, reason=None):
        def add(s):
            events = s.setdefault("events", [])
            events.append(dict(time=time.time(), action=action, old=old, new=new, reason=reason))
            del events[:-MAX_EVENTS]
        self.change(add)

    def start(self, data):
        def begin(s):
            s["count"] = s.get("count", 0) + 1
            s["request"] = dict(data, count=s["count"], pid=os.getpid(), process_start=proc_start(os.getpid()), started=time.time(), state="routing")
        self.change(begin)

    def update(self, **values):
        def update(s):
            if isinstance(s.get("request"), dict):
                s["request"].update(values)
        self.change(update)

    def finish(self, outcome):
        def end(s):
            if isinstance(s.get("request"), dict):
                s["request"].update(state=outcome, ended=time.time())
                counts = s.setdefault("outcomes", {})
                counts[outcome] = counts.get(outcome, 0) + 1
        self.change(end)


class ResponseMetrics:
    """Only numeric usage and timing are retained; never content or request IDs."""
    def __init__(self, telemetry, streaming=False, started=None):
        self.telemetry = telemetry
        self.streaming = streaming
        self.log_mark = None
        self.started = time.monotonic() if started is None else started
        self.first = None
        self.last = 0
        self.chars = 0
        self.values = {}

    def observe(self, obj):
        if not isinstance(obj, dict):
            return
        usage = obj.get("usage")
        if isinstance(usage, dict):
            for src, dst in (("prompt_tokens", "input"), ("completion_tokens", "output")):
                value = usage.get(src)
                if type(value) is int and value >= 0:
                    self.values[dst] = value
            details = usage.get("prompt_tokens_details")
            if isinstance(details, dict) and type(details.get("cached_tokens")) is int:
                self.values["cached_tokens"] = details["cached_tokens"]
        timing = obj.get("timings")
        if isinstance(timing, dict):
            for src, dst in (("prompt_per_second", "pp"), ("predicted_per_second", "tg"),
                             ("cache_n", "cached_tokens"), ("prompt_n", "prefill_tokens"),
                             ("predicted_n", "output")):
                value = timing.get(src)
                if type(value) in (int, float) and 0 <= value < 1e12:
                    self.values[dst] = value
        choices = obj.get("choices")
        if isinstance(choices, list):
            for c in choices:
                if not isinstance(c, dict):
                    continue
                d = c.get("delta") or c.get("message") or {}
                content = [c.get("text")]
                if isinstance(d, dict):
                    content.extend(d.get(k) for k in ("content", "reasoning_content", "reasoning"))
                    if d.get("tool_calls"):
                        content.append(json.dumps(d["tool_calls"], ensure_ascii=False))
                for v in content:
                    if isinstance(v, str):
                        self.chars += len(v)
                if self.streaming and self.chars and self.first is None:
                    self.first = time.monotonic()

    def line(self, line):
        if line.startswith(b"data:"):
            try:
                self.observe(json.loads(line[5:]))
            except (ValueError, UnicodeError):
                pass

    def muse_headers(self, value):
        if not value:
            return
        try:
            obj = json.loads(value)
            for key, dest, factor in (("ttft_ms","ttft",.001),("prefill_tok_s","pp",1),("decode_tok_s","tg",1)):
                v = obj.get(key)
                if type(v) in (int,float) and 0 <= v < 1e12:
                    self.values[dest] = v*factor
            if self.values:
                self.values["metric_source"] = "Muse timing header"
        except (ValueError, TypeError, AttributeError):
            pass

    def mark_log(self, path):
        try:
            st = path.stat()
            self.log_mark = path, st.st_ino, st.st_size
        except OSError:
            pass

    def log_stats(self):
        # Opt-in for the known Muse numeric turn-stat record. Read only the
        # bounded new tail of this router-owned backend log. Keep no raw lines,
        # ids, or contents, and avoid attribution when more than one turn ended.
        if self.log_mark is None:
            return
        path, inode, start = self.log_mark
        try:
            with path.open("rb") as f:
                st = os.fstat(f.fileno())
                if st.st_ino != inode or not 0 <= st.st_size-start <= 262144:
                    return
                f.seek(start)
                matches = re.findall(
                    rb"llm_turn_stats [^\n]*?prompt_tokens=(\d+) reused_prompt_tokens=(\d+) "
                    rb"prefilled_prompt_tokens=(\d+) completion_tokens=(\d+) "
                    rb"prefill_ms=([\d.]+) prefill_tok_s=([\d.]+) "
                    rb"decode_ms=([\d.]+) decode_tok_s=([\d.]+)", f.read(262145))
            if len(matches) != 1:
                return
            inp, cached, prefilled, out = map(int, matches[0][:4])
            pp, tg = float(matches[0][5]), float(matches[0][7])
            if self.values.get("input", inp) != inp or self.values.get("output", out) != out:
                return
            if 0 <= cached <= inp and 0 <= pp < 1e9 and 0 <= tg < 1e9:
                self.values.update(input=inp, cached_tokens=cached, prefill_tokens=prefilled,
                                   output=out, pp=pp, tg=tg, metric_source="Muse turn stats")
        except (OSError, ValueError):
            pass

    def publish(self, force=False):
        now = time.monotonic()
        if not force and now - self.last < .75:
            return
        self.last = now
        vals = dict(self.values, output_chars=self.chars)
        if self.first is not None:
            vals.setdefault("ttft", self.first - self.started)
            elapsed = now - self.first
            if vals.get("input") is not None and vals.get("cached_tokens") is not None and vals["ttft"] > .005 and "pp" not in vals:
                vals["observed_pp"] = max(0, vals["input"]-vals["cached_tokens"])/vals["ttft"]
            if elapsed > .01:
                vals["chars_per_second"] = self.chars / elapsed
            if elapsed > .01 and "output" in vals and "tg" not in vals:
                vals["observed_tg"] = vals["output"] / elapsed
        self.telemetry.update(**vals)


def gpu_snapshot():
    try:
        result = subprocess.run(["nvidia-smi",
            "--query-gpu=name,utilization.gpu,memory.used,memory.total",
            "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True, timeout=1.5)
        return [line.strip().rsplit(", ", 3) for line in result.stdout.splitlines() if line.strip()]
    except (OSError, subprocess.SubprocessError):
        return []


def memory_snapshot():
    try:
        values = dict((line.split(":")[0], int(line.split()[1]))
                      for line in pathlib.Path("/proc/meminfo").read_text().splitlines()
                      if line.startswith(("MemTotal:", "MemAvailable:")))
        return values["MemTotal"] - values["MemAvailable"], values["MemTotal"]
    except (OSError, ValueError, KeyError):
        return None


def backend_rss(ctl):
    try:
        state = ctl.process_state()
        pid = state["identity"]["pid"] if state else (ctl.legacy_state() or {}).get("pid")
        if not pid:
            return None
        result = subprocess.run(["ps", "-eo", "pid=,ppid=,rss="],
                                capture_output=True, text=True, timeout=1, check=True)
        rows = [tuple(map(int, line.split())) for line in result.stdout.splitlines()]
        members = {int(pid)}
        while True:
            found = members | {p for p, parent, _ in rows if parent in members}
            if members == found:
                break
            members = found
        return sum(rss for p, _, rss in rows if p in members)
    except (AttributeError, OSError, ValueError, KeyError, subprocess.SubprocessError):
        return None


def disk_cache_bytes(path):
    if not path:
        return None
    try:
        root = pathlib.Path(path).expanduser()
        if not root.is_dir():
            return None
        size, count = 0, 0
        for directory, _, names in os.walk(root, followlinks=False):
            for name in names:
                p = pathlib.Path(directory) / name
                count += 1
                if count > 10000:
                    return None
                if p.is_file() and not p.is_symlink():
                    size += p.stat().st_size
        return size
    except OSError:
        return None


def snapshot(cfg, ctl, hardware=True):
    state = read_state(cfg.state_dir / "monitor.json")
    req = dict(state.get("request") or {})
    # OS PID is useful for recognizing stale request state after a daemon exit.
    if req and "ended" not in req:
        try:
            os.kill(int(req["pid"]), 0)
            if req.get("process_start") != proc_start(req["pid"]):
                raise OSError("router process changed")
        except (OSError, ValueError, KeyError):
            req["state"] = "interrupted (router stopped)"
    active = ctl.active()
    m = cfg.models.get(active, {})
    cache = m.get("monitor_cache", {})
    return dict(selected=ctl.selected(), active=active, suspended=bool(ctl.recovery() or ctl.old_recovery()),
                count=state.get("count", 0), outcomes=state.get("outcomes", {}),
                request=req, events=state.get("events", []),
                gpu=gpu_snapshot() if hardware else [], ram=memory_snapshot() if hardware else None,
                backend_rss=backend_rss(ctl) if hardware and active else None,
                context=m.get("context"), cache=cache,
                disk_bytes=disk_cache_bytes(cache.get("disk_path")) if hardware else None)


def _num(v, suffix=""):
    return f"{v:,}{suffix}" if v is not None else "-"


def _rate(v):
    return f"{v:.1f}" if v is not None else "-"


def selection_line(s):
    return (f"Selected: {s['selected'] or 'none'}  |  Active: {s['active'] or 'none'}"
            + ("  |  Suspended" if s["suspended"] else ""))


def status_lines(s):
    """Exactly eight rows, even without a request, cache, or GPU."""
    gpu = next((g for g in s["gpu"] if len(g) == 4), None)
    gpu_line = (f"{gpu[0]}  {gpu[1]:>3}%  |  VRAM {gpu[2]:>5} / {gpu[3]} MiB"
                if gpu else "GPU unavailable")
    if len(s["gpu"]) > 1:
        gpu_line += f"  (+{len(s['gpu'])-1} GPU)"
    ram = s.get("ram")
    ram_text = f"{ram[0]/1048576:5.1f} / {ram[1]/1048576:.1f} GiB" if ram else "-"
    rss = s.get("backend_rss")
    rss_text = f"{rss/1048576:.2f} GiB" if rss is not None else "-"
    c = s["cache"]
    details = []
    if c.get("ram_mib") is not None:
        details.append(f"RAM limit {c['ram_mib']:,} MiB")
    if c.get("prefix_entries") is not None:
        details.append(f"prefix entries {c['prefix_entries']}")
    if c.get("disk_path"):
        disk = s.get("disk_bytes")
        stored = f"{disk/1048576:.1f}" if disk is not None else "-"
        limit = c.get("disk_mib")
        details.append(f"disk {stored}" + (f"/{limit:,}" if limit is not None else "") + " MiB")
    r = s["request"]
    counts = s["outcomes"]
    rows = [
        f"GPU       {gpu_line}",
        f"RAM       Host {ram_text}  |  Backend RSS {rss_text} (process tree)",
        "Cache     " + ("  |  ".join(details) if details else "-") + "  |  KV bytes unknown",
        f"Requests  Total {s['count']:>6,}  |  OK {counts.get('completed',0):>6,}  |  Failed {counts.get('failed',0):>6,}",
    ]
    if not r:
        return rows + ["Latest    No router requests recorded yet.", "Tokens    -", "Reuse     -", "Live rate -"]
    inp = _num(r.get("input")) if r.get("input") is not None else "~" + _num(r.get("estimated_input"))
    out = _num(r.get("output")) if r.get("output") is not None else _num(r.get("output_chars",0))+" chars"
    elapsed = max(0, r.get("ended", time.time()) - r.get("started", time.time()))
    cached = r.get("cached_tokens")
    reuse = _num(cached, " tok") + (f" ({100*cached/r['input']:.1f}%)" if r.get("input") and cached is not None else "")
    def live_rate(key):
        if r.get(key) is not None:
            return _rate(r[key])
        observed = r.get("observed_"+key)
        return "~"+_rate(observed) if observed is not None else "-"
    pp, tg = live_rate("pp"), live_rate("tg")
    source = ("~ = wall-time estimate" if pp.startswith("~") or tg.startswith("~")
              else "backend measured" if pp != "-" or tg != "-" else "unreported")
    if tg == "-" and r.get("chars_per_second") is not None:
        source += f"; stream {_rate(r['chars_per_second'])} chars/s"
    return rows + [
        f"Latest    #{r.get('count','-')} {r.get('state','-'):<10} | {r.get('model') or r.get('requested','-')} | {elapsed:6.1f}s | attempt {r.get('attempt',0)}",
        f"Tokens    In {inp:>9} | Out {out:>10} | Images {r.get('images',0)} | Tools {'yes' if r.get('tools') else 'no'}",
        f"Reuse     {reuse} | Context {_num(r.get('context'))} | Output reserve {_num(r.get('output_budget'))}",
        f"Live rate PP {pp:>8} | TG {tg:>8} tok/s | TTFT {_rate(r.get('ttft'))}s | {source}",
    ]


def event_lines(s, event_limit=3, pad=False):
    if event_limit <= 0:
        return []
    rows = []
    for e in s["events"][-event_limit:]:
        stamp = datetime.datetime.fromtimestamp(e["time"]).strftime("%H:%M:%S")
        rows.append(f"{stamp}  {e['action']:<9} {e.get('old') or '-'} -> {e.get('new') or '-'} [{e.get('reason') or '-'}]")
    if pad:
        rows += [""] * (event_limit-len(rows))
    return rows


def render(s, event_limit=5):
    return "\n".join([selection_line(s), "", "SYSTEM / LATEST REQUEST", *status_lines(s),
                      "", "RECENT EVENTS", *event_lines(s, event_limit)])

def watch_telemetry(cfg, ctl):
    return render(snapshot(cfg, ctl))
