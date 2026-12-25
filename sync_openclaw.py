#!/usr/bin/env python3
"""Synchronize only the chosen OpenClaw provider and agent model catalog."""
from __future__ import annotations

import argparse
import copy
import datetime
import json
import os
import pathlib
import stat
import sys
import tempfile

from local_llm_router import Config, expand_path


def number(model):
    return int(model.get("number", 1000000))


def label_and_alias(cfg, ident):
    if ident in cfg.models:
        m = cfg.models[ident]
        if "number" in m:
            label = " · ".join(str(x) for x in (m["number"], m.get("purpose"), m["name"]) if x)
            return label, "local-" + str(m["number"])
        return m["name"], m.get("openclaw_alias", "local-" + ident)
    if ident in cfg.aliases:
        m = cfg.models[cfg.aliases[ident]]
        return "Compatibility · " + m["name"] + " (" + ident + ")", "local-" + ident
    if ident in cfg.profiles:
        start = cfg.models[cfg.profiles[ident][0]]
        return "Auto · " + start["name"] + " (" + ident + ")", ident
    if ident == "selected" and cfg.selected_profile:
        return "Terminal selected", "local-selected"
    if ident == "current" and cfg.current_profile:
        return "Current resident", "local-current"
    raise ValueError("unknown router model")


def catalog(cfg, existing, keep_extra=False):
    entries = {m["id"]: copy.deepcopy(m) for m in existing}
    public = {m["id"]: m for m in cfg.public_models()}
    order = sorted(cfg.models, key=lambda ident: number(cfg.models[ident]))
    order += list(cfg.profiles)
    order += list(cfg.aliases)
    if cfg.current_profile:
        order.append("current")
    if cfg.selected_profile:
        order.append("selected")
    if len(order) != len(public) or set(order) != set(public):
        raise ValueError("router model catalog disagrees with its model IDs")
    result = []
    aliases = {}
    for ident in order:
        advertised = public[ident]
        label, alias = label_and_alias(cfg, ident)
        if not isinstance(alias, str) or not alias or alias in aliases.values():
            raise ValueError("router catalog has duplicate or invalid OpenClaw aliases")
        aliases[ident] = alias
        model = entries.pop(ident, {
            "id": ident,
            "reasoning": True,
            "maxTokens": 8192,
            "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
            "compat": {"supportsUsageInStreaming": True, "maxTokensField": "max_tokens"},
        })
        canonical = cfg.models.get(cfg.aliases.get(ident, ident))
        context = advertised["context_length"]
        model.update(name=label, contextWindow=context, input=advertised["input_modalities"])
        maximum = (canonical or {}).get("openclaw_max_tokens",
                                       (canonical or {}).get("max_output", model.get("maxTokens", 8192)))
        model["maxTokens"] = min(context, int(maximum))
        if model["maxTokens"] <= 0:
            raise ValueError("invalid OpenClaw output budget")
        if canonical and "reasoning" in canonical:
            model["reasoning"] = bool(canonical["reasoning"])
        result.append(model)
    if keep_extra:
        result.extend(entries.values())
    return result, aliases


def update_agent(agent, provider, aliases, primary=None, utility=None, keep_extra=False):
    prefix = provider + "/"
    mapping = agent.setdefault("models", {})
    if not isinstance(mapping, dict):
        raise ValueError("selected agent's models mapping is invalid")
    alias_names = set(aliases.values())
    for key in list(mapping):
        if not key.startswith(prefix):
            # Never change another provider's alias to resolve a conflict.
            if isinstance(mapping[key], dict) and mapping[key].get("alias") in alias_names:
                raise ValueError("another provider already uses a generated alias")
            continue
        ident = key[len(prefix):]
        if ident not in aliases:
            if not keep_extra:
                del mapping[key]
            elif isinstance(mapping[key], dict) and mapping[key].get("alias") in alias_names:
                mapping[key].pop("alias")
        elif isinstance(mapping[key], dict):
            # Preserve per-model agent settings, replacing only aliases.
            mapping[key]["alias"] = aliases[ident]
        else:
            raise ValueError("selected agent model entry is invalid")
    for ident, alias in aliases.items():
        mapping.setdefault(prefix + ident, {})["alias"] = alias
    if primary is not None:
        if primary not in aliases:
            raise ValueError("primary is not in the router catalog")
        current = agent.get("model")
        if current is None:
            agent["model"] = {"primary": prefix + primary}
        elif isinstance(current, dict):
            current["primary"] = prefix + primary
        elif isinstance(current, str):
            agent["model"] = prefix + primary
        else:
            raise ValueError("selected agent's primary model structure is invalid")
    if utility is not None:
        if utility not in aliases:
            raise ValueError("utility model is not in the router catalog")
        agent["utilityModel"] = prefix + utility


def synchronize(cfg, data, provider, agents=(), defaults=False, primary=None, utility=None, keep_extra=False):
    updated = copy.deepcopy(data)
    try:
        selected_provider = updated["models"]["providers"][provider]
        if not isinstance(selected_provider["models"], list):
            raise ValueError("existing provider model list is invalid")
        chosen = []
        if defaults:
            chosen.append(updated["agents"]["defaults"])
        for agent in agents:
            chosen.append(updated["agents"]["entries"][agent])
    except (KeyError, TypeError):
        raise ValueError("selected provider or agent does not exist") from None
    if not chosen:
        raise ValueError("select at least one existing agent or --defaults")
    models, aliases = catalog(cfg, selected_provider["models"], keep_extra)
    selected_provider["models"] = models
    for agent in chosen:
        if not isinstance(agent, dict):
            raise ValueError("selected agent structure is invalid")
        update_agent(agent, provider, aliases, primary, utility, keep_extra)
    return updated, len(models), len(chosen)


def atomic_update(path, old_bytes, data, backup_dir=None):
    path = pathlib.Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("gateway must be an existing regular, non-symlink file")
    if path.stat().st_uid != os.getuid():
        raise ValueError("gateway configuration is not owned by this account")
    if path.read_bytes() != old_bytes:
        raise ValueError("gateway changed during synchronization; retry")
    parent = pathlib.Path(backup_dir) if backup_dir else path.parent / "backups"
    parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Use a uniquely named 0700 directory even when the backups parent is shared.
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup = pathlib.Path(tempfile.mkdtemp(prefix="router-sync-" + stamp + "-", dir=parent))
    backup_file = backup / path.name
    fd = os.open(backup_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as out:
        out.write(old_bytes)
        out.flush()
        os.fsync(out.fileno())
    fd, temp_path = tempfile.mkstemp(prefix=".router-sync-", suffix=".tmp", dir=path.parent)
    temp_path = pathlib.Path(temp_path)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            json.dump(data, out, ensure_ascii=False, indent=2)
            out.write("\n")
            out.flush()
            os.fsync(out.fileno())
        if path.read_bytes() != old_bytes:
            raise ValueError("gateway changed during synchronization; retry")
        os.replace(temp_path, path)
        # Persist the directory entry in addition to the file.
        dirfd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(dirfd)
        finally:
            os.close(dirfd)
    finally:
        temp_path.unlink(missing_ok=True)
    return backup_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="LocalLLMRouter JSON configuration")
    parser.add_argument("--gateway", required=True, help="existing OpenClaw JSON configuration")
    parser.add_argument("--provider", required=True)
    parser.add_argument("--agent", action="append", default=[], help="existing agent entry (repeatable)")
    parser.add_argument("--defaults", action="store_true", help="also update existing agents.defaults")
    parser.add_argument("--primary", help="router model ID, alias or Auto profile")
    parser.add_argument("--utility", help="router model ID, alias or Auto profile")
    parser.add_argument("--keep-extra", action="store_true", help="retain old entries for this selected provider")
    parser.add_argument("--backup-dir", help="private backup parent, default next to gateway config")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        cfg = Config.load(expand_path(args.config))
        # expanduser/vars but do not resolve symlinks before validation
        path = pathlib.Path(os.path.expandvars(os.path.expanduser(args.gateway)))
        if path.is_symlink() or not path.is_file():
            raise ValueError("gateway must be an existing regular, non-symlink file")
        old = path.read_bytes()
        data = json.loads(old)
        updated, count, chosen = synchronize(cfg, data, args.provider, args.agent, args.defaults,
                                              args.primary, args.utility, args.keep_extra)
        if args.dry_run:
            print(f"Dry run: {count} models / {chosen} selected agent configurations; no files changed")
        elif updated == data:
            print(f"Already synchronized: {count} models / {chosen} selected agent configurations")
        else:
            backup = atomic_update(path, old, updated, expand_path(args.backup_dir) if args.backup_dir else None)
            print(f"Synchronized {count} models / {chosen} selected agent configurations; private backup created: {backup}")
        return 0
    except (OSError, ValueError, TypeError, KeyError) as error:
        # Never dump JSON, secrets, traceback or arbitrary invalid value text.
        print("Synchronization refused: " + type(error).__name__, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
