# LocalLLMRouter

![Project preview](docs/project-preview.webp)

A configurable, local-only model launcher and OpenAI-compatible router for Linux. A single endpoint exposes explicit models and ordered Auto profiles. No external inference API is used.

## Quick start

Python 3.10+; Linux for process ownership and file locking. No Python dependencies.

1. Copy `config.example.json` to `~/.config/local-llm-router/config.json` and replace every example model path, context, measured speed and port with values tested on your machine.
2. Run `python3 local_llm_router.py validate`.
3. Run `python3 local_llm_router.py serve` and point a client at `http://127.0.0.1:18086/v1`.
4. Select a manual model ID, an alias, or an Auto profile listed by `GET /v1/models`.

The CLI offers `menu`, `status`, `load MODEL_OR_NUMBER`, `select PROFILE`, `unload`, and `s` / `r` for suspend/resume. Set `LOCAL_LLM_ROUTER_CONFIG` or use `--config PATH` before the action. The menu and profiles use the same configuration, not hardcoded numbers. Keep existing model IDs stable when changing their menu numbers. Optional `current_profile` defines a compatible `current` ID: the resident model is used if it fits, otherwise the given model ID/alias/profile is used.

## Live monitor

Run the same `llm-router` command (or your local `llm` alias) in an interactive terminal. It refreshes every five seconds by default, keeps the existing number/Auto/Fixed/suspend/resume choices, and remains open after switching. Press **I** to change the refresh interval for this run (0.5–300 seconds), **F** to refresh now, or Q/Esc to leave. Run `llm-router --interval 10` for a different interval or set `"monitor_interval": 10` in the configuration to persist a default; `llm-router status` prints a one-time snapshot and `llm-router status --json` returns numeric data. A live-menu switch refuses a busy model rather than interrupting an active request.

The monitor reports total router requests and outcomes, current/last request stage and attempt, image count, tool presence, context and output budget, actual input/output usage where reported, cache-hit tokens, prefill/decode rates, streamed characters when tokens are not reported, and recent timestamped model transitions/retries. GPU utilization/VRAM comes from local nvidia-smi; host RAM is from /proc/meminfo. The fixed-position model table retains configured benchmark PP/TG values for comparison; the separate latest-request row shows real backend rates or explicitly marked wall-time estimates, alongside input/output size and cache reuse. Do not overwrite benchmarks with live rates: context length, cache hits, batching and image processing change throughput. These are per-request observations, not session averages. Only requests through this router are counted, and the count starts when monitoring is deployed. Approximate input is marked with ~; unsupported backend metrics are not invented. A stream can report usage only at the end. An opt-in `monitor_muse_stats: true` for a router-owned native Muse process requests its numeric timing header, and optionally reads its bounded numeric turn-stat log record, for measured rate and cache reuse, not prompt text. Muse streaming usage is requested internally; the additional usage-only chunk is suppressed unless the caller requested it. Streaming rates estimated from first/last output timing are explicitly labeled as estimates. No raw log lines are retained by the monitor.

Optional per-model `monitor_cache` describes verified backend settings: `ram_mib`, `prefix_entries`, `disk_path`, `disk_mib`. The display distinguishes configured RAM/disk limits from measured stored disk bytes, and actual reused tokens when reported. The router cannot infer live KV allocation bytes from whole-process VRAM or RAM. Monitoring does not change cache settings, inference policy or power controls. Telemetry keeps only counters, the latest numeric request record, and 60 recent transition events in the private state directory; no prompt, response text, session ID or tool arguments are persisted. Writes are rate-limited during streaming. No background hardware polling occurs when the monitor is closed.

## Auto and start-model selection

A profile is an ordered list of model IDs. Define multiple profiles, e.g. `auto`, `auto-from-power`, and `auto-from-long`. The client selects its intended starting tier using the profile name, without binding the whole conversation to one backend.

- Choose the first model on the path that can accept the estimated whole input, image count, tools and requested output budget.
- The local heuristic is deliberately conservative, not an exact tokenizer. It excludes image base64/URLs and adds per-image token budgets. An optional model-specific `token_count_command` receives the JSON request on stdin and returns an integer encompassing the complete input, including wrappers, images and tools. If it fails, the heuristic remains available. It must be a trusted local command.
- Supply an opaque unique conversation ID using the `X-LocalLLM-Session` header or the extra JSON field `router_session`. The router remembers the last successful tier for that profile and session, and never automatically steps down. Use a new ID for a new chat, or set `X-LocalLLM-New-Session: 1` / `router_new_session: true` to reset. This state is memory-only, bounded and does not contain conversation text.
- For clients that do not send conversation IDs, the router can approximate full-history affinity using an ephemeral hash of the initial system/developer prefix and first user turn. One initial user turn starts afresh; continuations with assistant/tool history may stay promoted. It cannot distinguish identical starts, changing system prompts or compacted histories reliably. Disable this heuristic with `infer_session: false` for strictly stateless routing. Explicit conversation IDs are preferred.
- An explicit model ID or alias does not auto-fallback.
- Retry recognized context/OOM/backend availability failures or startup crashes on the next eligible model, up to `max_attempts`. Do not bypass launcher safety failures such as busy GPU or unknown process ownership. Streaming role-only chunks are buffered; once text, reasoning, tool calls or another meaningful output reaches the caller, no automatic replay is attempted. External tools are executed by the client, not the router.

Request example:

```sh
curl http://127.0.0.1:18086/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'X-LocalLLM-Session: a-new-opaque-id' \
  -d '{"model":"auto-from-power","messages":[{"role":"user","content":"Hello"}],"max_tokens":128,"stream":true}'
```

The `X-LocalLLM-Model` response header identifies the selected configured model. Backend response content is otherwise preserved.

## Backend drivers

### Generic foreground process

Menu columns can be customized with optional `purpose`, `context_label`, `prefill`, `generation`, `image_label` and `vram`. Use measured local values rather than benchmark guesses. Each model has an argv-array `command`, loopback `base_url`, `backend_model`, context, vision and tool capability. The router starts a private process group, records Linux PID/start time/UID/group, verifies health, and stops only that verified group. A server must run in the foreground (no daemonizing). An optional `preflight` argv command can reject a model before replacing the previous one. The generic driver does not estimate arbitrary GPU allocations or kill external processes; set verified limits and preflight in your local config. Unknown occupied ports fail closed. The default health probe verifies the model in `/v1/models`; custom `health_path` may be set. A failed graceful termination is reported, not forcibly overridden. Optional `cwd` sets the backend working directory. The private backend log may capture output from the selected engine; disable prompt logging at the engine. Optional `thinking: muse` maps the router's effort levels to Muse's low/medium/high, while `qwen4`, `qwen` and `binary` support their local templates.

Configure backend-specific settings in argv, e.g. supported RAM cache/disk cache flags for a verified llama.cpp version. Disk cache can hold private prompt content; use a private 0700 directory, restrictive permissions, an explicit capacity limit and a tested implementation. Do not turn on disk persistence just because a CLI flag exists.

### Existing verified launcher adapter

`config.legacy.example.json` shows how to keep an established Linux launcher, preserving its model startup/preflight and process-ownership checks. Configure `legacy.command`, `legacy.module` (a Python launcher exposing `managed_model_states()` with model keys), and `legacy.lock` (shared lock used by its own CLI). Models specify `legacy_model` and optional `load_args`, such as a context argument. To define multiple configured profiles sharing one host backend, use distinct IDs and matching `legacy_context` values if the host state provides verified context lengths. The default is `--no-wait`; unload defaults to `0 --no-wait`. The adapter holds the old lock shared through the complete inference request, including native process-backed models, and verifies the active model before forwarding. Legacy model entries may also specify a trusted local `preflight` command to reject a switch before the current native process is unloaded. Mixed generic/legacy backends are supported with exclusive switching; unrecognized services are not signaled. Keep the old host launcher available as a separate command for specialist GPU review and unsupported flags. Configure an optional `legacy.suspend_record` pointing to that launcher's actual checkpoint (and ensure its command invokes the original launcher, not the router). The router delegates suspend/resume of legacy residents to the old launcher when it exposes `loaded_selection()`, preserving its exact model/context/Ollama recovery. Native residents use the router's own checkpoint. Both suspend/resume methods require the caller to hold `Controller.exclusive()`; an external power helper can hold that lock across sleep without holding the legacy lock while invoking the legacy CLI. Check `Controller.pending()` to detect either recovery record. For native suspend, the checkpoint records the selected mode, canonical active ID and boot ID before stopping anything. A second suspend is idempotent; resume refuses an unexpected active model and retains the checkpoint on failure. Resume may wait up to `resume_preflight_timeout` seconds (default 5, maximum 30) for a configured safety preflight to pass after unload, without bypassing it or repeatedly attempting model activation. A previous-boot native recovery requires operator review. Requests cannot load models while suspended. Existing legacy safety inspections remain host-specific.

For installations using a Unix socket bridge, set `listen.unix_socket` to a private path. Stop the previous bridge before deployment; a live socket or another file will never be replaced. A stale own socket with no listener can be recovered after a crash. HTTP is always loopback. Integrating a client (including OpenClaw or Open WebUI) means configuring its provider endpoint and model catalog/profile names. No client-specific requirement is built into the router.

## Privacy and limits

Use only within a trusted local account. There is no HTTP multi-user authentication or public LAN exposure. Private config/state and optional backend logs stay out of the repository. The router does not log prompts, tool arguments, or tokens. Backends can still log content themselves; configure their logging accordingly. Model loading and requests are serialized, including CLI actions. This prioritizes correctness on a single GPU. Cache affinity is strongest when staying on one backend. Switching engines/quantizations usually requires re-prefill.

## Tests

`python3 -m unittest -v test_router` runs synthetic local HTTP servers and a fake controller. No GPU, downloaded model, credentials, or paid API needed. It checks model listing, request routing, session promotion/reset, image/tool constraints, OOM retry, and streaming safety. Real model health and GPU constraints must be verified separately for each installed backend.

MIT licensed.


## OpenClaw catalog synchronization

Once an OpenClaw provider already points to the router, sync its catalog from the same private router JSON rather than maintaining a second list of models:

```sh
python3 sync_openclaw.py --config ~/.config/local-llm-router/config.json \
  --gateway ~/.openclaw/openclaw.json --provider tabby --agent local-llm \
  --primary auto --utility current --dry-run
```


Remove the dry-run flag to write the existing gateway config atomically after creating a unique private backup (0700 directory, 0600 file). Repeat for any separate gateway; use --defaults for an existing agents.defaults instead of or alongside --agent. Omit --primary/--utility to preserve those fields. Only the selected provider catalog and selected agent mappings are changed; fallbacks, network/provider settings, secrets, and unrelated agents/providers are preserved. Existing model IDs and stable aliases such as llm-1 must be present in the router config. Numbered concrete models receive local-N aliases; Auto profiles retain their configured names. Old models not in the router config are removed from the selected catalog/mappings unless --keep-extra is specified. The helper doesn't restart or reconfigure services.

For native→legacy transitions, settle_after_unload (default 3 seconds, configurable globally or per target) waits for sampled GPU utilization to settle; the host launcher still performs its own real safety checks. An optional target post_unload_preflight command can wait for a verified local readiness condition for at most post_unload_timeout seconds. Neither bypasses a busy/unmanaged GPU.


## Terminal selection and Auto

Set `selected_profile` to a configured concrete ID or Auto profile in the private config to advertise the virtual API model `selected`. It follows the terminal's private persistent choice, while explicit API IDs (including `auto`, named Auto profiles and compatibility aliases) keep their existing independent meaning. Configure a client to use `selected` once if you want the shell menu to control its subsequent requests. Explicitly selecting a new mode resets its selected-client session affinity. No prompts are persisted.

Launch `llm-router` (or `python3 local_llm_router.py`): pick a numbered Auto-start model when mapped, or press **A** for any custom Auto route. Press **X** for an explicitly Fixed model, which does not auto-upgrade. The menu shows both selected mode and currently active backend. Auto selection preloads its initial model without generating text by default; set `preload_auto: false` to defer this until the first request. A failed preflight/loading does not save the new selection. Configure ordered profiles and model numbers in the same JSON file. Optional `numbered_profiles` maps menu numbers (as JSON string keys) to Auto profile IDs; each profile must begin with that numbered model. For example, `"numbered_profiles": {"1": "auto", "2": "auto-from-power"}`. Unmapped numbers keep their prior fixed behavior. `llm-router 2` follows that mapping, while `llm-router fix 2` forces the concrete model. Explicit concrete API model IDs always stay fixed. Unnumbered concrete variants (e.g. alternate contexts) remain selectable with `llm-router fix MODEL_ID`. `llm-router 0` unloads the resident while retaining the selected mode; the next permitted request may reload it. `llm-router s` instead blocks requests until `llm-router r`, restoring the previously resident model without changing the selected Auto profile. Use `--json` for machine-readable suspend/resume output. Existing power scripts should continue using the original launcher until adapted to the router lock and checkpoint protocol.

`sync_openclaw.py --primary selected` configures the selected agent to follow this virtual model. The provider's advertised context/modalities describe the union of available local models; the chosen manual mode may have tighter limits. This setting does not cause explicit model IDs to switch automatically.
