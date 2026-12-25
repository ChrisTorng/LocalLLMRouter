# LocalLLMRouter

A configurable, local-only model launcher and OpenAI-compatible router for Linux. A single endpoint exposes explicit models and ordered Auto profiles. No external inference API is used.

## Quick start

Python 3.10+; Linux for process ownership and file locking. No Python dependencies.

1. Copy `config.example.json` to `~/.config/local-llm-router/config.json` and replace every example model path, context, measured speed and port with values tested on your machine.
2. Run `python3 local_llm_router.py validate`.
3. Run `python3 local_llm_router.py serve` and point a client at `http://127.0.0.1:18086/v1`.
4. Select a manual model ID, an alias, or an Auto profile listed by `GET /v1/models`.

The CLI offers `menu`, `status`, `load MODEL_OR_NUMBER`, and `unload`. Set `LOCAL_LLM_ROUTER_CONFIG` or use `--config PATH` before the action. The menu and profiles use the same configuration, not hardcoded numbers. Keep existing model IDs stable when changing their menu numbers. Optional `current_profile` defines a compatible `current` ID: the resident model is used if it fits, otherwise the given model ID/alias/profile is used.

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

`config.legacy.example.json` shows how to keep an established Linux launcher, preserving its model startup/preflight and process-ownership checks. Configure `legacy.command`, `legacy.module` (a Python launcher exposing `managed_model_states()` with model keys), and `legacy.lock` (shared lock used by its own CLI). Models specify `legacy_model` and optional `load_args`, such as a context argument. To define multiple configured profiles sharing one host backend, use distinct IDs and matching `legacy_context` values if the host state provides verified context lengths. The default is `--no-wait`; unload defaults to `0 --no-wait`. The adapter holds the old lock shared through the complete inference request, including native process-backed models, and verifies the active model before forwarding. Legacy model entries may also specify a trusted local `preflight` command to reject a switch before the current native process is unloaded. Mixed generic/legacy backends are supported with exclusive switching; unrecognized services are not signaled. Existing host-specific actions, including `llm s`, `llm r`, power/suspend and GPU process review, remain with the already-tested launcher. Do not replace its symlink or power scripts. The old host launcher does not manage a native process started by this router: run the new router's `unload` first before invoking those old power/suspend actions. Auto models load on the first request, not merely when the profile is displayed. Explicit `load` preloads a manual model.

For installations using a Unix socket bridge, set `listen.unix_socket` to a private path. Stop the previous bridge before deployment; a live socket or another file will never be replaced. A stale own socket with no listener can be recovered after a crash. HTTP is always loopback. Integrating a client (including OpenClaw or Open WebUI) means configuring its provider endpoint and model catalog/profile names. No client-specific requirement is built into the router.

## Privacy and limits

Use only within a trusted local account. There is no HTTP multi-user authentication or public LAN exposure. Private config/state and optional backend logs stay out of the repository. The router does not log prompts, tool arguments, or tokens. Backends can still log content themselves; configure their logging accordingly. Model loading and requests are serialized, including CLI actions. This prioritizes correctness on a single GPU. Cache affinity is strongest when staying on one backend. Switching engines/quantizations usually requires re-prefill.

## Tests

`python3 -m unittest -v test_router` runs synthetic local HTTP servers and a fake controller. No GPU, downloaded model, credentials, or paid API needed. It checks model listing, request routing, session promotion/reset, image/tool constraints, OOM retry, and streaming safety. Real model health and GPU constraints must be verified separately for each installed backend.

MIT licensed.
