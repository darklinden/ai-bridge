# ai-bridge

A lightweight Rust HTTP proxy that lets local **Anthropic Messages**, **OpenAI Chat Completions**, and **OpenAI Responses** clients all talk to a single configured upstream API. Requests are translated from the local entry format to the upstream format, forwarded, and the response translated back — so existing SDKs and CLIs keep working unchanged while you point them at a different backend.

Every request/response pair is also written out as a single-line log, which makes `ai-bridge` useful as a conversation viewer alongside its job as a gateway.

What you get:

- **Three local endpoints, one upstream** — `/v1/messages`, `/v1/chat/completions` and `/v1/responses`, all forwarding to one upstream chosen by the profile.
- **Model metadata** — `GET /v1/models` reports the profile's model and, when declared, its context window, so local launchers can size themselves without reading the profile file.
- **Conversion in both directions**, streaming included, with cross-format paths (e.g. Chat entry → Responses upstream) bridged through Anthropic.
- **TOML profiles** — keep several upstreams side by side and switch by name; nothing is configured through the environment.
- **Optional image description** — a text-only upstream can be shown images described by a separately configured vision model.
- **Inbound token auth** for local clients, permissive CORS, and a 200 MiB request-body limit.

This file describes the program as it ships today. Where it disagrees with [`docs/requirements.md`](docs/requirements.md), the requirement is the target and the difference is tracked as a known deviation in [`docs/implementation.md`](docs/implementation.md) § 8.

## Requirements

- Rust 1.87 or newer (stable toolchain, edition 2021; the floor is `rust-version` in `Cargo.toml`). Install with [rustup](https://rustup.rs/).

## Build & run

```bash
cargo build --release
```

Create a profile config (see below), then:

```bash
./target/release/ai-bridge            # loads the recorded profile (default.toml on first run)
./target/release/ai-bridge deepseek   # loads ~/.ai-bridge/deepseek.toml
```

You should see:

```
ai-bridge listening on 127.0.0.1:18650
  → profile   = default (/Users/you/.ai-bridge/default.toml)
  → upstream  = oai-chat https://api.example.com/v1/chat/completions
  → model     = deepseek-v4-flash
  ...
```

### Quick start

Just launch once — a missing config file reports an error **and** drops a fully-commented starter template at `~/.ai-bridge/default.toml`:

```bash
./target/release/ai-bridge        # errors + writes ~/.ai-bridge/default.toml template
$EDITOR ~/.ai-bridge/default.toml # fill in the three required keys
./target/release/ai-bridge        # up and running
```

Existing files are never overwritten. Copy `default.toml` under another name to keep several upstream configs side by side; `ai-bridge --list` shows what's available.

## CLI usage

| Command | Behavior |
| --- | --- |
| `ai-bridge` | Serve using the recorded profile (`~/.ai-bridge/default.toml` on first run). |
| `ai-bridge <profile>` | Serve using `~/.ai-bridge/<profile>.toml`. Profile names accept letters, digits, `_`, `-`. |
| `ai-bridge -l`, `--list` | List available profiles (`*` marks the current selection). Missing/empty directory prints a hint, not an error. |
| `ai-bridge -h`, `--help` | Show usage. |

Startup config problems exit with status 1 and a `configuration error:` message naming the exact file and cause (missing file, TOML syntax, unknown key, missing required key); CLI misuse exits with status 2 plus usage.

## Configuration

One file = one upstream configuration, stored as `~/.ai-bridge/<profile>.toml`. Unknown keys are rejected at startup to catch typos.

Every successful launch records the served profile in `~/.ai-bridge/.settings.toml` — a dot-prefixed file auto-managed by `ai-bridge` that holds `current_profile = "<name>"` (so `ai-bridge a` then `ai-bridge b` switches the recorded selection). A bare `ai-bridge` launch re-serves the recorded profile; a missing, corrupt, or keyless record falls back to `default`, while a recorded name that is invalid or whose file was deleted errors exactly like typing `ai-bridge <name>`. `--list` marks the current selection with `*` and ignores all dot-prefixed files, so the settings file never shows up as a profile; a missing or corrupt settings file only means `--list` shows no marker. Saving the selection is best-effort: a read-only config dir still serves, with a WARN.

```toml
# ---- required ----
upstream_type = "oai-chat"     # anthropic-messages | oai-chat | oai-responses (trimmed+lowercased)
url     = "https://api.example.com/v1/chat/completions"
api_key = "sk-your-upstream-key"   # exactly one of api_key / api_key_command; Bearer for OpenAI-style, x-api-key for Anthropic
# api_key_command = ["bw", "get", "password", "ai-bridge-deepseek"]  # alternative to api_key: argv run once at startup
# api_key_command = ["security", "find-generic-password", "-a", "deepseek", "-s", "ai-bridge", "-w"]  # macOS Keychain alternative

# ---- optional ----
model             = "deepseek-v4-flash"  # forced onto every request; default deepseek-v4-flash
context_window    = 262144               # client-facing metadata; the proxy never uses it
listen_addr       = "127.0.0.1"          # default 127.0.0.1 (loopback only; use 0.0.0.0 to expose)
listen_port       = 18650                # default 18650
auth_key          = "local-token"        # inbound auth for local clients; absent = auth disabled
vision_supplement = false                # default false: images pass through untouched
session_header    = "x-opencode-session" # header the upstream wants a per-conversation id in; absent = send none

[headers]                      # extra upstream headers, overriding defaults
X-Tenant = "default"

[reasoning]                    # outbound reasoning policy
thinking = true                # master switch, default true
effort   = "max"               # default max; off/drop/none/disable/disabled removes the field;
                               # any other value passes through lowercased verbatim (e.g. xhigh)

[extra_body]                   # extra JSON fields merged into every outgoing request body
providerOptions = { gateway = { only = ["deepseek"] } }  # e.g. pin a gateway's provider list

[vision]                       # optional vision model for image description (all three keys required; api_key may be api_key_command)
url      = "https://vl.example.com/v1/chat/completions"  # format inferred: /responses, /messages, else chat
api_key  = "sk-your-vision-key"
# api_key_command = ["bw", "get", "password", "ai-bridge-vision"]  # alternative to api_key
# api_key_command = ["security", "find-generic-password", "-a", "ai-bridge-vision", "-s", "ai-bridge", "-w"]  # macOS Keychain
model    = "vl-model"
prompt_mode = "auto"           # auto | general | ui | compact; unknown falls back to auto
prompt   = ""                  # non-blank overrides prompt_mode
max_tokens = 1024              # 0 omits the field entirely
[vision.headers]               # extra headers for vision requests
```

Key semantics:

- `model` — every request body has its `model` replaced by this value; a client-supplied model never reaches the upstream.
- `api_key_command` — replaces a literal `api_key` (exactly one of the two must be set; same as `[vision].api_key_command`). It is a non-empty argv array, run directly with no shell once while the profile loads (before the listener binds; `--list` never runs it and no request re-runs it), inheriting the environment and working directory with stdin closed. Its stdout, after trailing newlines are trimmed, must be one non-blank UTF-8 line and becomes the key in memory. A missing program, non-zero exit, or empty / multiline / non-UTF-8 output fails startup; the error names the command (and the exit status on a non-zero exit) but never includes stdout. Never put a literal token in the configured argv — it is visible to `ps` and stored in the profile. See [Fetching the key with a startup command](#fetching-the-key-with-a-startup-command) for Bitwarden `bw` and macOS Keychain recipes. (ADR-0018)
- `context_window` — the selected model's context window, in tokens. It is client-facing metadata: the proxy never uses it for forwarding and never sends it upstream, so it cannot change a request. It lives in the profile because the profile is the only place a model enters the system (ADR-0013, ADR-0016); clients read it from `GET /v1/models` as `max_input_tokens` (ADR-0017). Absent means "not declared" and `0` is rejected at startup.
- `[reasoning] effort` — the single source of truth for the outgoing effort value; only stamped when the client actually asked for reasoning. No per-model mapping exists.
- `[extra_body]` — vendor-specific JSON fields merged (recursively) into every outgoing request body for the main upstream; the configured value wins on conflict, and new keys are appended in a fixed key order so the same profile always serialises identically. It applies to all three entries and to pass-through (which is *unconverted*, not *unmodified*), but never to `[vision]` calls. Keys the proxy owns are rejected at startup rather than silently ignored: `model`, `stream`, `messages`, `input`, plus `thinking` (anthropic-messages), `reasoning_effort` (oai-chat), `reasoning.effort` (oai-responses) and `stream_options.include_usage` (oai-chat). TOML date/time values are rejected because they have no exact JSON form. (ADR-0014)
- `[vision]` — enabled only when `url`, `api_key` or `api_key_command`, and `model` are all present and non-blank; otherwise vision logs which keys are missing and disables itself. The endpoint's format is inferred from its path today; making it an explicit declaration is a pending change (see the deviations list linked above).
- `session_header` — names the header some upstreams use to identify one conversation across its requests (OpenCode Go requires `x-opencode-session` and answers `400` without it). Off by default, so no other upstream receives a vendor header. When set, every main-upstream request carries it: a usable client-supplied value is forwarded as sent, otherwise an id is derived from the conversation's opening (system prompt + first user message) and stays stable as the conversation grows — no state is kept. The name is validated at startup (a blank name, an unusable name, or one the proxy controls itself such as `authorization`, `host` or `content-length` fails the launch). `[headers]` with the same name still overrides it, `[vision]` calls never carry it, and the request log is unchanged. (ADR-0015)
- Configuration comes only from the profile file, and no configuration *value* is read from the environment; `RUST_LOG` (a `tracing` filter, default `info`) is the one exception. `api_key_command` inherits the process environment like any child process (for example `BW_SESSION` when the command is `bw`), but no ai-bridge setting is read from it. The directory holding `~/.ai-bridge` is not configuration either: it is the platform home directory — `HOME` on POSIX, `USERPROFILE` on Windows, where `HOME` is deliberately ignored (ADR-0005).

### Fetching the key with a startup command

`api_key_command` is provider-neutral: ai-bridge runs the argv array directly, once at startup, with no shell and stdin closed, and takes the single non-blank line printed on stdout as the key. The program must be installed and on the `PATH` inherited by ai-bridge, and it must be able to produce the secret without a terminal prompt. Two examples follow.

**Bitwarden CLI (`bw`).** The CLI is separate from the desktop app's SSH agent. Recent official versions can ask the running desktop app to unlock with Touch ID: `bw unlock` does so when run in a terminal without a supplied password, provided Bitwarden Desktop is running with biometric unlock enabled for the same account. Store the API key as the password of a login item, then unlock in the shell that launches ai-bridge so the child inherits `BW_SESSION`:

```bash
export NODE_EXTRA_CA_CERTS="$HOME/.config/Bitwarden/certificate.crt"
unset BW_QUIET
export BW_SESSION="$(bw unlock --raw)"
./target/release/ai-bridge deepseek
unset BW_SESSION
```

```toml
api_key_command = ["bw", "get", "password", "<uuid>"]
```

Do not set `BW_QUIET=true`: it suppresses the raw session key and other command output. `--raw` prints only the session key on stdout; keep it in the environment, never in the profile. That session is reused by later `bw get` calls without another Touch ID prompt. `bw get password` searches by name, username, notes and URI, so prefer the item's UUID when names might collide. If Touch ID is unavailable or cancelled, `bw unlock` can fall back to its master-password prompt. Do not put `bw unlock` itself in `api_key_command`: the child has stdin closed and cannot answer that prompt.

For a private HTTPS server, `NODE_EXTRA_CA_CERTS` must name a PEM CA certificate trusted for that server. The Node-based `bw` CLI inherits it from the shell that launches ai-bridge. Node does not necessarily use roots trusted by macOS here; in particular, `--use-system-ca` did not make Homebrew `bw` trust a CA stored only in the login keychain. Pointing `NODE_EXTRA_CA_CERTS` at the server's leaf certificate is also insufficient when a separate root signs it. Omit the variable when Node already trusts the server's chain. Do not substitute `NODE_TLS_REJECT_UNAUTHORIZED=0`, which disables certificate verification.

**macOS Keychain (`security`).** A generic-password item in the login keychain can be read with Apple's `security` tool. The two helper scripts in this repository store one item per `<key name>`: the key name becomes the item's account and the service is always `ai-bridge`. Save reads the API key from the clipboard (`pbpaste`) and writes it with `-T ""`, so the item trusts no application: every read must be confirmed by you. Check prints only the character count after access is allowed:

```bash
# copy the API key to the clipboard first
./save-api-key.sh deepseek
./check-api-key.sh deepseek
```

```toml
api_key_command = ["security", "find-generic-password", "-a", "deepseek", "-s", "ai-bridge", "-w"]
```

`security -w` prints only the password; ai-bridge trims its trailing newline. When ai-bridge loads the profile, the command runs once and macOS asks you to confirm access for `security`; choose Allow (not Always Allow, which would add `security` to the item's trusted applications). Because ai-bridge keeps the resolved key in memory and reads it only at startup, there is one confirmation per process start; a failed or denied read makes `security` exit non-zero and ai-bridge fail startup with a configuration error. The login keychain also has to be unlocked. The secret is protected at rest by macOS Keychain rather than Bitwarden, and each read is gated by your confirmation.

`save-api-key.sh` keeps the value out of shell history and terminal echo, but passing it to `security -w <value>` still exposes it briefly in that process's argv. Updating an existing item passes `-T ""` as well, so once macOS authorizes the access-control change the item again trusts no application. The equivalent manual write is `security add-generic-password -U -a deepseek -s ai-bridge -T "" -w`, which prompts twice for the value. Use another key name (for example `ai-bridge-vision`) for `[vision].api_key_command`.

To move one existing Keychain key into Bitwarden, run:

```bash
./keychain-to-bw.sh deepseek
```

The script reads service `ai-bridge`, account `<name>` from the login Keychain, runs `bw unlock --raw` once, creates a Bitwarden login item with the same name and the key as its password, reads it back by its returned item UUID, and compares it before deleting the Keychain item. It never overwrites an existing name and never prints or logs the key or session token. Only the official `bw`, the running Bitwarden desktop app configured for Touch ID, and the existing `security` and `python3` tools are required; no wrapper is needed.

For a private HTTPS server, set `NODE_EXTRA_CA_CERTS` to a PEM CA certificate, or install it at `~/.config/Bitwarden/certificate.crt`. `AI_BRIDGE_BW_CA_CERT` is a script-only override and is not inherited by ai-bridge; if you use it, also export `NODE_EXTRA_CA_CERTS` with the actual file path before launching ai-bridge. If no file is configured and `bw status` reports a TLS verification failure, the script uses `openssl` to fetch and inspect the server-sent chain, and verifies it through macOS using the login and System Keychains. Only when macOS already trusts that server does it look for issuer certificates in those keychains. It tests each public certificate individually with official `bw status`, selecting only one that makes the probe exit cleanly with no stderr, then atomically installs just that public certificate (never a private key or the whole keychain bundle) at `~/.config/Bitwarden/certificate.crt`. It checks `bw status` again before reading the API key; if that check fails, it removes the newly installed file from the default path. If the CA still cannot be established, migration stops at the `certificate` stage with the Keychain untouched. After the automatic export, export `NODE_EXTRA_CA_CERTS="$HOME/.config/Bitwarden/certificate.crt"` in the shell that launches ai-bridge so the child `bw get` process inherits the same trust.

On failure the Keychain item is retained after keychain reading; on failure before that, it is untouched. The log in `tmp/keychain-to-bw.log` (override with `KEYCHAIN_TO_BW_LOG`) records the stage, exit code, and whether each side still holds a copy, including the Bitwarden item UUID on success. After a successful move, update the corresponding profile to use `bw get password` with that UUID as shown above.

Either recipe is just an external program: ai-bridge does not know which provider produced stdout and keeps only the resolved key in process memory.

Configuration decisions and their rationale are recorded in [`docs/adr/`](docs/adr/).

## Endpoints

| Route | Local entry style |
| --- | --- |
| `POST /v1/messages` | Anthropic Messages |
| `POST /v1/chat/completions` | OpenAI Chat Completions |
| `POST /v1/responses` | OpenAI Responses |
| `GET /v1/models` | Model metadata (not an entry: no upstream call) |

The three POST entries each accept the corresponding SDK/CLI request shape (streaming supported), and return the same shape you would have gotten from the upstream — errors included.

`GET /v1/models` is the one route that is answered locally. It always lists exactly the profile's model — the client's `model` is not echoed — and adds `max_input_tokens` when the profile declares `context_window`. That field name is Anthropic's; OpenAI's own list has no context field. An undeclared window is omitted, never guessed, and release metadata the proxy does not know (`created`, `created_at`, `display_name`) is not fabricated. When `auth_key` is set, the route requires the same inbound token as the POST entries.

```bash
curl -s http://127.0.0.1:18650/v1/models
# {"object":"list","data":[{"id":"deepseek-v4-flash","object":"model","type":"model",
#   "owned_by":"ai-bridge","max_input_tokens":262144}]}
```

### Example

```bash
# The Authorization header is only needed when auth_key is set in the profile.
curl -X POST http://127.0.0.1:18650/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer local-token" \
  -d '{"model": "anything", "messages": [{"role": "user", "content": "Hello"}]}'
```

Which entry converts to which upstream — and which combinations are pass-through — is laid out in [`docs/architecture.md`](docs/architecture.md) § 3.

### OpenCode Go

[OpenCode Go](https://opencode.ai/docs/console/go/) serves a curated coding-model list through the Console gateway. Go traffic lives under `https://opencode.ai/inference/go` (pay-as-you-go is the same host without `/go`), and every text model works through every API path — Console translates when the model's native API differs. Pick the path that matches the `upstream_type` you want and let ai-bridge do the conversion:

| API path | `upstream_type` |
| --- | --- |
| `/anthropic/v1/messages` | `anthropic-messages` |
| `/openai/v1/chat/completions` | `oai-chat` |
| `/openai/v1/responses` | `oai-responses` |

Go **requires** a stable per-conversation id in `x-opencode-session`: a request without it is rejected with `400 MissingSessionID` before the key is even checked. Declare `session_header` once in the profile — ai-bridge forwards a client-supplied id when there is one and otherwise derives a stable one from the conversation's opening, so later turns reuse it. Both `x-api-key` and `Authorization: Bearer` are accepted on the Anthropic-shaped path, so the default auth header works as-is.

Model ids and each native model's API are listed in the [Go endpoint table](https://opencode.ai/docs/console/go/#endpoints); ai-bridge keeps no model list, so copy the id and the matching path into the profile. `url` and `upstream_type` must agree — a mismatched pair is not detected at startup, only by the upstream.

```toml
# Go — Anthropic Messages native path
upstream_type = "anthropic-messages"
url     = "https://opencode.ai/inference/go/anthropic/v1/messages"
api_key = "oc_sk_..."
model   = "<model id from the Go endpoint table>"
session_header = "x-opencode-session"
```

```toml
# Go — OpenAI Chat Completions native path
upstream_type = "oai-chat"
url     = "https://opencode.ai/inference/go/openai/v1/chat/completions"
api_key = "oc_sk_..."
model   = "<model id from the Go endpoint table>"
session_header = "x-opencode-session"
```

```toml
# Go — OpenAI Responses native path
upstream_type = "oai-responses"
url     = "https://opencode.ai/inference/go/openai/v1/responses"
api_key = "oc_sk_..."
model   = "<model id from the Go endpoint table>"
session_header = "x-opencode-session"
```

All three local entries still work against whichever path a profile selects (§ 3): a Claude Code request to `/v1/messages` against the Chat path is converted by ai-bridge, not by Console.

## Request logging

Each request/response pair is printed to stdout as single-line records, independent of `RUST_LOG`:

```text
[REQ SYSTEM]: You are a helpful assistant...          # printed once per distinct system prompt
[REQ #0001]: claude-sonnet-5 Hello, please do something ...
[RESP #0001]: Sure! Here is the response text, streamed live onto one line...
```

- Streaming text appends onto the same open `[RESP #id]: ` line, terminated on completion.
- Tool calls and their results are part of the same lines, verbatim and untruncated:
  - `[tool_use: {name}] {arguments}` — the model's call, written while it streams: the head as soon as the block is named, each argument delta as it arrives, so a long call shows which tool is in flight instead of an empty line. Only one call writes at a time: a call that opens while another is still streaming is written whole when its block closes, so parallel calls never have their arguments spliced together. An upstream that streams no arguments leaves the bare `[tool_use: {name}]`.
  - `[tool_result: {id}] {content}` — the tool's output, on the `[REQ]` line: from the `tool_result` blocks of the Anthropic user message, the trailing `role: "tool"` messages of a Chat request, or the trailing `function_call_output` items of a Responses request.
  - Both markers appear whether or not the model wrote text first.
  - A tool payload is written as it came, line breaks included, so one record can span several lines; ordinary prose stays folded onto the single line. An unnamed call renders `[tool_use: ?]`.
- Errors break to a tagged `[ERR-REQ #id]` / `[ERR-RESP #id]` line, also preceded by two blank lines like the `[REQ]`/`[RESP]` markers:

  ```text
  [ERR-REQ #0001]: upstream status 503: Service Unavailable
  ```

  `[ERR-REQ #id]` lines report the upstream HTTP status (`429`, `503`, ...) plus a human-readable reason extracted from the upstream body (JSON `error.message` or raw text), and the same real status is relayed to the client — no blanket 502.
- Each pair is preceded by two blank lines for readability.
- Today the log goes to stdout only — redirect it if you want it on disk (`./run.sh` does exactly that, teeing the whole process into a dated file). A built-in `--log` option is a pending change; the target contract for the log's content and destinations is [ADR-0012](docs/adr/0012-request-log-records-content-verbatim.md).

## Media & vision

By default (with `vision_supplement` absent or `false`) images are passed through to the upstream untouched, so the upstream's own vision handles them. When `vision_supplement = true` and the upstream model is confirmed text-only, image blocks are preprocessed before forwarding:

- If a vision model is configured (the `[vision]` table with `url` + (`api_key` or `api_key_command`) + `model`), all images in the request are described in a single non-streaming vision call and the image blocks are replaced with the resulting text. Descriptions come from a built-in prompt template selected by `prompt_mode` (`auto` self-routes UI screenshots to a UI-reconstruction structure and other images to a general structure), or from a custom `prompt`; `max_tokens` caps the description length. Each image is labeled by its document position (`[Image N]`), which stays correct when only a subset of images is uncached. Results are cached in-process keyed by image fingerprint with a TTL; a vision failure degrades to `[Unsupported Image]` and never blocks the request.
- Otherwise images are stripped and replaced with an `[Unsupported Image]` placeholder.

The request log notes handled images, e.g. `[media: 2 image(s) → [Unsupported Image]]`.

Why this is opt-in rather than automatic: the "upstream is text-only" check is a model-name heuristic, so a newly released vision-capable model the list has not caught up with would have its images silently swapped for descriptions. See [ADR-0004](docs/adr/0004-media-description-via-vision-model.md).

## Development

Build and test commands, the testing conventions, and where each kind of change should be documented all live in [`AGENTS.md`](AGENTS.md). In short:

```bash
cargo test                            # all unit tests
cargo run                             # serve the recorded profile
cargo run -- --list                   # list available profiles
```

The scripts in [`manual-test/`](manual-test/) drive the three entries end-to-end against a running instance.

## Docs

| Document | Contents |
| --- | --- |
| [`docs/requirements.md`](docs/requirements.md) | What the proxy must do — functional requirements with how each is verified. |
| [`docs/architecture.md`](docs/architecture.md) | Module boundaries, the entry × upstream matrix, dependency direction. |
| [`docs/implementation.md`](docs/implementation.md) | How each mechanism works, the invariants to preserve, and the known deviations. |
| [`CONTEXT.md`](CONTEXT.md) | Glossary of this project's terms. |
| [`AGENTS.md`](AGENTS.md) | Map for AI agents working in the repo: commands and conventions. |
| [`docs/adr/`](docs/adr/) | Architectural decision records, numbered from 0001. |

## Acknowledgments

`ai-bridge` builds on ideas from three neighboring projects in this workspace, and we're grateful to all three communities:

- **[CLI Proxy API] <https://github.com/router-for-me/CLIProxyAPI>** — a proxy server that exposes OpenAI/Gemini/Claude/Codex/Grok-compatible API endpoints for CLIs, letting any OpenAI- or Claude-compatible client reach multiple providers and accounts. Its approach of surfacing multiple upstream providers behind a single compatible local surface was a key inspiration for `ai-bridge`'s "many local entries, one upstream" design.

- **[CC Switch] <https://github.com/farion1231/cc-switch>** — the all-in-one manager for Claude Code, Claude Desktop, Codex, Gemini CLI, and other agentic tools, including a built-in local proxy. `ai-bridge`'s `[headers]` table overrides mirror cc-switch's `apply_local_proxy_header_overrides` implementation: invalid entries are skipped with a WARN instead of failing startup, and later entries win over earlier ones.

- **[Plugin-Deepseek-Vision] <https://github.com/Zesuy/Plugin-Deepseek-Vision>** — a CLIProxyAPI v7 plugin (Go, MIT) that gives DeepSeek's text-only models the ability to understand images: it intercepts incoming requests after routing, has the host's vision models analyze the images (grouping multiple images per prompt into one joint VLM call), and rewrites the image blocks into a joint text analysis before DeepSeek ever sees the prompt. That is the same "describe images with a vision model when the target model is text-only" strategy behind `ai-bridge`'s vision preprocessing (ADR-0004), and its fail-closed philosophy — on any vision failure the plugin refuses to forward raw images rather than silently degrade — mirrored `ai-bridge`'s decision to drop to `[Unsupported Image]` and never let a vision failure block a request.

Thank you to the maintainers and contributors of all three projects for their work and for making the source available.
