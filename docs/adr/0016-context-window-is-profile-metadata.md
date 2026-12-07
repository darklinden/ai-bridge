# The profile declares the model's context window

**Status:** accepted (2026-12-06); the delivery mechanism is amended by
[ADR-0017](0017-model-metadata-over-http.md) (2026-12-07). The value still lives
in the profile; clients now read it over HTTP instead of reading the file.

`context_window` is an optional top-level key in the profile: the selected
model's context window, in tokens. The proxy never reads it for forwarding and
never sends it upstream — it is client-facing metadata, and the value is
deliberately inert inside the proxy.

It belongs in the profile because the profile is the only place a model enters
the system (ADR-0013): clients cannot address a model the profile did not
configure, and a client that keeps its own copy of the model-to-window mapping
will drift from the upstream the profile selects. The proxy serves the value on
`GET /v1/models` (ADR-0017), so a local launcher sizes its context to the
upstream the profile currently serves without knowing where the profile lives;
switching profiles switches the window with no second configuration surface.

Rationale:

- **One switch, one truth** — changing the upstream, the model and the window
  is a single profile edit; there is no second table to keep in sync.
- **No silent over-reporting** — a client that guesses 1M for a 256k upstream
  fails mid-conversation; a declared window is read from the same file that
  selects the upstream.
- **Inert by construction** — no request path reads the field, so it cannot
  change a request body, a conversion, or a response.
- **Strictness preserved** — the key is validated like every other one:
  `deny_unknown_fields` still rejects typos, and `0` fails startup because it
  is not a usable window. Absent means "not declared", which lets clients fall
  back to their own default.

The alternative — keeping the window in each client — was rejected: the same
upstream is consumed by several clients, and every one of them would need the
mapping duplicated. Exposing the value over HTTP was originally rejected
because a client that can read a local TOML file already had the value; that
assumption made the client depend on this proxy's private config layout, so
ADR-0017 supersedes it.
