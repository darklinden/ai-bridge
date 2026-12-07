# Model metadata is served over HTTP, not read from the config directory

ADR-0016 put the context window in the profile and let local launchers read the
profile file. That works only while the launcher knows this proxy's private
layout: the config directory, `.settings.toml`, which profile is current, and
how a TOML top-level key is spelled. It also makes ai-bridge look permanent. It
is not: ai-bridge is one gateway in front of whichever upstream is configured
today, and a launcher that reads its files breaks when the gateway changes even
though the endpoint URL it was already given still works.

**The client asks the endpoint it already talks to.** `GET /v1/models` is served
locally, with no upstream request, and always lists exactly one model — the
profile's `model` (ADR-0013), never a request-supplied value. When the profile
declares `context_window`, the entry carries `max_input_tokens`. That spelling
is Anthropic's: Anthropic's Models API documents the context window as
`max_input_tokens`, while OpenAI's `GET /v1/models` has no context field at all
(`id`, `object`, `created`, `owned_by`). A JSON consumer can therefore read the
window from either shape without a vendor branch, and OpenAI-shaped clients
that do not know the field ignore it. This is not a promise that a vendor SDK's
model type deserializes: `created`/`created_at` are absent (see below), so a
strict `models.list()` may reject the object even though the field it needs is
there. The route uses the same inbound auth as the POST entries; its errors use
the OpenAI envelope because `/v1/models` is that protocol's path.

**Do not invent metadata.** The proxy knows the model id and, optionally, the
window. It does not know a release date or a human display name, so `created`,
`created_at` and `display_name` are omitted rather than filled with a constant
that looks authoritative and is not. This is a discovery document for local
clients, not a replacement for a vendor's model catalog: no pagination, no
per-id lookup, no cost or capability tables. Those can be added when a client
actually needs them; inventing them now would be the same mistake as guessing
the window.

**Undeclared means absent.** A profile without `context_window` produces an
entry without `max_input_tokens` — not `null`, not `0`. The client then falls
back to its own value (dsh-agent: `DDD_CONTEXT_WINDOW`, then pi-ai's 262144).
This keeps one truth: the profile either declares the upstream's window or says
nothing, and a client never receives a fabricated number.

Alternatives rejected: reading `~/.ai-bridge` from every client (the coupling
this ADR removes); a non-standard `/v1/model-info` route (no client understands
it, and the standard path costs nothing); proxying the upstream's `/v1/models`
(when it exists) instead of answering locally (makes startup and discovery
depend on the upstream, and the profile has already fixed the model — a
catalog would only invite clients to address models the proxy would override);
and emitting a full Anthropic-shaped model object with invented dates (see
above).
