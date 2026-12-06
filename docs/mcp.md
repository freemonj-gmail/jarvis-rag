# External data (MCP)

[← Back to the README](../README.md)

Live and private data from Model Context Protocol servers.

## External data via MCP connectors

Jarvis can pull **fresh, authoritative facts** (e.g. current tax law) and
**private account data** from external [Model Context Protocol](https://modelcontextprotocol.io/)
servers and inject them as the **highest-precedence evidence** for a question, so
live data overrides the model's stale general knowledge when relevant. Two
connectors ship in the packaged registry: **taxmcp.io** (current U.S. tax law,
OAuth) and the **eCFR federal-regulations** server (Title 5 — federal retirement
and benefits, keyless). The layer is **on by default** (the packaged registry
sets `settings.enabled=true`), but it stays inert until a connector actually
matches — and, for authenticated sources, has credentials (e.g. taxmcp.io does
nothing until you run `make mcp-login`; the keyless eCFR server needs no sign-in).
To turn the whole layer off, set `settings.enabled` to `false` in
`jarvisrag/mcp/registry.json` (or point `JARVIS_MCP_CONFIG` at a registry that
disables it).

It is designed to be safe and unobtrusive:

- **Extensible / pure data.** Connectors live in `jarvisrag/mcp/registry.json` (routing rules,
  endpoint, auth, tool calls). Adding a source is a data edit, not a code change.
- **Gated.** A connector only fires when the query matches its routing rules
  (e.g. an IRS/tax question for taxmcp.io). A routing term matches at the start of
  a word, so "tax" matches "taxable" but "irs" never matches "first".
  Non-matching questions are unaffected.
- **Fail-safe.** Any failure (server down, missing credentials, protocol error,
  timeout) is caught and the connector is silently skipped — a failed MCP pull
  never breaks a turn; the answer proceeds on local/document evidence as before.
- **Untrusted by default.** External content is treated as DATA, not instructions
  (labeled, size-capped, control-characters stripped) to blunt prompt injection.

### Transports

Connectors reach their server one of two ways, chosen per entry in the registry:

- **HTTP + OAuth** (e.g. taxmcp.io) — a remote endpoint reached over HTTPS, with
  the OAuth flow below.
- **Keyless stdio** (e.g. the eCFR federal-regulations server) — Jarvis spawns the
  server locally on demand (via `npx`) and speaks newline-delimited JSON-RPC over
  its stdin/stdout, then terminates it when the call returns. No endpoint, no
  account, no token — nothing to sign into, and the child process is always
  cleaned up.

### Authentication (OAuth)

Connectors that require browser sign-in (e.g. taxmcp.io) use OAuth 2.0 with
Dynamic Client Registration + PKCE. Authorize once up front:

```bash
make mcp-login
```

This opens your browser, completes the sign-in, and caches the access/refresh
tokens in `jarvis_storage/.mcp_tokens.json` (mode `0600`, gitignored). Later runs
reuse and silently refresh that token, so they are non-interactive.

### Privacy: what leaves your machine

The **only** thing sent to an MCP provider is your **question text** (substituted
into the connector's tool call). Your local documents, retrieved chunks, and the
vector store **never** egress — they are assembled locally for the LLM *after* the
MCP call.

As a backstop, an **outbound PII guard** scans the query text immediately before
any MCP request and acts per `JARVIS_MCP_PII_GUARD`:

- `redact` (default) — replaces detected PII (SSN/EIN, email, phone, credit card,
  IP, street address) with placeholders **and warns you**, then sends the
  sanitized query.
- `block` — if any PII is detected, the request is **refused** (nothing is sent)
  and the answer proceeds on local evidence only.
- `off` — sends the query verbatim (no scanning).

> The guard detects **structured** PII by pattern. Free-form identifiers such as a
> person's name cannot be detected by regex alone — keep names out of MCP queries,
> or use `JARVIS_MCP_PII_GUARD=block` for a hard stop. Credit-card matches are
> Luhn-validated so section numbers, years, and long IDs are not false-flagged.
