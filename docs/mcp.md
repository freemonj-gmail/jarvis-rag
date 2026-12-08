# External data (MCP)

[← Back to the README](../README.md)

Live and private data from Model Context Protocol servers.

## External data via MCP connectors

Jarvis can pull **fresh, authoritative facts** (e.g. current tax law) and
**private account data** from external [Model Context Protocol](https://modelcontextprotocol.io/)
servers and inject them as the **highest-precedence evidence** for a question, so
live data overrides the model's stale general knowledge when relevant. Two
connectors ship in the packaged registry: **taxmcp.io** (current U.S. tax law,
OAuth) and **eCFR** (the Code of Federal Regulations, Title 5 — federal retirement
and benefits, keyless; Jarvis searches ecfr.gov's public API itself). The layer is **on by default** (the packaged registry
sets `settings.enabled=true`), but it stays inert until a connector actually
matches — and, for authenticated sources, has credentials (e.g. taxmcp.io does
nothing until you run `make mcp-login`; eCFR needs no sign-in).
To turn the whole layer off, set `settings.enabled` to `false` in
`jarvisrag/mcp/registry.json` (or point `JARVIS_MCP_CONFIG` at a registry that
disables it).

It is designed to be safe and unobtrusive:

- **Extensible / pure data.** Connectors live in `jarvisrag/mcp/registry.json` (a plain-language
  `covers` description, fallback routing terms, endpoint, auth, tool calls). Adding a source is a
  data edit, not a code change.
- **Chosen by meaning.** For each question the model reads every enabled connector's `covers`
  description (what kind of facts the source holds) and picks the sources whose facts the
  answer needs, or none. Paraphrases reach the right source ("Can I deduct my home office?"
  goes to taxmcp.io with no tax keyword in it), and look-alikes do not ("Translate taxi into
  French" stays local). The decision takes about 0.1 s. Measured on 78 labelled questions:
  75 routed exactly right, against 46 with keyword lists (27 missed and 7 needless routes
  became 2 and 1). Non-matching questions are unaffected.
- **Keyword fallback.** If the model is unavailable or replies off-format, or a connector has
  no `covers`, the `match_any` routing terms decide instead. A routing term matches at the
  start of a word, so "tax" matches "taxable" but "irs" never matches "first".
- **Relevant passages only.** A source can return far more text than fits in the
  evidence (taxmcp.io returns about 35,000 characters of statute per question), and the
  passage that answers the question can sit anywhere in it. The model reads the whole
  reply and copies the passages that answer the question; a passage is kept only if it
  appears word for word in the reply, so nothing the model writes itself can pass as
  source evidence. This adds about 3 s per source call; if the model fails or finds
  nothing verifiable, the front of the reply is kept as before.
- **Fail-safe.** Any failure (server down, missing credentials, protocol error,
  timeout, or a reply the server flags as a tool error, such as a used-up daily search
  quota) is caught and the connector is skipped — a failed MCP pull never breaks a
  turn; the answer proceeds on local/document evidence as before. taxmcp.io's free
  plan allows 20 searches a day (resets at midnight UTC).
- **Untrusted by default.** External content is treated as DATA, not instructions
  (labeled, size-capped, control-characters stripped) to blunt prompt injection.
  Every line a source sends after its first is opened with "> ", so its text can
  never start a line of the evidence and pose as a source tag or another marker.
  Replies are read uncompressed and refused past 2 MB, TLS certificates are
  verified, and redirects are never followed (also during sign-in), so a reply
  cannot send a request, or a token, somewhere else.

### Transports

Connectors reach their source one of three ways, chosen per entry in the registry:

- **HTTP + OAuth** (e.g. taxmcp.io) — a remote endpoint reached over HTTPS, with
  the OAuth flow below.
- **Built-in** (e.g. eCFR) — for a source with a public web API, the tool is part of
  Jarvis's own code (`jarvisrag/mcp/builtin.py`) and calls the API directly over
  HTTPS. No server process, no third-party package, no account or token. eCFR
  searches the regulations in effect today and lists each matching section once,
  with its citation, heading and the matched text.
- **Keyless stdio** — Jarvis spawns a local MCP server on demand and speaks
  newline-delimited JSON-RPC over its stdin/stdout, then terminates it when the
  call returns. The child receives only a minimal environment (`PATH`, `HOME`,
  `TMPDIR`, locale) plus the connector's own `env`, never Jarvis's tokens or other
  secrets. Run only servers you have installed at a fixed version: a command that
  downloads the latest release on every call (such as `npx -y package@latest`)
  runs whatever that package publishes next, as you. No packaged connector uses
  stdio.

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
MCP call. Choosing the connectors by meaning happens on your machine, with the local
model; it sends questions out only when a source's description fits, so tax questions
phrased without tax words now reach taxmcp.io, while questions that merely contain a
word such as "credit card" or "taxi" no longer do.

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
