"""Connector tools that run inside Jarvis: plain HTTPS calls to public APIs.

A source with a public web API needs no separate MCP server. Calling it here
replaces a third-party package that was downloaded and run on every matching
question (the eCFR connector used ``npx -y ...@latest``, which ran whatever
version npm served that day, with the user's full environment). The request
goes through httpx as in the HTTP transport (TLS verified, redirects not
followed), and each tool returns an MCP ``tools/call`` result, so the
connector's outbound PII guard, sanitizing, error handling and passage
extraction apply unchanged.
"""

from __future__ import annotations

import html
import json
import re
from typing import Any, Callable, Optional
from urllib.parse import urlsplit

from jarvisrag.mcp.transport import _read_bounded

ECFR_API = "https://www.ecfr.gov/api"
# One page of search hits, collapsed to distinct sections. eCFR answers one hit
# per version of a section, so a section can appear several times.
_ECFR_HITS_READ = 100
_ECFR_SECTIONS = 20
# A heading or excerpt is a few hundred characters; a longer one is cut so a
# faulty or hostile reply cannot crowd out other evidence. (Reply size is
# bounded by the shared reader.)
_MAX_FIELD_CHARS = 600
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _plain(text: Any) -> str:
    """eCFR headings and excerpts carry HTML highlighting; keep the words, on one
    line and within a length bound."""
    words = " ".join(html.unescape(re.sub(r"<[^>]+>", "", str(text or "")[: _MAX_FIELD_CHARS * 4])).split())
    return words[:_MAX_FIELD_CHARS]


def _get_json(client: Any, url: str, params: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """GET a JSON object, refusing anything other than a bounded, uncompressed
    200 JSON reply (redirects are not followed; they fail here instead)."""
    with client.stream("GET", url, params=params, headers={"Accept-Encoding": "identity"}) as reply:
        if reply.status_code != 200:
            raise RuntimeError(f"eCFR answered HTTP {reply.status_code}")
        if "json" not in reply.headers.get("content-type", ""):
            raise RuntimeError("eCFR answered with something other than JSON")
        body = _read_bounded(reply)
    data = json.loads(body)
    if not isinstance(data, dict):
        raise RuntimeError("eCFR reply has an unexpected shape")
    return data


def _https_base(base_url: str) -> str:
    base = (base_url or ECFR_API).rstrip("/")
    parts = urlsplit(base)
    if parts.scheme != "https" or not parts.hostname:
        raise ValueError("a built-in connector only calls https:// addresses")
    return base


def _ecfr_current_date(client: Any, base_url: str, title: int) -> str:
    """The date eCFR has a title up to; searching "now" must name it, or the
    results mix superseded versions with current text."""
    titles = _get_json(client, f"{base_url}/versioner/v1/titles.json").get("titles")
    for entry in titles if isinstance(titles, list) else []:
        if isinstance(entry, dict) and entry.get("number") == title:
            date = str(entry.get("up_to_date_as_of") or "")
            if _DATE_RE.fullmatch(date):
                return date
    raise RuntimeError(f"eCFR lists no current date for title {title}")


def _ecfr_hit(hit: dict[str, Any]) -> Optional[dict[str, str]]:
    def level(value: Any) -> dict[str, Any]:
        return value if isinstance(value, dict) else {}

    where, labels, names = level(hit.get("hierarchy")), level(hit.get("hierarchy_headings")), level(hit.get("headings"))
    title, part = _plain(where.get("title")), _plain(where.get("part"))
    section, appendix = _plain(where.get("section")), _plain(where.get("appendix"))
    if not title or not part or hit.get("removed"):
        return None
    if section:
        cite = f"{title} CFR {section}"
    elif appendix:
        cite = f"{title} CFR {part}, {appendix}"
    else:
        cite = f"{title} CFR {part}"
    heading = next(
        (_plain(names.get(k)) for k in ("section", "appendix", "part") if _plain(names.get(k))),
        _plain(labels.get("section") or labels.get("part")) or "(untitled)",
    )
    path = [f"Title {title}"] + [_plain(labels.get(k)) for k in ("chapter", "subchapter") if _plain(labels.get(k))]
    part_label, part_name = _plain(labels.get("part")), _plain(names.get("part"))
    if part_label:
        path.append(f"{part_label} — {part_name}" if part_name else part_label)
    if section:
        path.append(f"§ {section}")
    elif appendix:
        path.append(appendix)
    return {"cite": cite, "heading": heading, "path": " › ".join(path), "excerpt": _plain(hit.get("full_text_excerpt"))}


def ecfr_search(arguments: dict[str, Any], timeout: float, base_url: str = "", client: Any = None) -> dict[str, Any]:
    """Full-text search of one title of the current eCFR, one entry per section
    in relevance order: citation, heading, where it sits, matched excerpt."""
    query = " ".join(str(arguments.get("query") or "").split())
    title = int(arguments.get("title") or 0)
    if not query or title <= 0:
        raise ValueError("ecfr_search needs a query and a CFR title number")
    base_url = _https_base(base_url)
    owned = client is None
    if owned:
        import httpx  # lazy: only needed when the connector fires

        client = httpx.Client(timeout=timeout, verify=True, follow_redirects=False)
    try:
        date = _ecfr_current_date(client, base_url, title)
        found = _get_json(
            client,
            f"{base_url}/search/v1/results",
            {"query": query, "per_page": _ECFR_HITS_READ, "page": 1, "date": date, "hierarchy[title]": title},
        )
    finally:
        if owned:
            client.close()
    hits = found.get("results")
    sections: dict[str, dict[str, str]] = {}
    for hit in hits if isinstance(hits, list) else []:
        entry = _ecfr_hit(hit) if isinstance(hit, dict) else None
        if entry is not None:
            sections.setdefault(entry["cite"], entry)
    lines = [f"**CFR full-text search** (ecfr.gov, Title {title}, in effect {date})", ""]
    # Every line opens with text of our own ("**", "_", "> "), so nothing the
    # server sends can start a line and pose as another evidence tag.
    for entry in list(sections.values())[:_ECFR_SECTIONS]:
        lines += [f"**{entry['cite']} — {entry['heading']}**", f"_{entry['path']}_", f"> {entry['excerpt']}", ""]
    return {"content": [{"type": "text", "text": "\n".join(lines).strip()}]}


# Tool name in registry.json -> implementation(arguments, timeout, base_url).
BUILTIN_TOOLS: dict[str, Callable[..., dict[str, Any]]] = {
    "ecfr_search": ecfr_search,
}
