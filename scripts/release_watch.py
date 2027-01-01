"""Monthly release watch: what Jarvis runs, the newest release of each part, and where to read
what changed. It reports; it never upgrades anything.

The inventory is derived, not hand-listed:
- Python packages: the project environment, via ``uv pip list --outdated`` (direct
  dependencies from pyproject.toml first);
- native tools: every ``brew install <name>`` in docs/installation.md (Homebrew's installed
  and stable versions, and whether the formula is pinned);
- runtimes: Python (.python-version), uv, Ollama, and Milvus (the image tag in a Docker
  compose file given with ``--milvus-compose`` or JARVIS_MILVUS_COMPOSE);
- models: Hugging Face model ids and Ollama model tags named in the code, compared with the
  copies in the local caches;
- open Dependabot security alerts, when the GitHub CLI is signed in.

Usage:
  uv run python scripts/release_watch.py [--since YYYY-MM-DD] [--milvus-compose FILE] [--output FILE]

``--since`` is the date of the previous review; releases published after it are marked NEW.
Network lookups that fail are reported as unknown rather than stopping the report.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TIMEOUT = 20


def _run(*cmd: str) -> str:
    if not shutil.which(cmd[0]):
        return ""
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=120, cwd=ROOT).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def _fetch(url: str, raw: bool = False, headers: dict | None = None):
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "jarvis-release-watch", **(headers or {})})
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
            body = response.read()
        return body if raw else json.loads(body)
    except Exception:  # noqa: BLE001 - an unreachable source is reported as unknown
        return None


def _version(text: str) -> str:
    match = re.search(r"\d+(?:\.\d+)+", text or "")
    return match.group(0) if match else "unknown"


def _is_new(date: str, since: dt.date | None) -> str:
    try:
        return " **NEW**" if since and dt.date.fromisoformat(date[:10]) > since else ""
    except ValueError:
        return ""


def _github_latest(repo: str) -> tuple[str, str, str]:
    """(tag, published date, release page) of a repository's latest release."""
    data = _fetch(f"https://api.github.com/repos/{repo}/releases/latest")
    if not data:
        return "unknown", "", f"https://github.com/{repo}/releases"
    return str(data.get("tag_name", "unknown")), str(data.get("published_at", ""))[:10], str(data.get("html_url", ""))


def python_packages(since: dt.date | None) -> list[str]:
    direct = set()
    with open(ROOT / "pyproject.toml", "rb") as handle:
        for spec in tomllib.load(handle).get("project", {}).get("dependencies", []):
            direct.add(re.split(r"[<>=!~ ;\[]", spec, maxsplit=1)[0].lower().replace("_", "-"))
    try:
        outdated = json.loads(_run("uv", "pip", "list", "--outdated", "--format", "json") or "[]")
    except json.JSONDecodeError:
        outdated = []

    def detail(entry: dict) -> str:
        name = entry["name"]
        info = _fetch(f"https://pypi.org/pypi/{name}/json") or {}
        latest = entry.get("latest_version", "")
        files = (info.get("releases") or {}).get(latest) or []
        date = min((f.get("upload_time", "") for f in files), default="")[:10]
        urls = (info.get("info") or {}).get("project_urls") or {}
        notes = next((u for k, u in urls.items() if re.search(r"change|release|history|news", k, re.I)),
                     f"https://pypi.org/project/{name}/#history")
        return f"| {name} | {entry['version']} | {latest} | {date}{_is_new(date, since)} | {notes} |"

    ordered = sorted(outdated, key=lambda e: (e["name"].lower() not in direct, e["name"].lower()))
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        rows = list(pool.map(detail, ordered))
    n_direct = sum(1 for e in outdated if e["name"].lower() in direct)
    return [f"## Python packages: {len(outdated)} behind ({n_direct} direct dependencies, listed first)", "",
            "| Package | Installed | Latest | Released | Release notes |", "|---|---|---|---|---|", *rows, ""]


def native_tools() -> list[str]:
    guide = (ROOT / "docs" / "installation.md").read_text(encoding="utf-8")
    names = list(dict.fromkeys(re.findall(r"brew install (?:--cask )?([\w@.+-]+)", guide)))
    info = {}
    try:
        data = json.loads(_run("brew", "info", "--json=v2", *names) or "{}")
        for item in data.get("formulae", []):
            info[item["name"]] = (
                ", ".join(i["version"] for i in item.get("installed", [])) or "not installed",
                item.get("versions", {}).get("stable", "unknown"), item.get("pinned", False), item.get("homepage", ""))
        for item in data.get("casks", []):
            info[item["token"]] = (item.get("installed") or "not installed", item.get("version", "unknown"), False,
                                   item.get("homepage", ""))
    except json.JSONDecodeError:
        pass
    rows = [f"| {name} | {installed} | {stable} | {'yes' if pinned else ''} | {home} |"
            for name, (installed, stable, pinned, home) in ((n, info.get(n, ("unknown", "unknown", False, ""))) for n in names)]
    return ["## Native tools (docs/installation.md, Homebrew)", "",
            "| Tool | Installed | Homebrew stable | Pinned | Home |", "|---|---|---|---|---|", *rows, ""]


def runtimes(since: dt.date | None, compose: str | None) -> list[str]:
    rows = []
    pinned = (ROOT / ".python-version").read_text().strip() if (ROOT / ".python-version").exists() else "unknown"
    cycle = ".".join(pinned.split(".")[:2])
    python = next((c for c in _fetch("https://endoflife.date/api/python.json") or [] if c.get("cycle") == cycle), {})
    rows.append(f"| Python {cycle} | {pinned} | {python.get('latest', 'unknown')} | {python.get('latestReleaseDate', '')}"
                f"{_is_new(python.get('latestReleaseDate', ''), since)} | https://www.python.org/downloads/ |")
    for name, repo, installed in (("uv", "astral-sh/uv", _version(_run("uv", "--version"))),
                                  ("Ollama", "ollama/ollama", _version(_run("ollama", "--version")))):
        tag, date, url = _github_latest(repo)
        rows.append(f"| {name} | {installed} | {tag} | {date}{_is_new(date, since)} | {url} |")
    images = re.findall(r"image:\s*(\S+)", Path(compose).read_text()) if compose and Path(compose).is_file() else []
    milvus = next((i.split(":", 1)[1] for i in images if i.startswith("milvusdb/milvus:")), "unknown (no compose file)")
    tag, date, url = _github_latest("milvus-io/milvus")
    rows.append(f"| Milvus | {milvus} | {tag} | {date}{_is_new(date, since)} | {url} |")
    rows += [f"| image {i} | (compose file) | - | - | - |" for i in images if not i.startswith("milvusdb/milvus:")]
    docker = _run("docker", "version", "--format", "{{.Server.Platform.Name}}").strip()
    rows.append(f"| Docker | {docker or 'unknown'} | - | - | https://docs.docker.com/desktop/release-notes/ |")
    return ["## Runtimes", "", "| Part | Running | Latest | Released | Release notes |", "|---|---|---|---|---|",
            *rows, ""]


def _code_text() -> str:
    parts = []
    for folder in ("jarvisrag", "scripts"):
        for path in (ROOT / folder).rglob("*.py"):
            parts.append(path.read_text(encoding="utf-8", errors="ignore"))
    return "\n".join(parts)


def models(since: dt.date | None) -> list[str]:
    code = _code_text()
    hf_ids = sorted(set(re.findall(r"['\"]([A-Za-z][\w-]*/[\w.-]+)['\"]", code)))
    cache_roots = [Path(os.environ.get("HF_HUB_CACHE") or Path.home() / ".cache" / "huggingface" / "hub")]
    try:
        from llama_index.core.utils import get_cache_dir

        cache_roots += [Path(get_cache_dir()), Path(get_cache_dir()) / "models"]
    except Exception:  # noqa: BLE001 - llama-index cache optional
        pass

    def hf_row(model_id: str) -> str | None:
        info = _fetch(f"https://huggingface.co/api/models/{model_id}")
        if not info or "sha" not in info:
            return None  # not a Hugging Face model id (a path or other string in the code)
        local = "not cached"
        for root in cache_roots:
            ref = root / f"models--{model_id.replace('/', '--')}" / "refs" / "main"
            if ref.is_file():
                local = ref.read_text().strip()[:10]
        upstream = info["sha"][:10]
        date = str(info.get("lastModified", ""))[:10]
        state = "same" if local == upstream else ("-" if local == "not cached" else "upstream changed")
        return f"| {model_id} | {local} | {upstream} | {date}{_is_new(date, since)} | {state} |"

    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        hf_rows = [r for r in pool.map(hf_row, hf_ids) if r]
    tags = sorted(set(re.findall(r"['\"]([a-z][\w.-]*:[\w.-]+)['\"]", code)) & set(
        line.split()[0] for line in _run("ollama", "list").splitlines()[1:] if line.split()))
    ollama_rows = []
    for tag in tags:
        name, version = tag.split(":", 1)
        local = next((line.split()[1] for line in _run("ollama", "list").splitlines() if line.startswith(tag + " ")), "?")
        manifest = _fetch(f"https://registry.ollama.ai/v2/library/{name}/manifests/{version}", raw=True,
                          headers={"Accept": "application/vnd.docker.distribution.manifest.v2+json"})
        upstream = hashlib.sha256(manifest).hexdigest()[:12] if manifest else "unknown"
        state = "same" if upstream == local else ("unknown" if upstream == "unknown" else "upstream changed")
        ollama_rows.append(f"| {tag} | {local} | {upstream} | {state} | https://ollama.com/library/{name} |")
    return ["## Models", "", "| Hugging Face model | Cached revision | Upstream revision | Updated | State |",
            "|---|---|---|---|---|", *hf_rows, "", "| Ollama model | Local id | Registry id | State | Page |",
            "|---|---|---|---|---|", *ollama_rows, ""]


def security_alerts() -> list[str]:
    repo = _run("gh", "repo", "view", "--json", "nameWithOwner", "--jq", ".nameWithOwner").strip()
    raw = _run("gh", "api", f"repos/{repo}/dependabot/alerts?state=open&per_page=100") if repo else ""
    try:
        alerts = json.loads(raw)
    except json.JSONDecodeError:
        return ["## Security alerts", "", "Unavailable (GitHub CLI not signed in or no access).", ""]
    order = {"low": 0, "medium": 1, "high": 2, "critical": 3}
    grouped: dict[str, list[dict]] = {}
    for alert in alerts:
        grouped.setdefault(alert["dependency"]["package"]["name"], []).append(alert)
    rows = []
    for package, items in sorted(grouped.items()):
        worst = max((a["security_advisory"]["severity"] for a in items), key=lambda s: order.get(s, -1))
        patched = [((a.get("security_vulnerability") or {}).get("first_patched_version") or {}).get("identifier")
                   for a in items]
        fix = max((p for p in patched if p), key=lambda v: [int(x) for x in re.findall(r"\d+", v)], default=None)
        unpatched = sum(1 for p in patched if not p)
        note = fix or "none yet"
        if fix and unpatched:
            note += f" ({unpatched} without a fix yet)"
        rows.append(f"| {package} | {len(items)} | {worst} | {note} | {items[0]['html_url'].rsplit('/', 1)[0]} |")
    return [f"## Security alerts: {len(alerts)} open (Dependabot)", "",
            "| Package | Alerts | Worst severity | Fixed in (all alerts) | Alerts |", "|---|---|---|---|---|",
            *rows, ""]


def main() -> int:
    parser = argparse.ArgumentParser(description="Monthly release watch report (reports only; upgrades nothing).")
    parser.add_argument("--since", help="date of the previous review (YYYY-MM-DD); later releases are marked NEW")
    parser.add_argument("--milvus-compose", default=os.environ.get("JARVIS_MILVUS_COMPOSE"),
                        help="Docker compose file that runs Milvus (or JARVIS_MILVUS_COMPOSE)")
    parser.add_argument("--output", help="write the report here instead of printing it")
    args = parser.parse_args()
    since = dt.date.fromisoformat(args.since) if args.since else None
    report = [f"# Jarvis release watch, {dt.date.today().isoformat()}",
              f"Previous review: {since.isoformat() if since else 'not given'}. Reports only; nothing was upgraded.", ""]
    for section in (lambda: runtimes(since, args.milvus_compose), native_tools, lambda: models(since),
                    lambda: python_packages(since), security_alerts):
        report += section()
    text = "\n".join(report)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
