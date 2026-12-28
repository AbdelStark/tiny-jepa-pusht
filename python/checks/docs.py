"""Check local references, replay the public example, and emit a portable source index."""

import re
import subprocess
import sys
import tomllib
from html import escape
from pathlib import Path
from urllib.parse import unquote, urlsplit

from yaml import safe_load

from jepa_pusht import __version__
from jepa_pusht.provenance import STAGES, resolve_output, resolve_root, write_bytes
from jepa_pusht.records import exact, require

REQUIRED = (
    "README.md",
    "SPEC.md",
    "CONTRIBUTING.md",
    "CODE_OF_CONDUCT.md",
    "SECURITY.md",
    "CHANGELOG.md",
    "python/README.md",
    "docs/ARCHITECTURE.md",
    "docs/FORMAT.md",
    "docs/REPRODUCE.md",
    "docs/roadmap/IMPLEMENTATION.md",
)
SECTIONS = [
    "Summary",
    "Motivation",
    "Goals",
    "Non-Goals",
    "Proposed Design",
    "Alternatives Considered",
    "Drawbacks",
    "Migration / Rollout",
    "Testing Strategy",
    "Open Questions",
    "References",
]
API = "docs/spec/02-public-api.md"
LINK = re.compile(r"\]\(([^)\s]+)\)")
HEAD = re.compile(r"^(#{1,6}) (.*)$", re.M)
PREFIX = (
    '<!doctype html><html lang="en"><meta charset="utf-8">'
    '<meta name="viewport" content="width=device-width,initial-scale=1">'
    "<style>body{max-width:76rem;margin:2rem auto;padding:0 1rem;font:1rem/1.6 system-ui}"
    "pre{white-space:pre-wrap;overflow-wrap:anywhere}a{color:#164d93}"
    ":target{background:#ffefb5}</style>"
)


def versions(root):
    py = tomllib.loads((root / "python/pyproject.toml").read_text())["project"]
    crate = tomllib.loads((root / "rust/Cargo.toml").read_text())["package"]
    cff = safe_load((root / "CITATION.cff").read_text())
    exact([py["version"], crate["version"], cff["version"]], [__version__] * 3, "version")
    exact([py["name"], crate["name"]], ["jepa-pusht", "jepa_pusht"], "project")
    exact(
        [cff["cff-version"], cff["title"], cff["repository-code"], cff["license"], cff["type"]],
        [
            "1.2.0",
            "Tiny JEPA for Push-T",
            "https://github.com/AbdelStark/tiny-jepa-pusht",
            "MIT",
            "software",
        ],
        "citation",
    )
    require(bool(cff["authors"]) and bool(cff["message"]), "citation")
    for path, name in (("python/uv.lock", py["name"]), ("rust/Cargo.lock", crate["name"])):
        packages = tomllib.loads((root / path).read_text())["package"]
        exact([p["version"] for p in packages if p["name"] == name], [__version__], "lock_version")
    return __version__


def slug(value):
    return re.sub(r"[^\w -]", "", value.lower()).replace(" ", "-")


def headings(text):
    prose = re.sub(r"^```.*?^```[ \t]*$", "", text, flags=re.M | re.S)
    values = HEAD.findall(prose)
    anchors = [slug(title) for _, title in values]
    require(
        bool(values)
        and values[0][0] == "#"
        and anchors.count("") == 0
        and len(set(anchors)) == len(values),
        "heading",
    )
    return values


def rfc(text, number):
    require(text.startswith(f"# RFC-{number:04d}: "), "rfc_number")
    exact([v for h, v in headings(text) if h == "##"], SECTIONS, "rfc_sections")
    for pattern in [
        r"Status: (Draft|Accepted|Superseded by RFC-[0-9]{4})",
        r"Authors: @\S+.*",
        r"Created: \d{4}-\d\d-\d\d",
        r"Target milestone: v\d+\.\d+",
    ]:
        require(len(re.findall("^- " + pattern + "$", text, re.M)) == 1, "rfc_metadata")


def links(root, source, text, anchors):
    for url in LINK.findall(text):
        parts = urlsplit(url)
        if parts.scheme in ("https", "http"):
            continue
        require(not parts.scheme and not parts.netloc and not parts.path.startswith("/"), "url")
        path = (source.parent / unquote(parts.path)).resolve() if parts.path else source
        if not path.is_relative_to(root) or not path.exists():
            raise ValueError(f"{source.name} links to missing or external path {url}")
        if parts.fragment and unquote(parts.fragment) not in anchors.get(path, set()):
            raise ValueError(f"{source.name} links to missing heading {url}")


def commands(text, targets):
    for line in re.findall(r"(?:^|`)make ([^`\n;&|]+)", text, re.M):
        for arg in line.split():
            if arg in ("#", "->") or "=" in arg or arg.startswith("-"):
                break
            if arg not in targets:
                raise ValueError(f"Unknown make target {arg}")
    for stage in re.findall(r"(?<![\w-])jepa-pusht (?:\[--work DIR\] )?([a-z][\w-]*)", text):
        if stage not in STAGES:
            raise ValueError(f"Unknown pipeline command {stage}")
    require(not re.search(r"\bpython(?:3)? (?:scripts|tools)/\w+\.py", text), "retired_command")


def replay(root, text):
    (sample,) = re.findall(
        r"^```python\n(.*?)^```", text.partition("## Minimal replay\n")[2], re.M | re.S
    )
    require((root / "fixtures/random.jepa").stat().st_size == 24248, "fixture_bytes")
    require(
        "6a266c3fa366316777b353c8d5dc45de2d500535c065c5f1aa72a6f2b093d717" in sample
        and "117440352" in sample,
        "smoke",
    )
    subprocess.run([sys.executable, "-c", sample], check=True, cwd=root / "python")


def help_targets(root):
    output = subprocess.check_output(["make", "--no-print-directory", "help"], text=True, cwd=root)
    help_text = subprocess.check_output(["jepa-pusht", "--help"], text=True, cwd=root)
    for name in STAGES:
        require(name in help_text, "command")
        subprocess.run(
            ["jepa-pusht", name, "--help"], check=True, cwd=root, stdout=subprocess.DEVNULL
        )
    subprocess.run(
        [root / "rust/target/release/jepa-plan", "--help"], check=True, stdout=subprocess.DEVNULL
    )
    return {row.split()[0] for row in output.splitlines() if row.strip()}


def documents(root):
    files = {resolve_output(root, p) for p in REQUIRED}
    files.update((root / "docs").rglob("*.md"))
    if (root / "models/z96_int8.md").exists():
        files.add(root / "models/z96_int8.md")
    values = {p: p.read_text(encoding="utf-8") for p in sorted(files)}
    anchors = {p: {slug(t) for _, t in headings(s)} for p, s in values.items()}
    for path, prefix, start in (("spec", "", 0), ("rfcs", "RFC-", 1)):
        paths = sorted((root / "docs" / path).glob("*.md"))
        require(len(paths) >= 12, path)
        for i, p in enumerate(paths, start):
            if prefix:
                require(p.name.startswith(f"RFC-{i:04d}-"), "rfc_file")
                rfc(values[p], i)
            else:
                require(p.name.startswith(f"{i:02d}-"), "chapter")
            require(p.relative_to(root).as_posix() in values[root / "SPEC.md"], "index")
    targets = help_targets(root)
    for p, s in values.items():
        links(root, p, s, anchors)
        if p.name not in ("11-baseline.md", "IMPLEMENTATION.md"):
            commands(s, targets)
    replay(root, values[root / API])
    versions(root)
    return values


def build(root):
    values = documents(root)
    dest = resolve_output(root, "build/docs")
    chunks = [PREFIX, "<title>Push-T source index</title><h1>Tiny JEPA for Push-T</h1>"]
    outputs = {}
    for path, text in values.items():
        name = path.relative_to(root).as_posix()
        outputs[name] = text.encode()
        label = escape(name)
        chunks.append(f'<h2><a href="{label}">{label}</a></h2><ul>')
        lines = [PREFIX, f"<title>{label}</title><pre>"]
        titles = {f"{h} {t}": slug(t) for h, t in headings(text)}
        for line in text.splitlines():
            if line in titles:
                key = escape(titles[line])
                chunks.append(
                    f'<li><a href="{label}.html#{key}">{escape(line.lstrip("# "))}</a></li>'
                )
                lines.append(f'<b id="{key}">{escape(line)}</b>')
            else:
                lines.append(escape(line))
        chunks.append("</ul>")
        outputs[name + ".html"] = ("\n".join([*lines, "</pre></html>"]) + "\n").encode()
    for name in ("NOTICE", "LICENSE", "CITATION.cff", "docs/distribution.json"):
        outputs[name] = resolve_output(root, name).read_bytes()
    outputs["index.html"] = ("\n".join([*chunks, "</html>"]) + "\n").encode()
    for name, raw in outputs.items():
        write_bytes(resolve_output(dest, name), raw)
    return outputs


if __name__ == "__main__":
    contents = build(resolve_root(Path.cwd()))
    print(
        f"Checked links, commands, citation and smoke replay. Indexed {len(contents)} files in build/docs."
    )
