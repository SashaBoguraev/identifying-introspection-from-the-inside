"""Build the write-up: site/article.md + site/figures/*.json -> site/build/index.html (one self-contained page).

    uv run python site/build.py            # build the page to publish
    uv run python site/build.py --watch    # live preview at http://127.0.0.1:8000, rebuilt and reloaded on save

Figures come from the notebooks via `iplots.save(fig, "<name>")`, citations from site/references.bib. See site/README.md
for the article syntax.
"""

import argparse
import base64
import datetime as dt
import functools
import html
import http.server
import json
import mimetypes
import re
import sys
import threading
import time
import traceback
from pathlib import Path

import yaml
from markdown_it import MarkdownIt

import bib

SITE = Path(__file__).resolve().parent
ARTICLE, TEMPLATE, FIGURES, OUT = SITE / "article.md", SITE / "template.html", SITE / "figures", SITE / "build" / "index.html"
PREVIEW = SITE / "build" / "preview"
IMAGES = SITE / "images"
IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp", ".avif"}
KEY = r"\w(?:[\w:.\-]*\w)?"  # a citation key; a trailing period is the sentence's, not the key's

MATHJAX = """<script>window.MathJax = { tex: { inlineMath: [["\\\\(", "\\\\)"]], displayMath: [["\\\\[", "\\\\]"]] }, svg: { fontCache: "global" } };</script>
<script src="https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-svg.js"></script>"""

# Preview only: reload when version.txt changes, and keep the scroll position across the reload.
LIVE_RELOAD = """<script>
(() => {
  const y = sessionStorage.getItem("preview-scroll");
  if (y !== null) { sessionStorage.removeItem("preview-scroll"); requestAnimationFrame(() => scrollTo(0, +y)); }
  let seen = null;
  setInterval(async () => {
    try {
      const v = await (await fetch("version.txt", { cache: "no-store" })).text();
      if (seen !== null && v !== seen) { sessionStorage.setItem("preview-scroll", scrollY); location.reload(); }
      seen = v;
    } catch {}
  }, 600);
})();
</script>"""

md = MarkdownIt("commonmark", {"html": True, "typographer": True}).enable(["table", "strikethrough", "replacements", "smartquotes"])
_default_fence = md.renderer.rules.get("fence")


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "section"


def render_chat(body: str) -> str:
    """A ```chat block: each turn starts with `user:`, `assistant:` or `system:`; later lines continue the turn."""
    turns: list[list] = []
    for line in body.splitlines():
        m = re.match(r"^(user|assistant|system)\s*:\s?(.*)$", line, re.I)
        if m:
            turns.append([m.group(1).lower(), m.group(2)])
        elif turns:
            turns[-1][1] += "\n" + line
    rows = "".join(
        f'<div class="turn {who}"><div class="who">{who}</div><div class="said">{md.render(said.strip())}</div></div>' for who, said in turns
    )
    return f'<div class="chat">{rows}</div>\n'


def fence(self, tokens, idx, options, env):
    token = tokens[idx]
    if token.info.strip() == "chat":
        return render_chat(token.content)
    return _default_fence(tokens, idx, options, env)


md.add_render_rule("fence", fence)


class Stash:
    """Swap spans markdown would mangle (math, sidenotes, ::: blocks) for inert placeholders, and swap them back after."""

    def __init__(self):
        self.items: list[str] = []

    def put(self, rendered: str, block: bool = False) -> str:
        self.items.append(rendered)
        key = f"QQSTASH{len(self.items) - 1}QQ"
        return f"\n\n{key}\n\n" if block else key

    def restore(self, out: str) -> str:
        for _ in range(3):  # stashed items can contain other placeholders
            out = re.sub(r"<p>QQSTASH(\d+)QQ</p>", lambda m: self.items[int(m.group(1))], out)
            out = re.sub(r"QQSTASH(\d+)QQ", lambda m: self.items[int(m.group(1))], out)
        return out


def protect_inline(text: str, stash: Stash, state: dict) -> str:
    """Math ($...$, $$...$$), sidenotes (^[...]) and citations ([@key], @key) outside code spans and fences."""

    def sub(m):
        if m.group("code"):
            return m.group(0)
        if m.group("display") is not None:
            state["math"] = True
            return stash.put(f'<div class="math-display">\\[{html.escape(m.group("display"))}\\]</div>', block=True)
        if m.group("inline") is not None:
            state["math"] = True
            return stash.put(f"\\({html.escape(m.group('inline'))}\\)")
        if m.group("cite") is not None:
            return cite_group(m.group(0), m.group("cite"), stash, state)
        if m.group("narr") is not None:
            key = m.group("narr")
            if key not in state["bib"]:
                return m.group(0)  # not a citation (@fig:..., a handle, ...)
            names, yr = cite_label(key, state)
            return stash.put(f'<a class="cite" href="#ref-{slugify(key)}" title="{cite_title(key, state)}">{html.escape(names)} ({yr})</a>')
        state["notes"] += 1
        n = state["notes"]
        body = md.renderInline(protect_inline(m.group("note"), stash, state))
        return stash.put(
            f'<label for="sn-{n}" class="sn-ref">{n}</label><input type="checkbox" id="sn-{n}" class="sn-toggle">'
            f'<span class="sn-body"><span class="sn-num">{n}.</span>{body}</span>'
        )

    pattern = re.compile(
        r"(?P<code>^```.*?^```|`[^`\n]+`)"
        r"|\$\$(?P<display>.+?)\$\$"
        r"|(?<![\\$\w])\$(?P<inline>[^\s$](?:[^$\n]*?[^\s$])?)\$(?![\w$])"
        r"|\^\[(?P<note>(?:[^\[\]]|\[[^\[\]]*\])+)\]"
        r"|\[(?P<cite>[^\[\]]*@[^\[\]]*)\](?!\()"
        rf"|(?<![\w@.\[])@(?P<narr>{KEY})",
        re.S | re.M,
    )
    return pattern.sub(sub, text)


def cite_label(key: str, state: dict) -> tuple[str, str]:
    if key not in state["cited"]:
        state["cited"].append(key)
    return state["labels"][key]


def cite_title(key: str, state: dict) -> str:
    return html.escape(bib.plain(state["bib"][key], state["labels"][key][1]))


def cite_group(original: str, inner: str, stash: Stash, state: dict) -> str:
    """[see @a, p. 3; @b] -> (see A et al., 2026, p. 3; B and C, 2025)."""
    items = [re.match(rf"^(?P<pre>.*?)@(?P<key>{KEY})(?P<post>.*)$", part.strip(), re.S) for part in inner.split(";")]
    if not all(items) or all(it.group("key").startswith("fig:") for it in items):
        return original
    out = []
    for it in items:
        key, pre, post = it.group("key"), it.group("pre").strip(), it.group("post").strip()
        if key not in state["bib"]:
            print(f"warning: no entry for @{key} in the .bib")
            out.append(f'<span class="cite-missing">??{html.escape(key)}</span>')
            continue
        names, yr = cite_label(key, state)
        text = f"{html.escape(names)}, {yr}" + (f", {html.escape(post.lstrip(', '))}" if post else "")
        out.append((f"{html.escape(pre)} " if pre else "") + f'<a href="#ref-{slugify(key)}" title="{cite_title(key, state)}">{text}</a>')
    return stash.put(f'<span class="cite">({"; ".join(out)})</span>')


def embed_images(page: str, base: Path) -> str:
    """Inline every local <img src> (relative to site/) as a data: URI, since the published page is a single file."""

    def sub(m):
        src = html.unescape(m.group(2))
        if re.match(r"^(https?:|data:|//)", src):
            return m.group(0)
        path = (base / src).resolve()
        if not path.is_file():
            print(f"warning: image not found: {src} (paths are relative to site/)")
            return m.group(0)
        kind = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        return f'{m.group(1)}data:{kind};base64,{base64.b64encode(path.read_bytes()).decode()}"'

    return re.sub(r'(<img\b[^>]*?\ssrc=")([^"]+)"', sub, page)


def references(state: dict) -> str:
    entries, labels = state["bib"], state["labels"]
    order = sorted(state["cited"], key=lambda k: ([a[1].lower() for a in bib.people(entries[k].get("author", ""))] or [bib.label_names(entries[k]).lower()], labels[k][1]))
    items = "".join(f'<li id="ref-{slugify(k)}">{bib.reference_html(entries[k], labels[k][1])}</li>' for k in order)
    return f'<section class="references"><h2 id="references">References</h2><ul>{items}</ul></section>'


def render(text: str, figures: dict, used: dict, stash: Stash, state: dict) -> str:
    """Markdown with ::: blocks. `::: figure <name> [wide|narrow]` ... `:::` (body = caption); `::: note [label]` ... `:::`."""

    def block(m):
        kind, args, body = m.group(1), m.group(2).split(), m.group(3)
        if kind == "figure":
            name, size = args[0], (args[1] if len(args) > 1 else "")
            image = Path(name).suffix.lower() in IMAGE_TYPES
            src, name = (name, Path(name).stem) if image else (None, name)  # an image figure is referenced by its file stem
            used[name] = len(used) + 1
            n = used[name]
            if image:
                state["images"].add(name)
            caption = render(body, figures, used, stash, state).strip()
            caption = re.sub(r"^<p>", f'<p><span class="fig-label">Figure {n}.</span> ', caption, count=1) if caption else f'<p><span class="fig-label">Figure {n}.</span></p>'
            if image:
                # Restore stashed citations/math first, so their markup is stripped rather than spliced into the attribute.
                alt = html.unescape(re.sub(r"<[^>]+>", "", stash.restore(caption)))
                alt = html.escape(re.sub(r"\s+", " ", alt).removeprefix(f"Figure {n}. ").strip(), quote=True)
                plot = f'<img class="fig-image" src="{html.escape(src)}" alt="{alt}">'
            elif name in figures:
                plot = f'<div class="plot-scroll"><div class="plot" data-fig="{html.escape(name)}"></div></div>'
            else:
                plot = f'<div class="fig-missing">No figure named <code>{html.escape(name)}</code>. Save it from a notebook with <code>ip.save(fig, "{html.escape(name)}")</code>.</div>'
            # Images and default Plotly figures sit in the text column and overflow it evenly on both sides; `wide`
            # Plotly figures take the wide span, `narrow` ones the text width.
            cls = f"image-fig {size}".strip() if image else {"wide": "l-wide", "narrow": ""}.get(size, "plot-fig")
            return stash.put(f'<figure id="fig-{slugify(name)}" class="{cls}">{plot}<figcaption>{caption}</figcaption></figure>', block=True)
        label = " ".join(args) or "Note"
        return stash.put(f'<aside class="note"><div class="note-label">{html.escape(label)}</div>{render(body, figures, used, stash, state)}</aside>', block=True)

    text = re.sub(r"^:::[ \t]*(figure|note)\b[ \t]*(.*?)[ \t]*\n(.*?)^:::[ \t]*$", block, text, flags=re.S | re.M)
    text = protect_inline(text, stash, state)
    tokens = md.parse(text)
    seen = state.setdefault("heading_ids", {})
    for i, tok in enumerate(tokens):
        if tok.type == "heading_open" and tok.tag in ("h2", "h3"):
            title = tokens[i + 1].content
            # The id comes from the heading as displayed (citations and math restored, tags dropped), not from the
            # placeholders in `title`; a repeated heading (e.g. "Set-Up") gets -2, -3, ... so every id is unique.
            slug = slugify(html.unescape(re.sub(r"<[^>]+>", "", stash.restore(title))))
            seen[slug] = seen.get(slug, 0) + 1
            if seen[slug] > 1:
                slug = f"{slug}-{seen[slug]}"
            tok.attrSet("id", slug)
            if tok.tag == "h2":
                state["toc"].append((slug, tokens[i + 1].children and md.renderer.renderInline(tokens[i + 1].children, md.options, {}) or title))
    out = md.renderer.render(tokens, md.options, {})
    return re.sub(r"<table>(.*?)</table>", r'<div class="table-wrap"><table>\1</table></div>', out, flags=re.S)


def build(out: Path = OUT, live_reload: bool = False) -> Path | None:
    """Build the page to `out`; returns the .bib it read (if any), so --watch can watch it too."""
    raw = ARTICLE.read_text(encoding="utf-8")
    meta, body = {}, raw
    if raw.startswith("---"):
        _, fm, body = raw.split("---", 2)
        meta = yaml.safe_load(fm) or {}
    body = re.sub(r"<!--.*?-->", "", body, flags=re.S)  # commented-out drafts: drop before figure fences or citations see them

    bib_path = SITE / meta.get("bibliography", "references.bib")
    entries = bib.parse(bib_path.read_text(encoding="utf-8")) if bib_path.exists() else {}
    # Labels (and their 2026a/2026b suffixes) need every cited key up front, in order of first citation.
    subtitle_md = str(meta.get("subtitle") or "")
    cited = list(dict.fromkeys(k for k in re.findall(rf"@({KEY})", subtitle_md + "\n" + body) if k in entries))

    figures = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(FIGURES.glob("*.json"))}
    used: dict[str, int] = {}
    stash, state = Stash(), {"math": False, "notes": 0, "toc": [], "bib": entries, "labels": bib.labels(entries, cited), "cited": [], "images": set()}
    # The subtitle goes first, so its citations take the first a/b labels and make the reference list too.
    subtitle = stash.restore(md.renderInline(protect_inline(subtitle_md, stash, state))) if subtitle_md else ""
    content = stash.restore(render(body, figures, used, stash, state))
    if state["cited"]:
        content += references(state)
        state["toc"].append(("references", "References"))

    def xref(m):
        name = m.group(1)
        if name not in used:
            print(f"warning: @fig:{name} refers to a figure the article doesn't show")
            return "Figure ??"
        return f'<a class="xref" href="#fig-{slugify(name)}">Figure {used[name]}</a>'

    content = re.sub(r"@fig:([\w-]+)", xref, content)
    content = embed_images(content, SITE)

    title = html.escape(str(meta.get("title", "Untitled")))
    authors = meta.get("authors") or []
    byline = "".join(
        f'<div class="author"><span>{html.escape(a["name"] if isinstance(a, dict) else str(a))}</span>'
        + (f'<span class="aff">{html.escape(a["affiliation"])}</span>' if isinstance(a, dict) and a.get("affiliation") else "")
        + "</div>"
        for a in authors
    )
    toc = ""
    if len(state["toc"]) >= 3 and meta.get("toc", True):
        items = "".join(f'<li><a href="#{slug}">{stash.restore(label)}</a></li>' for slug, label in state["toc"])
        toc = f'<nav class="toc" aria-label="Contents"><details open><summary>Contents</summary><ol>{items}</ol></details></nav>'
    date = meta.get("date")
    updated = f"updated {dt.date.today():%B %-d, %Y}"
    missing = sorted(n for n in used if n not in figures and n not in state["images"])  # missing image files warn in embed_images

    page = TEMPLATE.read_text(encoding="utf-8")
    fields = {
        "title": title,
        "subtitle": f'<p class="subtitle">{subtitle}</p>' if subtitle else "",
        "byline": (f'<div class="byline">{byline}</div>' if byline else "") + (f'<div class="date">{html.escape(str(date))}</div>' if date else ""),
        "updated": updated,
        "toc": toc,
        "content": content,
        "figures": json.dumps({n: figures[n] for n in used if n in figures}).replace("</", "<\\/"),
        "mathjax": MATHJAX if state["math"] else "",
        "livereload": LIVE_RELOAD if live_reload else "",
    }
    page = re.sub(r"\{\{(\w+)\}\}", lambda m: fields[m.group(1)], page)

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    if len(page) > 15 * 2**20:
        print(f"warning: the page is {len(page) / 2**20:.1f} MB; artifacts are limited to 16 MB (shrink or compress images)")
    print(f"{dt.datetime.now():%H:%M:%S} wrote {out.relative_to(SITE.parent)} ({len(page) / 1024:.0f} KB, {len(used)} figures, {state['notes']} sidenotes, {len(state['cited'])} references)")
    unused = sorted(set(figures) - set(used))
    if unused:
        print("saved but not in the article:", ", ".join(unused))
    if missing:
        print("in the article but not saved:", ", ".join(missing))


    return bib_path if bib_path.exists() else None


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, ".html": "text/html; charset=utf-8"}

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, *args):
        pass


def watch(port: int) -> None:
    """Serve build/preview/ and rebuild it whenever the article, figures, .bib or template change."""
    sys.stdout.reconfigure(line_buffering=True)
    PREVIEW.mkdir(parents=True, exist_ok=True)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), functools.partial(QuietHandler, directory=PREVIEW))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"preview at http://127.0.0.1:{port}  (VS Code: Ports tab -> open in browser; Ctrl-C to stop)")

    def stamp(bib_path):
        paths = [ARTICLE, TEMPLATE, *FIGURES.glob("*.json"), *(p for p in IMAGES.rglob("*") if p.is_file()), *([bib_path] if bib_path else [])]
        return tuple(sorted((str(p), p.stat().st_mtime_ns) for p in paths if p.exists()))

    bib_path, last = None, None
    while True:
        if stamp(bib_path) != last:
            try:
                bib_path = build(PREVIEW / "index.html", live_reload=True) or bib_path
                (PREVIEW / "version.txt").write_text(str(time.time()))
            except Exception:
                traceback.print_exc()
                print("build failed; fix the error and save again")
            last = stamp(bib_path)
        time.sleep(0.4)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--watch", action="store_true", help="serve a live preview that rebuilds on save")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.watch:
        try:
            watch(args.port)
        except KeyboardInterrupt:
            pass
    else:
        build()


if __name__ == "__main__":
    main()
