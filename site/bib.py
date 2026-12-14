"""A small BibTeX reader and author-year formatter for build.py (no dependencies).

Handles what reference managers and Google Scholar export: @type{key, field = {...} | "..." | 123, ...}, nested braces,
@string macros with # concatenation, and the common LaTeX accents and escapes.
"""

import html
import re
import unicodedata

ACCENTS = {"\"": "\u0308", "'": "\u0301", "`": "\u0300", "^": "\u0302", "~": "\u0303", "=": "\u0304", ".": "\u0307",
           "c": "\u0327", "v": "\u030c", "H": "\u030b", "u": "\u0306", "k": "\u0328", "r": "\u030a"}  # fmt: skip
SYMBOLS = {"ss": "ß", "o": "ø", "O": "Ø", "aa": "å", "AA": "Å", "ae": "æ", "AE": "Æ", "oe": "œ", "l": "ł", "L": "Ł", "i": "ı"}
MONTHS = {"jan": "January", "feb": "February", "mar": "March", "apr": "April", "may": "May", "jun": "June",
          "jul": "July", "aug": "August", "sep": "September", "oct": "October", "nov": "November", "dec": "December"}  # fmt: skip


def parse(text: str) -> dict[str, dict]:
    """Entries by key; each is {"type": ..., field: raw value, ...} with lower-case field names."""
    entries, strings, i = {}, dict(MONTHS), 0
    while (at := text.find("@", i)) != -1:
        m = re.match(r"@\s*(\w+)\s*([{(])", text[at:])
        if not m:
            i = at + 1
            continue
        kind, i = m.group(1).lower(), at + m.end()
        close = "}" if m.group(2) == "{" else ")"
        if kind in ("comment", "preamble"):
            i = _skip_group(text, i - 1)
            continue
        if kind != "string":
            km = re.match(r"\s*([^,\s]+)\s*,", text[i:])
            if not km:
                continue
            key, i = km.group(1), i + km.end()
        fields = {}
        while True:
            fm = re.match(r"\s*([\w\-:.]+)\s*=\s*", text[i:])
            if not fm:
                break
            name, i = fm.group(1).lower(), i + fm.end()
            value, i = _value(text, i, strings)
            fields[name] = value
            cm = re.match(r"\s*,?", text[i:])
            i += cm.end()
        end = re.match(rf"\s*{re.escape(close)}", text[i:])
        i += end.end() if end else 0
        if kind == "string":
            strings.update({k: v for k, v in fields.items()})
        else:
            entries[key] = {"type": kind, **fields}
    return entries


def _skip_group(text: str, i: int) -> int:
    depth = 0
    for j in range(i, len(text)):
        depth += {"{": 1, "(": 1, "}": -1, ")": -1}.get(text[j], 0)
        if depth == 0:
            return j + 1
    return len(text)


def _value(text: str, i: int, strings: dict) -> tuple[str, int]:
    """A field value, with # concatenation and @string macros."""
    parts = []
    while True:
        while i < len(text) and text[i].isspace():
            i += 1
        if i < len(text) and text[i] == "{":
            depth, j = 0, i
            for j in range(i, len(text)):
                depth += {"{": 1, "}": -1}.get(text[j], 0)
                if depth == 0:
                    break
            parts.append(text[i + 1 : j])
            i = j + 1
        elif i < len(text) and text[i] == '"':
            j = i + 1
            while j < len(text) and not (text[j] == '"' and text[j - 1] != "\\"):
                j += 1
            parts.append(text[i + 1 : j])
            i = j + 1
        else:
            m = re.match(r"[\w\-:.]+", text[i:])
            if not m:
                break
            word = m.group(0)
            parts.append(strings.get(word.lower(), word))
            i += m.end()
        m = re.match(r"\s*#\s*", text[i:])
        if not m:
            break
        i += m.end()
    return "".join(parts), i


def clean(s: str) -> str:
    """LaTeX to plain Unicode text: accents, escapes, dashes, ties; braces and font commands dropped."""
    s = re.sub(r"\\([\"'`^~=.])\s*\{?\s*(\\?[A-Za-z])\s*\}?", lambda m: m.group(2).lstrip("\\") + ACCENTS[m.group(1)], s)
    s = re.sub(r"\\([cvHukr])\s*\{\s*([A-Za-z])\s*\}|\\([cvHukr])\s+([A-Za-z])", lambda m: (m.group(2) or m.group(4)) + ACCENTS[m.group(1) or m.group(3)], s)
    s = re.sub(r"\\(ss|aa|AA|ae|AE|oe|o|O|l|L|i)(?![A-Za-z])\s?", lambda m: SYMBOLS[m.group(1)], s)
    s = re.sub(r"\\(?:emph|textit|textbf|textsc|texttt|textrm|mathrm|url|href\{[^}]*\})\s*", "", s)
    s = re.sub(r"\\([&%$#_{}])", r"\1", s)
    s = s.replace("---", "—").replace("--", "–").replace("~", "\u00a0").replace("``", "“").replace("''", "”")
    s = re.sub(r"\\[A-Za-z]+\s*", "", s).replace("{", "").replace("}", "")
    return unicodedata.normalize("NFC", re.sub(r"\s+", " ", s).strip())


def _split_top(s: str, sep: str) -> list[str]:
    """Split on `sep` (a regex) outside braces."""
    out, depth, start = [], 0, 0
    for m in re.finditer(rf"[{{}}]|{sep}", s):
        tok = m.group(0)
        if tok == "{":
            depth += 1
        elif tok == "}":
            depth -= 1
        elif depth == 0:
            out.append(s[start : m.start()])
            start = m.end()
    out.append(s[start:])
    return [p.strip() for p in out if p.strip()]


def people(raw: str) -> list[tuple[str, str]]:
    """(first, last) per author; a fully braced name ({OpenAI}) is kept whole as `last`."""
    out = []
    for name in _split_top(raw, r"\s+and\s+"):
        if name.startswith("{") and name.endswith("}") and _split_top(name[1:-1], ",") == [name[1:-1]]:
            out.append(("", clean(name)))
            continue
        parts = _split_top(name, ",")
        if len(parts) >= 2:  # Last, First  (or Last, Jr, First)
            out.append((clean(parts[-1]), clean(parts[0])))
            continue
        words = _split_top(name, r"\s+")
        # "First von Last": the last name starts at the first lower-case particle, else it is the final word.
        k = next((j for j, w in enumerate(words[:-1]) if j > 0 and w[:1].islower()), len(words) - 1)
        out.append((clean(" ".join(words[:k])), clean(" ".join(words[k:]))))
    return out


def label_names(entry: dict) -> str:
    authors = people(entry.get("author") or entry.get("editor") or "")
    if not authors:
        return clean(entry.get("organization") or entry.get("publisher") or entry.get("title", "?"))
    last = [a[1] for a in authors]
    return last[0] if len(last) == 1 else f"{last[0]} and {last[1]}" if len(last) == 2 else f"{last[0]} et al."


def year(entry: dict) -> str:
    y = entry.get("year") or entry.get("date", "")[:4]
    return clean(y) or "n.d."


def labels(entries: dict, keys: list[str]) -> dict[str, tuple[str, str]]:
    """(names, year + a/b/... suffix) per cited key, disambiguating identical author-year pairs in citation order."""
    base = {k: (label_names(entries[k]), year(entries[k])) for k in keys}
    out = {}
    for k in keys:
        same = [j for j in keys if base[j] == base[k]]
        suffix = "abcdefghijklmnopqrstuvwxyz"[same.index(k)] if len(same) > 1 else ""
        out[k] = (base[k][0], base[k][1] + suffix)
    return out


def link(entry: dict) -> str:
    if entry.get("doi"):
        return "https://doi.org/" + re.sub(r"^https?://(dx\.)?doi\.org/", "", entry["doi"].strip())
    if entry.get("url"):
        return entry["url"].strip()
    if (entry.get("archiveprefix", "").lower() == "arxiv" or entry.get("eprinttype", "").lower() == "arxiv") and entry.get("eprint"):
        return "https://arxiv.org/abs/" + entry["eprint"].strip()
    return ""


def reference_html(entry: dict, yr: str) -> str:
    """Authors. Year. Title. Venue. Link."""
    esc = lambda s: html.escape(clean(s))  # noqa: E731
    authors = people(entry.get("author") or entry.get("editor") or "")
    names = [html.escape(f"{f} {l}".strip()) for f, l in authors]
    who = names[0] if len(names) == 1 else " and ".join(names) if len(names) == 2 else ", ".join(names[:-1]) + ", and " + names[-1] if names else ""
    parts = [who, html.escape(yr)] if who else [html.escape(yr)]
    title = esc(entry.get("title", ""))
    url = link(entry)
    parts.append(f'<a href="{html.escape(url)}">{title}</a>' if url and title else title)
    venue = entry.get("journal") or entry.get("booktitle") or entry.get("school") or entry.get("institution") or entry.get("howpublished") or ""
    if venue:
        v = f"<em>{esc(venue)}</em>"
        if entry.get("volume"):
            v += f", {esc(entry['volume'])}" + (f"({esc(entry['number'])})" if entry.get("number") else "")
        if entry.get("pages"):
            v += f", {esc(entry['pages'])}"
        parts.append(("In " if entry.get("booktitle") else "") + v)
    elif entry.get("eprint"):
        parts.append(f"arXiv:{esc(entry['eprint'])}")
    elif entry.get("publisher"):
        parts.append(esc(entry["publisher"]))
    return ". ".join(p.rstrip(".") for p in parts if p) + "."


def plain(entry: dict, yr: str) -> str:
    """The reference as plain text, for a citation's hover tooltip."""
    return html.unescape(re.sub(r"<[^>]+>", "", reference_html(entry, yr)))
