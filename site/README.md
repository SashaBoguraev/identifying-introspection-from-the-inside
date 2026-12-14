# Write-up site

`article.md` is the text. `figures/` holds Plotly figures saved from the notebooks. `build.py` combines them into one
page, `build/index.html`, which is published as a private Claude artifact.

## Workflow

1. In a notebook, after a figure is built: `ip.save(fig, "patch_by_layer")` (writes `figures/patch_by_layer.json`).
2. Write in `article.md`.
3. Preview: `uv run python site/build.py --watch`, then open http://127.0.0.1:8000 (in VS Code Remote: the Ports tab,
   "Open in Browser"). The page rebuilds and reloads each time you save the article, a figure, the `.bib` or the
   template; build errors print in the terminal. `--port` picks another port. Restart it after editing `build.py` itself.
4. Ask Claude to republish. That runs a plain `uv run python site/build.py` (to `site/build/index.html`, without the
   preview's reload script) and publishes it to the artifact link.

## Syntax

Markdown (CommonMark plus tables), with:

| What | Write |
|---|---|
| Front matter | `title`, `subtitle`, `authors` (each `name` + optional `affiliation`), `date`, `toc: false` to hide the contents |
| Figure | `::: figure <name>` on its own line, the caption, then `:::`. Add `wide` (more of the screen) or `narrow` (text width) after the name. Figures are numbered in order. |
| Image figure | the same block with an image path: `::: figure images/attention.png` (or `.svg`, `.jpg`, `.gif`, `.webp`). Numbered with the other figures and referenced by its file name without the extension, `@fig:attention`. |
| Inline image | `![alt text](images/diagram.png)`, or `<img src="images/diagram.png" width="300">` to set a size |
| Figure reference | `@fig:<name>` becomes a link, "Figure 3" |
| Citation | `[@key]` → (Atkinson et al., 2026); `[see @a, p. 3; @b]` → (see A, 2026, p. 3; B, 2025); `@key` in a sentence → Atkinson et al. (2026). Keys come from `references.bib` (or the file named by `bibliography:` in the front matter, relative to `site/`). Only cited entries are listed, under an automatic References section at the end. |
| Math | `$inline$` and `$$display$$` (TeX, rendered with MathJax) |
| Sidenote | `^[note text]` |
| Aside | `::: note` (or `::: note <label>`), the text, then `:::` |
| Transcript | a fenced block with the language `chat`; each turn starts with `user:`, `assistant:` or `system:` |
| Highlight | `<mark>text</mark>` (raw HTML is allowed anywhere) |

Images go in `site/images/` (paths are relative to `site/`). The build embeds them in the page, because the published
artifact is a single file; keep the total under 16 MB. From matplotlib (`plots.py`), SVG stays sharp and small:
`fig.savefig("../site/images/name.svg")`.

Figures follow the page's light or dark theme: the notebook template's background, ink and grid colors are swapped for the
page's. The page drops each figure's title (the caption replaces it) unless saved with `ip.save(fig, name, keep_title=True)`.
