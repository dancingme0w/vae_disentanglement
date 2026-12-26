"""Build the static two-column report from the formulation and results."""

import argparse
from collections import Counter
from html import escape
from pathlib import Path
import re
from struct import unpack
from textwrap import dedent

from latex2mathml.converter import convert
from markdown_it import MarkdownIt

from .paths import BUNDLE

MATH = re.compile(r"(?<!\\)\$\$(.*?)\$\$|(?<!\\)\$([^\n$]+?)\$", re.DOTALL)
IMAGE = re.compile(r"^!\[([^\]]*)\]\(([^()]+)\)$", re.MULTILINE)
TOKEN = re.compile(r"VAEQ(?:INLINE|BLOCK)\d+END")
GRID_HEADING = "## Axis-aligned grid heatmaps"

FORMULATION_SECTIONS = (
    ("Joint likelihood", "Likelihood"),
    ("Training objective", "Loss"),
    ("Experimental setup", "Data"),
    ("Evaluation", "Evaluation"),
    ("References", "References"),
)
RESULT_SECTIONS = (
    ("Axis-aligned ellipses", "Axis-aligned"),
    ("Linearly readable factors", "Extra TC"),
    ("Partial posterior collapse", "Full KL"),
    ("Orientation in rotated ellipses", "Orientation"),
    ("Axis-aligned grid heatmaps", "Seed grid"),
)

GRID_CONTROLS = dedent("""\
    <div class="grid-controls" id="grid-controls" role="group" aria-label="Seed-grid filters">
      <label>Label weight α <select id="alpha" disabled><option value="0">0</option><option value="10">10</option></select></label>
      <label>Seed <select id="seed" disabled><option>0</option><option>1</option><option>2</option></select></label>
      <label>Metric <select id="metric" disabled>
        <option value="mig_r">MIG-R</option><option value="mig">MIG</option>
        <option value="reconstruction_nll">Reconstruction NLL</option>
        <option value="tc">Total correlation</option>
        <option value="log_aspect_ratio">Aspect-ratio R²</option>
      </select></label>
    </div>
""")

GRID = dedent("""\
    <div id="interactive-grid" class="table-scroll" hidden></div>
""")


def math_markup(latex, display):
    latex = latex.strip()
    adapted = latex.replace(r"\begin{aligned}", r"\begin{array}{rl}").replace(r"\end{aligned}", r"\end{array}")
    math = convert(adapted, display="block" if display else "inline")
    math = math.replace("<mtable>", '<mtable displaystyle="true" rowspacing=".4em">')
    math = math.replace("<math ", f'<math alttext="{escape(latex, quote=True)}" ', 1)
    return f'<div class="equation">{math}</div>' if display else math


def heading_id(pane, heading):
    return f"{pane}-{re.sub(r'[^a-z0-9]+', '-', heading.lower()).strip('-')}"


def figure(asset_root, src, alt):
    path = (asset_root / src).resolve()
    if not path.is_relative_to(asset_root) or not path.is_file():
        raise ValueError(f"Invalid local figure: {src}")
    with path.open("rb") as image:
        header = image.read(24)
    size = ""
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        width, height = unpack(">II", header[16:24])
        size = f' width="{width}" height="{height}"'
    link = escape(src, quote=True)
    return (
        f'<figure class="article-figure"><a href="{link}">'
        f'<img src="{link}" alt="{escape(alt, quote=True)}"{size} loading="lazy" decoding="async">'
        f'</a><figcaption>{escape(alt)}</figcaption></figure>'
    )


def render(markdown, pane, asset_root):
    expressions = {}
    headings = Counter()

    def protect(match):
        display = match[1] is not None
        key = f"VAEQ{'BLOCK' if display else 'INLINE'}{len(expressions)}END"
        expressions[key] = math_markup(match[1] if display else match[2], display)
        return key

    def heading(tokens, index, options, env):
        token = tokens[index]
        token.tag = f"h{int(token.tag[1:]) + 1}"
        if token.type == "heading_open":
            title = TOKEN.sub("", tokens[index + 1].content)
            anchor = heading_id(pane, title)
            headings[anchor] += 1
            if headings[anchor] > 1:
                anchor = f"{anchor}-{headings[anchor]}"
            token.attrSet("id", anchor)
        return engine.renderer.renderToken(tokens, index, options, env)

    def link(tokens, index, options, env):
        token = tokens[index]
        href = token.attrGet("href")
        if href == "FORMULATION.md":
            token.attrSet("href", "#formulation")
        elif href.startswith("FORMULATION.md#"):
            token.attrSet("href", f"#formulation-{href.split('#', 1)[1]}")
        elif href.startswith("#"):
            token.attrSet("href", f"#{pane}-{href[1:]}")
        return engine.renderer.renderToken(tokens, index, options, env)

    engine = MarkdownIt("commonmark", {"html": True}).enable("table")
    engine.renderer.rules.update(
        heading_open=heading,
        heading_close=heading,
        link_open=link,
        table_open=lambda *_: '<div class="table-scroll"><table>\n',
        table_close=lambda *_: '</table></div>\n',
    )
    markdown = IMAGE.sub(lambda match: figure(asset_root, match[2], match[1]), markdown)
    body = engine.render(MATH.sub(protect, markdown.strip()))
    body = re.sub(r"<p>(VAEQBLOCK\d+END)</p>", r"\1", body)
    body = TOKEN.sub(lambda match: expressions[match[0]], body)
    if body.count("<math ") != len(expressions):
        raise ValueError("A mathematical expression was dropped while generating the report.")
    return body


def report_panel(pane, title, markdown, sections, asset_root):
    _, _, markdown = markdown.partition("\n")
    markdown = markdown.replace("<details>", "<details open>")
    if pane == "results":
        main, separator, grid = markdown.partition(GRID_HEADING)
        grid_copy, figures_marker, heatmaps = grid.partition("\n![")
        if not separator or not figures_marker:
            raise ValueError("Expected the seed grid and its static heatmaps in RESULTS.md.")
        markdown = (
            f'{main}{separator}\n\n{GRID}\n'
            f'<details>\n<summary>All seed heatmaps</summary>\n\n{grid_copy.strip()}\n\n'
            f'![{heatmaps}\n\n</details>\n'
        )
    body = render(markdown, pane, asset_root)
    nav = []
    for heading, label in sections:
        anchor = heading_id(pane, heading)
        if f'id="{anchor}"' not in body:
            raise ValueError(f"Missing section {heading!r} in {title}.")
        nav.append(f'<a href="#{anchor}">{label}</a>')
    return f"""
    <section class="panel" id="{pane}" aria-labelledby="{pane}-title">
      <header class="panel-header">
        <h2 id="{pane}-title">{title}</h2>
        <nav aria-label="{title} sections">{''.join(nav)}</nav>
        {GRID_CONTROLS if pane == 'results' else ''}
      </header>
      <div class="panel-scroll" role="region" aria-labelledby="{pane}-title" tabindex="0">
        <article class="chapter">{body}</article>
      </div>
    </section>
    """


def page(formulation, results, asset_root):
    left = report_panel("formulation", "Formulation", formulation, FORMULATION_SECTIONS, asset_root)
    right = report_panel("results", "Results", results, RESULT_SECTIONS, asset_root)
    expected = sorted(src for _, src in IMAGE.findall(results))
    if sorted(re.findall(r'<img src="([^"]+)"', right)) != expected:
        raise ValueError("The report must include every published results figure exactly once.")
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>What regularization changes · Gaussian ellipse VAE</title>
  <meta name="description" content="Formulation and results for two Gaussian ellipse VAE experiments.">
  <link rel="stylesheet" href="styles.css">
  <script src="site-data.js" defer></script>
  <script src="site.js" defer></script>
</head>
<body>
  <header class="masthead">
    <div class="wrap masthead-content">
      <h1>What regularization changes</h1>
      <nav class="source-links" aria-label="Report and reproduction">
        <a class="panel-jump" href="#formulation">Formulation</a>
        <a class="panel-jump" href="#results">Results</a>
        <a href="README.md">Reproduction</a>
        <a href="data/axis-grid.csv">Sweep data</a>
        <a href="data/orientation.csv">Orientation data</a>
      </nav>
    </div>
  </header>
  <main class="wrap reading-panels">
    {left}
    {right}
  </main>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=BUNDLE)
    args = parser.parse_args()
    root = args.bundle.resolve()
    result = page((root / "FORMULATION.md").read_text(), (root / "RESULTS.md").read_text(), root)
    (root / "index.html").write_text(result)
    (root / "formulation.html").write_text(dedent("""\
        <!doctype html>
        <html lang="en">
        <meta charset="utf-8">
        <meta http-equiv="refresh" content="0; url=index.html#formulation">
        <title>Formulation · Gaussian ellipse VAE</title>
        <a href="index.html#formulation">Read the formulation</a>
        </html>
    """))
    print("Rendered the formulation and results in independently scrollable columns.")


if __name__ == "__main__":
    main()
