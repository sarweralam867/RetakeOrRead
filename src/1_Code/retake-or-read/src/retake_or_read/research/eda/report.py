"""The EDA report in two forms from one description.

* ``eda_report.md``: readable in any editor and on GitHub, with links to the figure files;
* ``eda_report.html``: one self-contained file with every figure embedded, to open in a
  browser, print to PDF or show in the session as it is.
"""

from __future__ import annotations

import base64
import html
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .findings import Finding


@dataclass(frozen=True)
class Exhibit:
    file: str  # path relative to the report folder
    caption: str


@dataclass(frozen=True)
class TableBlock:
    title: str
    frame: pd.DataFrame  # formatted for reading
    source: str | None = None  # the CSV that holds the full numbers


@dataclass
class Section:
    title: str
    lead: str
    figures: list[Exhibit] = field(default_factory=list)
    tables: list[TableBlock] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


@dataclass
class Report:
    title: str
    meta: list[str]
    notices: list[str]
    findings: list[Finding]
    sections: list[Section]


# Number formatting
def _format(value: Any, kind: str) -> str:
    if value is None or (isinstance(value, (float, np.floating)) and not np.isfinite(value)):
        return ""
    if kind == "text":
        return str(value)
    if kind == "int":
        return f"{round(float(value)):,}"
    if kind == "pct":
        return f"{100.0 * float(value):.1f}%"
    if kind == "pct0":
        return f"{100.0 * float(value):.0f}%"
    if kind == "f1":
        return f"{float(value):,.1f}"
    if kind == "f2":
        return f"{float(value):.2f}"
    if kind == "f3":
        return f"{float(value):.3f}"
    if kind == "points":
        return f"{float(value):+.2f}"
    if kind == "p":
        return "< 0.001" if float(value) < 0.001 else f"{float(value):.3f}"
    if kind == "auto":
        number = float(value)
        return f"{int(number):,}" if number == int(number) else f"{number:,.2f}"
    raise ValueError(f"unknown format {kind!r}")


def display(frame: pd.DataFrame, columns: dict[str, tuple[str, str]]) -> pd.DataFrame:
    """Pick, rename and format columns: ``{source column: (header, kind)}``."""
    out = {}
    for column, (header, kind) in columns.items():
        out[header] = [_format(value, kind) for value in frame[column]]
    return pd.DataFrame(out)


# Markdown
def _markdown_table(frame: pd.DataFrame) -> str:
    header = "| " + " | ".join(str(c) for c in frame.columns) + " |"
    rule = "| " + " | ".join("---" for _ in frame.columns) + " |"
    rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in frame.itertuples(index=False, name=None)]
    return "\n".join([header, rule, *rows])


def findings_markdown(findings: list[Finding]) -> str:
    lines = []
    for index, finding in enumerate(findings, start=1):
        lines.append(f"{index}. **{finding.title}.** {finding.text}")
        lines.append(f"   *What it changes:* {finding.implication}")
        lines.append(f"   *Evidence:* {', '.join(f'`{name}`' for name in finding.evidence)}")
        lines.append("")
    return "\n".join(lines)


def to_markdown(report: Report) -> str:
    lines = [f"# {report.title}", ""]
    lines += [" ".join(report.meta), ""]
    for notice in report.notices:
        lines += [f"> {notice}", ""]
    lines += ["## Findings", "", findings_markdown(report.findings)]
    for section in report.sections:
        lines += [f"## {section.title}", "", section.lead, ""]
        for figure in section.figures:
            lines += [f"![{figure.caption}]({figure.file})", "", f"*{figure.caption}*", ""]
        for table in section.tables:
            source = f" (all numbers: `{table.source}`)" if table.source else ""
            lines += [f"**{table.title}**{source}", "", _markdown_table(table.frame), ""]
        for note in section.notes:
            lines += [note, ""]
    return "\n".join(lines).rstrip() + "\n"


# HTML
_CSS = """
:root { --ink: #191919; --ink2: #5f5f5f; --line: #e3e3e3; --soft: #f6f6f4; --accent: #1f6fc9; }
* { box-sizing: border-box; }
html { -webkit-text-size-adjust: 100%; }
body { margin: 0; background: #fff; color: var(--ink);
  font: 16px/1.55 system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif; }
main { max-width: 62rem; margin: 0 auto; padding: 2.5rem 1.5rem 4rem; }
h1 { font-size: 1.9rem; line-height: 1.2; margin: 0 0 .4rem; }
h2 { font-size: 1.3rem; line-height: 1.25; margin: 3rem 0 .6rem; padding-top: 1.2rem; border-top: 1px solid var(--line); }
p { margin: .6rem 0; max-width: 46rem; }
.meta { color: var(--ink2); font-size: .92rem; }
.notice { background: var(--soft); border-left: 4px solid var(--accent); padding: .7rem 1rem; margin: 1rem 0; max-width: 46rem; }
ol.findings { padding-left: 1.4rem; max-width: 48rem; }
ol.findings > li { margin: 0 0 1.1rem; padding-left: .3rem; }
ol.findings .changes { display: block; margin-top: .3rem; color: var(--ink); }
ol.findings .evidence { display: block; margin-top: .25rem; color: var(--ink2); font-size: .86rem; }
.label { font-weight: 600; }
.tag { display: inline-block; font-size: .75rem; color: var(--ink2); border: 1px solid var(--line);
  border-radius: 999px; padding: 0 .55rem; margin-left: .4rem; vertical-align: 2px; white-space: nowrap; }
figure { margin: 1.4rem 0; }
figure img { max-width: 100%; height: auto; display: block; border: 1px solid var(--line); border-radius: 6px; }
figcaption { color: var(--ink2); font-size: .9rem; margin-top: .45rem; max-width: 46rem; }
.table-wrap { overflow-x: auto; margin: 1.2rem 0; }
table { border-collapse: collapse; font-size: .9rem; font-variant-numeric: tabular-nums; }
.table-title { font-size: .9rem; font-weight: 600; margin: 0 0 .4rem; max-width: none; }
.table-title .source { font-weight: 400; color: var(--ink2); }
th, td { text-align: left; padding: .32rem .9rem .32rem 0; border-bottom: 1px solid var(--line); vertical-align: top; }
th { color: var(--ink2); font-weight: 600; border-bottom: 1px solid #bdbdbd; }
td.num, th.num { text-align: right; padding-right: 1.1rem; }
code { font: .88em ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; background: var(--soft);
  padding: .05rem .3rem; border-radius: 4px; overflow-wrap: anywhere; }
nav { margin: 1.2rem 0 0; font-size: .92rem; display: flex; flex-wrap: wrap; gap: .25rem 1rem; max-width: 46rem; }
nav a { color: var(--accent); white-space: nowrap; }
@media print {
  main { max-width: none; padding: 0; }
  h2 { break-after: avoid; }
  figure, .table-wrap, ol.findings > li { break-inside: avoid; }
  nav { display: none; }
}
"""

_NUMBER = re.compile(r"^[+\-±<> ]*[\d,]+(\.\d+)?%?$")


def _inline(text: str) -> str:
    """Escape for HTML and turn `code`, **strong** and *emphasis* into tags."""
    escaped = html.escape(text, quote=False)
    escaped = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
    escaped = re.sub(r"\*\*([^*\n]+)\*\*", r"<strong>\1</strong>", escaped)
    return re.sub(r"(?<![\w*])\*([^*\n]+)\*(?![\w*])", r"<em>\1</em>", escaped)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def _html_table(table: TableBlock, number: int) -> str:
    """A table under its title. The title sits outside the table so that it never sets the table's width."""
    frame = table.frame
    numeric = [
        bool(len(frame)) and all(_NUMBER.match(str(v)) or str(v) == "" for v in frame[column])
        for column in frame.columns
    ]
    source = (
        f' <span class="source">(all numbers: <code>{html.escape(table.source)}</code>)</span>'
        if table.source
        else ""
    )
    parts = [
        f'<div class="table-wrap"><p class="table-title" id="table-{number}">{_inline(table.title)}{source}</p>'
        f'<table aria-labelledby="table-{number}"><thead><tr>'
    ]
    for column, is_number in zip(frame.columns, numeric, strict=True):
        parts.append(f'<th scope="col"{" class=num" if is_number else ""}>{html.escape(str(column))}</th>')
    parts.append("</tr></thead><tbody>")
    for row in frame.itertuples(index=False, name=None):
        parts.append("<tr>")
        for value, is_number in zip(row, numeric, strict=True):
            parts.append(f"<td{' class=num' if is_number else ''}>{_inline(str(value))}</td>")
        parts.append("</tr>")
    parts.append("</tbody></table></div>")
    return "".join(parts)


def _embed(path: Path) -> str:
    kind = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    return f"data:{kind};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def to_html(report: Report, folder: Path) -> str:
    """One file that needs nothing else: figures are embedded."""
    body = [f"<h1>{html.escape(report.title)}</h1>", f'<p class="meta">{_inline(" ".join(report.meta))}</p>']
    for notice in report.notices:
        body.append(f'<p class="notice">{_inline(notice)}</p>')
    links = ['<a href="#findings">Findings</a>'] + [
        f'<a href="#{_slug(section.title)}">{html.escape(section.title)}</a>' for section in report.sections
    ]
    body.append(f'<nav aria-label="Sections">{"".join(links)}</nav>')
    body.append('<h2 id="findings">Findings</h2><ol class="findings">')
    for finding in report.findings:
        evidence = ", ".join(f"<code>{html.escape(name)}</code>" for name in finding.evidence)
        body.append(
            f'<li><span class="label">{html.escape(finding.title)}.</span>'
            f'<span class="tag">from the {html.escape(finding.source)}</span> {_inline(finding.text)}'
            f'<span class="changes"><span class="label">What it changes:</span> {_inline(finding.implication)}</span>'
            f'<span class="evidence">Evidence: {evidence}</span></li>'
        )
    body.append("</ol>")
    table_number = 0
    for section in report.sections:
        body.append(f'<h2 id="{_slug(section.title)}">{html.escape(section.title)}</h2>')
        body.append(f"<p>{_inline(section.lead)}</p>")
        for figure in section.figures:
            body.append(
                f'<figure><img src="{_embed(folder / figure.file)}" alt="{html.escape(figure.caption, quote=True)}">'
                f"<figcaption>{_inline(figure.caption)} <code>{html.escape(figure.file)}</code></figcaption></figure>"
            )
        for table in section.tables:
            table_number += 1
            body.append(_html_table(table, table_number))
        for note in section.notes:
            body.append(f"<p>{_inline(note)}</p>")
    return (
        '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{html.escape(report.title)}</title>\n<style>{_CSS}</style>\n</head>\n<body>\n<main>\n"
        + "\n".join(body)
        + "\n</main>\n</body>\n</html>\n"
    )
