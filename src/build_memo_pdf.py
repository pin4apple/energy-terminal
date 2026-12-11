from pathlib import Path
import re
import shutil
import subprocess

MEMO_MD_PATH = Path("RESEARCH_MEMO.md")
CHARTS_DIR = Path("outputs/charts")
OUT_HTML_PATH = Path("outputs/research_memo.html")
OUT_PDF_PATH = Path("outputs/Emir_Yasin_Kilic_AESO_BESS_Research_Memo.pdf")


def _inline_md(text: str) -> str:
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"\*(.+?)\*", r"<em>\1</em>", text)
    text = re.sub(r"`(.+?)`", r"<code>\1</code>", text)
    return text


def md_to_html_body(md_text: str) -> str:
    lines = md_text.splitlines()
    html_parts: list[str] = []
    in_ul = False
    in_ol = False
    in_table = False
    table_rows: list[list[str]] = []

    def close_lists() -> None:
        nonlocal in_ul, in_ol
        if in_ul:
            html_parts.append("</ul>")
            in_ul = False
        if in_ol:
            html_parts.append("</ol>")
            in_ol = False

    def flush_table() -> None:
        nonlocal in_table, table_rows
        if not in_table or not table_rows:
            in_table = False
            table_rows = []
            return
        header = table_rows[0]
        body = table_rows[2:] if len(table_rows) > 2 else []
        t_html = ['<table class="data-table"><thead><tr>']
        for h in header:
            t_html.append(f"<th>{_inline_md(h.strip())}</th>")
        t_html.append("</tr></thead><tbody>")
        for r in body:
            t_html.append("<tr>")
            for idx, cell in enumerate(r):
                cls = ' class="num"' if idx > 0 else ""
                t_html.append(f"<td{cls}>{_inline_md(cell.strip())}</td>")
            t_html.append("</tr>")
        t_html.append("</tbody></table>")
        html_parts.append("".join(t_html))
        in_table = False
        table_rows = []

    for raw_line in lines:
        line = raw_line.strip()

        if line.startswith("|") and line.endswith("|"):
            close_lists()
            in_table = True
            cells = [c for c in line[1:-1].split("|")]
            table_rows.append(cells)
            continue
        elif in_table:
            flush_table()

        if not line:
            close_lists()
            continue

        if line == "---":
            close_lists()
            html_parts.append("<hr />")
            continue

        if line.startswith("# "):
            close_lists()
            html_parts.append(f"<h1>{_inline_md(line[2:].strip())}</h1>")
            continue

        if line.startswith("### "):
            close_lists()
            html_parts.append(f"<h3>{_inline_md(line[4:].strip())}</h3>")
            continue

        if line.startswith("## "):
            close_lists()
            html_parts.append(f"<h2>{_inline_md(line[3:].strip())}</h2>")
            continue

        if line.startswith("* "):
            if in_ol:
                html_parts.append("</ol>")
                in_ol = False
            if not in_ul:
                html_parts.append("<ul>")
                in_ul = True
            html_parts.append(f"<li>{_inline_md(line[2:].strip())}</li>")
            continue

        m_ol = re.match(r"^(\d+)\.\s+(.+)$", line)
        if m_ol:
            if in_ul:
                html_parts.append("</ul>")
                in_ul = False
            if not in_ol:
                html_parts.append("<ol>")
                in_ol = True
            html_parts.append(f"<li>{_inline_md(m_ol.group(2).strip())}</li>")
            continue

        close_lists()
        html_parts.append(f"<p>{_inline_md(line)}</p>")

    flush_table()
    close_lists()
    return "\n".join(html_parts)


def build_html(memo_body: str) -> str:
    chart_01 = (CHARTS_DIR / "01_cumulative_pnl_oos.png").resolve().as_uri()
    chart_02 = (CHARTS_DIR / "02_model_ablation_and_sensitivity.png").resolve().as_uri()
    chart_03 = (CHARTS_DIR / "03_monthly_alpha_stability.png").resolve().as_uri()

    charts_block = f"""
    <div class="charts-grid">
      <figure>
        <img src="{chart_01}" alt="Cumulative Net P&L" />
        <figcaption>17-Mo OOS Cumulative Net P&amp;L (Jul 2025 – Nov 2026)</figcaption>
      </figure>
      <figure>
        <img src="{chart_02}" alt="Ablation and Sensitivity" />
        <figcaption>NWP Ablation &amp; Degradation Sensitivity</figcaption>
      </figure>
      <figure class="full-span">
        <img src="{chart_03}" alt="Monthly Alpha Stability" />
        <figcaption>Monthly Net P&amp;L Alpha vs. Price-Only Baseline (15/17 Positive Months)</figcaption>
      </figure>
    </div>
    """

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Emir Yasin Kilic — Alberta BESS Quant Research Memo</title>
<style>
  @page {{
    size: letter;
    margin: 0.42in 0.48in;
  }}
  * {{
    box-sizing: border-box;
  }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    font-size: 8.6pt;
    line-height: 1.36;
    color: #14181f;
    margin: 0;
    padding: 0;
    background: #ffffff;
  }}
  h1 {{
    font-size: 13.5pt;
    letter-spacing: 0.4px;
    margin: 0 0 6px 0;
    padding-bottom: 4px;
    border-bottom: 2px solid #0f2942;
    color: #0f2942;
  }}
  h2 {{
    font-size: 10pt;
    margin: 9px 0 4px 0;
    color: #0f2942;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 9.1pt;
    margin: 7px 0 3px 0;
    color: #1e3a5f;
    page-break-after: avoid;
  }}
  p {{
    margin: 0 0 4.5px 0;
  }}
  ul, ol {{
    margin: 2px 0 6px 0;
    padding-left: 16px;
  }}
  li {{
    margin-bottom: 2px;
  }}
  code {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 7.8pt;
    background: #f1f4f8;
    padding: 1px 3px;
    border-radius: 3px;
  }}
  hr {{
    border: none;
    border-top: 1px solid #dde3ea;
    margin: 6px 0;
  }}
  table.data-table {{
    width: 100%;
    border-collapse: collapse;
    margin: 5px 0 7px 0;
    font-size: 7.5pt;
    page-break-inside: avoid;
  }}
  table.data-table th, table.data-table td {{
    border: 1px solid #d5dde6;
    padding: 3px 5px;
    text-align: left;
  }}
  table.data-table th {{
    background: #0f2942;
    color: #ffffff;
    font-weight: 600;
  }}
  table.data-table td.num, table.data-table th:not(:first-child) {{
    text-align: right;
  }}
  table.data-table tr:nth-child(even) td {{
    background: #f8fafc;
  }}
  .page-break {{
    page-break-before: always;
  }}
  .charts-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
    margin-top: 6px;
  }}
  figure {{
    margin: 0;
    border: 1px solid #e2e8f0;
    border-radius: 4px;
    padding: 4px;
    background: #ffffff;
    page-break-inside: avoid;
  }}
  figure.full-span {{
    grid-column: 1 / -1;
  }}
  figure img {{
    width: 100%;
    height: auto;
    display: block;
  }}
  figcaption {{
    font-size: 7.3pt;
    color: #475569;
    margin-top: 3px;
    text-align: center;
  }}
</style>
</head>
<body>
{memo_body}
<div class="page-break"></div>
<h2>Visual Appendix — Out-of-Sample Diagnostics (Jul 2025 – Nov 2026)</h2>
{charts_block}
</body>
</html>
"""


def try_render_pdf(html_path: Path, pdf_path: Path) -> bool:
    chrome_candidates = [
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
        "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
    ]
    for bin_path in chrome_candidates:
        if Path(bin_path).exists():
            cmd = [
                bin_path,
                "--headless",
                "--disable-gpu",
                "--no-sandbox",
                f"--print-to-pdf={pdf_path.resolve()}",
                html_path.resolve().as_uri(),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if pdf_path.exists() and pdf_path.stat().st_size > 0:
                return True

    weasy = shutil.which("weasyprint")
    if weasy:
        res = subprocess.run([weasy, str(html_path), str(pdf_path)], capture_output=True, text=True)
        if pdf_path.exists() and pdf_path.stat().st_size > 0:
            return True

    return False


def main() -> None:
    md_text = MEMO_MD_PATH.read_text(encoding="utf-8")
    body = md_to_html_body(md_text)
    html = build_html(body)

    OUT_HTML_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML_PATH.write_text(html, encoding="utf-8")
    print(f"HTML yazıldı: {OUT_HTML_PATH}")

    if try_render_pdf(OUT_HTML_PATH, OUT_PDF_PATH):
        size_kb = OUT_PDF_PATH.stat().st_size / 1024
        print(f"PDF üretildi: {OUT_PDF_PATH} ({size_kb:.1f} KB)")
    else:
        print(
            "Otomatik headless tarayıcı bulunamadı. "
            f"'{OUT_HTML_PATH}' dosyasını tarayıcıda açıp Cmd+P -> Save as PDF yapabilirsin."
        )


if __name__ == "__main__":
    main()
