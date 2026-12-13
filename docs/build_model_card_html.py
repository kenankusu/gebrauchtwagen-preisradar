import html
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
DOCX = ROOT / "docs" / "ModelCard.docx"
OUTPUT = ROOT / "docs" / "ModelCard.html"
AI_ACT = ROOT / "docs" / "EU_AI_Act.md"
NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}


def text_of(element):
    return "".join(node.text or "" for node in element.findall(".//w:t", NS)).strip()


def html_text(value):
    links = []

    def store_link(match):
        token = f"LINKTOKEN{len(links)}"
        links.append(f'<a href="{html.escape(match.group(2))}">{html.escape(match.group(1))}</a>')
        return token

    value = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", store_link, value)
    value = html.escape(value)
    for index, link in enumerate(links):
        value = value.replace(f"LINKTOKEN{index}", link)
    return value.replace("\n", "<br>")


def document_blocks():
    with zipfile.ZipFile(DOCX) as archive:
        root = ET.fromstring(archive.read("word/document.xml"))
    body = root.find("w:body", NS)
    blocks = []
    for child in list(body):
        if child.tag.endswith("}p"):
            value = text_of(child)
            if not value:
                continue
            if value.startswith(tuple(f"{number}  " for number in range(1, 9))) or value in {
                "Quellen", "Ergebnisse nach Subgruppen", "Fehleranalyse"
            }:
                blocks.append(f"<h2>{html_text(value)}</h2>")
            elif value == "Model Card":
                blocks.append(f"<h1>{html_text(value)}</h1>")
            else:
                blocks.append(f"<p>{html_text(value)}</p>")
        elif child.tag.endswith("}tbl"):
            rows = []
            for row in child.findall("./w:tr", NS):
                cells = [text_of(cell) for cell in row.findall("./w:tc", NS)]
                rows.append("<tr>" + "".join(f"<td>{html_text(cell)}</td>" for cell in cells) + "</tr>")
            blocks.append("<table>" + "".join(rows) + "</table>")
    return "\n".join(blocks)


def ai_act_blocks():
    blocks = ["<div class='page-break'></div>", "<h1>EU AI Act: Detailprüfung</h1>"]
    for line in AI_ACT.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("# EU AI Act"):
            continue
        if line.startswith("## "):
            blocks.append(f"<h2>{html_text(line[3:])}</h2>")
        elif line.startswith("|---") or line.startswith("| :"):
            continue
        elif line.startswith("|"):
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            if cells and cells[0] == "Prüfschritt":
                blocks.append("<table><tr>" + "".join(f"<th>{html_text(cell)}</th>" for cell in cells) + "</tr>")
            elif cells and cells[0] == "|":
                continue
            else:
                blocks.append("<tr>" + "".join(f"<td>{html_text(cell)}</td>" for cell in cells) + "</tr>")
        else:
            if line.startswith("- "):
                blocks.append(f"<p class='source'>• {html_text(line[2:])}</p>")
            else:
                blocks.append(f"<p>{html_text(line.replace('**', ''))}</p>")
    if any(block.startswith("<table>") for block in blocks):
        blocks.append("</table>")
    return "\n".join(blocks)


def main():
    body = document_blocks()
    body += """
<div class="page-break"></div>
<h1>Anlage: SHAP-Abbildungen</h1>
<figure><img src="../reports/shap_summary.png"><figcaption>Globale SHAP summary: Merkmalsbeitraege im Testsample.</figcaption></figure>
<figure><img src="../reports/shap_importance_bar.png"><figcaption>Mittlere absolute SHAP-Beitraege auf der Log-Preisskala.</figcaption></figure>
<figure><img src="../reports/shap_x3m_error.png"><figcaption>BMW X3 M: Inserat 4.990 EUR, Modell 50.082,08 EUR, Testzeile 139.</figcaption></figure>
"""
    body += ai_act_blocks()
    page = f"""<!doctype html>
<html lang="de"><head><meta charset="utf-8"><title>Model Card – Gebrauchtwagen-Preisradar</title>
<style>
@page {{ size: A4; margin: 17mm 16mm 18mm; }}
body {{ font: 10pt/1.35 Arial, sans-serif; color: #17243b; }}
h1 {{ font-size: 19pt; color: #174b93; margin: 0 0 12pt; }}
h2 {{ font-size: 13pt; color: #174b93; margin: 16pt 0 6pt; page-break-after: avoid; }}
p {{ margin: 4pt 0 7pt; }}
table {{ width: 100%; border-collapse: collapse; margin: 7pt 0 12pt; font-size: 8.2pt; page-break-inside: auto; }}
tr {{ page-break-inside: avoid; }}
td, th {{ border: 1px solid #aebbd0; padding: 4pt; vertical-align: top; }}
th {{ background: #e8eff8; text-align: left; }}
figure {{ margin: 10pt 0 18pt; page-break-inside: avoid; }}
figure img {{ display: block; max-width: 100%; max-height: 225mm; margin: auto; object-fit: contain; }}
figcaption {{ color: #536176; font-size: 9pt; margin-top: 5pt; }}
.page-break {{ page-break-before: always; }}
.source {{ font-size: 9pt; }}
a {{ color: #174b93; text-decoration: none; }}
</style></head><body>{body}</body></html>"""
    OUTPUT.write_text(page, encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
