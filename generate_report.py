#!/usr/bin/env python3
"""Génère le PDF Gemma 4 à partir des rapports enregistrés, sans appel API."""

import csv
import os
import tempfile
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib.colors import HexColor, white
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph, Table, TableStyle

from generate_charts import CHART_THRESHOLD, FIELDS, latency_values, load_report


ROOT = Path(__file__).resolve().parent
PIPELINE = "gemma4-only"
FOLDER = ROOT / "reports" / PIPELINE
OUTPUT = FOLDER / "Rapport_Evaluation_Gemma4_Only.pdf"
TITLE = "Évaluation de l'extraction des chèques bancaires — Gemma 4 12B IT"
VERDICTS = (
    ("exact", "Exact"), ("equivalent", "Équivalent"), ("erreur", "Erreur"),
    ("non_extrait", "Non extrait"), ("non_evaluable", "Non évaluable"),
)
INK = HexColor("#172A3D")
MUTED = HexColor("#465C6B")
TEAL = HexColor("#076C60")
GREEN = HexColor("#167044")
RED = HexColor("#A72534")
LIGHT = HexColor("#F1F5F7")
LINE = HexColor("#D7E0E5")
MARGIN, FOOTER = 45, 44


def number(value, digits=0):
    return "—" if value is None else f"{value:,.{digits}f}".replace(",", " ").replace(".", ",")


def pct(value):
    return "—" if value is None else f"{number(value, 2)} %"


def score_color(value):
    return MUTED if value is None else GREEN if value >= CHART_THRESHOLD else RED


def check_csv(filename, rows, key):
    with (FOLDER / filename).open(encoding="utf-8-sig", newline="") as stream:
        data = list(csv.DictReader(stream, delimiter=";"))
    index = {row[key]: row for row in data}
    if len(index) != len(data) or set(index) != {row[key] for row in rows}:
        raise ValueError(f"Périmètre différent du rapport global dans {filename}.")
    for row in rows:
        for column, value in row.items():
            if index[row[key]][column] != ("" if value is None else str(value)):
                raise ValueError(f"Valeur différente du rapport global dans {filename} ({row[key]}, {column}).")


class Report:
    def __init__(self, path):
        self.canvas = Canvas(str(path), pagesize=A4, pageCompression=1)
        self.canvas.setTitle(TITLE)
        self.canvas.setSubject("Résultats de l’évaluation OCR du pipeline gemma4-only")
        self.page = 0

    def start(self, size=A4):
        self.width, self.height = size
        self.content_width = self.width - 2 * MARGIN
        self.canvas.setPageSize(size)
        self.page += 1
        c = self.canvas
        c.setFillColor(TEAL)
        c.rect(MARGIN, self.height - 38, 24, 3, fill=1, stroke=0)
        c.setFont("Helvetica-Bold", 9)
        c.drawString(MARGIN + 34, self.height - 39, "ÉVALUATION OCR")
        c.setFillColor(MUTED)
        c.setFont("Helvetica", 9)
        c.drawRightString(self.width - MARGIN, self.height - 39, PIPELINE)
        self.y = self.height - 63

    def end(self):
        if self.y < FOOTER:
            raise ValueError(f"Le contenu dépasse la zone imprimable à la page {self.page}.")
        c = self.canvas
        c.setStrokeColor(LINE)
        c.line(MARGIN, 35, self.width - MARGIN, 35)
        c.setFillColor(MUTED)
        c.setFont("Helvetica", 8.5)
        c.drawString(MARGIN, 22, "Extraction des chèques bancaires · Gemma 4 12B IT")
        c.drawRightString(self.width - MARGIN, 22, f"{self.page} / 4")
        c.showPage()

    def paragraph(self, text, *, size=10.3, leading=14.2, color=INK, bold=False, gap=9):
        style = ParagraphStyle("text", fontName="Helvetica-Bold" if bold else "Helvetica",
                               fontSize=size, leading=leading, textColor=color)
        paragraph = Paragraph(escape(text), style)
        _, height = paragraph.wrap(self.content_width, self.height)
        paragraph.drawOn(self.canvas, MARGIN, self.y - height)
        self.y -= height + gap

    def heading(self, index, label):
        self.paragraph(f"{index:02}  {label}", size=17, leading=21, bold=True, gap=10)

    def table(self, header, rows, fractions, *, row_height=20, score_column=None, scores=None):
        widths = [self.content_width * fraction for fraction in fractions]
        table = Table([header, *rows], colWidths=widths, rowHeights=[row_height] * (len(rows) + 1))
        style = [
            ("BACKGROUND", (0, 0), (-1, 0), INK),
            ("TEXTCOLOR", (0, 0), (-1, 0), white),
            ("TEXTCOLOR", (0, 1), (-1, -1), INK),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
            ("LEFTPADDING", (0, 0), (-1, -1), 9),
            ("RIGHTPADDING", (0, 0), (-1, -1), 9),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [LIGHT, white]),
            ("LINEBELOW", (0, -1), (-1, -1), 0.6, LINE),
        ]
        if scores is not None:
            for row_index, score in scores.items():
                cell = (score_column, row_index)
                style.extend([("TEXTCOLOR", cell, cell, score_color(score)),
                              ("FONTNAME", cell, cell, "Helvetica-Bold")])
        table.setStyle(TableStyle(style))
        _, height = table.wrap(self.content_width, self.height)
        table.drawOn(self.canvas, MARGIN, self.y - height)
        self.y -= height + 10

    def chart(self, filename, max_height, *, gap=11):
        image = ImageReader(str(FOLDER / "charts" / filename))
        width, height = image.getSize()
        factor = min(self.content_width / width, max_height / height)
        width, height = width * factor, height * factor
        left = MARGIN + (self.content_width - width) / 2
        self.canvas.drawImage(image, left, self.y - height, width=width, height=height)
        self.y -= height + gap


def build(path, data, timings):
    pdf = Report(path)
    pdf.start()
    pdf.paragraph(TITLE, size=26, leading=31, bold=True, gap=18)
    pdf.heading(1, "Présentation de l’expérimentation")
    pdf.paragraph(
        f"Le jeu d’évaluation contient {number(data['images_selectionnees'])} images de chèques bancaires. "
        "Gemma 4 12B IT lit le chèque entier avec un prompt spécialisé pour chacun des neuf champs de texte. "
        "YOLO détermine uniquement les statuts de la signature et de la mention « Chèque »."
    )
    pdf.paragraph(
        f"Les {len(FIELDS)} champs évalués sont " + ", ".join(label[0].lower() + label[1:] for label in FIELDS.values()) + ".",
        gap=7,
    )
    pdf.paragraph(
        "GPT-6.1 Sol compare les valeurs extraites aux annotations. Le taux de conformité est la part des champs "
        f"exacts ou équivalents parmi les champs évaluables. Le seuil est fixé à {CHART_THRESHOLD} %.",
        gap=15,
    )
    pdf.heading(2, "Résultats globaux")
    rows = [
        ("Images évaluées", number(data["images_evaluees"])),
        ("Champs évaluables", number(data["evaluables"])),
        ("Champs exacts", number(data["exact"])),
        ("Champs équivalents", number(data["equivalent"])),
        ("Erreurs", number(data["erreur"])),
        ("Champs non extraits", number(data["non_extrait"])),
        ("Champs non évaluables", number(data["non_evaluable"])),
        ("Conformité globale", pct(data["conformite_pct"])),
    ]
    pdf.table(("Indicateur", "Résultat"), rows, (.73, .27),
              row_height=20, score_column=1, scores={8: data["conformite_pct"]})
    pdf.chart("01_conformite_globale.png", 176)
    pdf.end()

    pdf.start()
    pdf.heading(3, "Performances par champ")
    pdf.chart("02_conformite_par_champ.png", 307, gap=13)
    fields = {row["champ"]: row for row in data["par_champ"]}
    table_rows, colors = [], {}
    for index, (key, label) in enumerate(FIELDS.items(), 1):
        row = fields[key]
        colors[index] = row["conformite_pct"]
        table_rows.append((
            label, number(row["evaluables"]), number(row["exact"]), number(row["equivalent"]),
            number(row["erreur"]), number(row["non_extrait"]), pct(row["conformite_pct"]),
        ))
    pdf.table(("Champ", "Évaluables", "Exacts", "Équiv.", "Erreurs", "Non extr.", "Conformité"),
              table_rows, (.29, .12, .09, .09, .10, .13, .18), row_height=23, score_column=6, scores=colors)
    pdf.paragraph(f"Vert à partir de {CHART_THRESHOLD} %. Rouge en dessous du seuil.", size=9, color=MUTED)
    pdf.end()

    pdf.start(landscape(A4))
    pdf.heading(4, "Performances par image")
    rates = [row["conformite_pct"] for row in data["par_image"] if row["conformite_pct"] is not None]
    passed = sum(rate >= CHART_THRESHOLD for rate in rates)
    below = len(rates) - passed
    unknown = len(data["par_image"]) - len(rates)
    summary = f"{number(passed)} images atteignent le seuil de {CHART_THRESHOLD} % · {number(below)} images en dessous"
    if unknown:
        summary += f" · {number(unknown)} sans taux"
    pdf.paragraph(summary + ".", size=12, leading=16, bold=True, gap=13)
    pdf.chart("03_conformite_par_image.png", 329)
    pdf.paragraph("Chaque barre représente le taux de conformité calculé sur les champs évaluables d’une image.",
                  size=9, color=MUTED)
    pdf.end()

    pdf.start()
    pdf.heading(5, "Répartition des verdicts")
    pdf.chart("04_repartition_verdicts.png", 195, gap=6)
    total = sum(data[key] for key, _ in VERDICTS)
    pdf.table(("Verdict", "Effectif", "Part du total"),
              [(label, number(data[key]), pct(100 * data[key] / total if total else None))
               for key, label in VERDICTS], (.55, .20, .25), row_height=16)
    pdf.paragraph(
        f"Les parts sont calculées sur {number(total)} verdicts, champs non évaluables compris.",
        size=9, color=MUTED, gap=11,
    )
    pdf.heading(6, "Temps de traitement")
    pdf.chart("05_latence.png", 181, gap=5)
    extraction, evaluation = timings
    pdf.table(("Étape", "Moyenne (s)", "Minimum (s)", "Maximum (s)"), [
        (label, number(data[f"temps_moyen_{key}"], 4),
         number(min(values) if values else None, 4), number(max(values) if values else None, 4))
        for label, key, values in (
            ("Extraction", "extraction_s", extraction), ("Évaluation", "evaluation_s", evaluation),
        )
    ], (.37, .21, .21, .21), row_height=18)
    pdf.end()
    pdf.canvas.save()


def main():
    data = load_report(ROOT, PIPELINE)
    check_csv("resultats_par_champ.csv", data["par_champ"], "champ")
    check_csv("resultats_par_image.csv", data["par_image"], "image")
    timings = latency_values(ROOT, PIPELINE, data)
    with tempfile.NamedTemporaryFile(dir=FOLDER, suffix=".pdf", delete=False) as stream:
        temp = Path(stream.name)
    try:
        build(temp, data, timings)
        os.replace(temp, OUTPUT)
    finally:
        temp.unlink(missing_ok=True)
    print(OUTPUT)


if __name__ == "__main__":
    main()
