#!/usr/bin/env python3
"""Graphiques OCR à partir des JSON d'évaluation existants. Aucun appel API."""
import argparse
import json
import os
import re
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Fonctionne sur un serveur SSH sans écran.
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from metrics import FIELDS as FIELD_IDS, VERDICTS, summarize

FIELDS = {
    "montant_chiffres": "Montant en chiffres",
    "montant_lettres": "Montant en lettres",
    "beneficiaire": "Bénéficiaire",
    "lieu": "Lieu",
    "date": "Date",
    "compte_rib": "Compte / RIB",
    "titulaire": "Titulaire",
    "numero_cheque": "N° de chèque",
    "banque": "Banque",
    "mention_cheque": "Mention Chèque",
    "signature": "Signature",
}
LABELS = ("Exacts", "Équivalents", "Erreurs", "Non extraits", "Non évaluables")
COLORS = ("#16834A", "#357ABD", "#C92F3B", "#DD921E", "#9CA3AF")
GREEN, RED, GREY = COLORS[0], COLORS[2], COLORS[-1]
CHART_THRESHOLD = 95

def natural_key(name):
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", name)]

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_report(root, pipeline):
    report = read_json(root / "reports" / pipeline / "rapport_global.json")
    if report["pipeline"] != pipeline or {row["champ"] for row in report["par_champ"]} != set(FIELD_IDS):
        raise ValueError(f"Rapport incompatible avec le pipeline ou les champs OCR : {pipeline}.")
    return report


def read_record(root, pipeline, image):
    if Path(image).name != image or image in {".", ".."}:
        raise ValueError(f"Nom d’image invalide dans le rapport : {image!r}.")
    raw = read_json(root / "results" / "evaluations" / pipeline / f"{image}.json")
    if raw["image"] != image:
        raise ValueError(f"Image incohérente dans l’évaluation de {image}.")
    return raw


def comparison_records(root, pipeline, report):
    records = {}
    for image_row in report["par_image"]:
        if image_row["statut"] != "ok":
            continue
        image = image_row["image"]
        raw = read_record(root, pipeline, image)
        rows = raw["evaluations"]
        if (raw["statut"] != "ok" or len(rows) != len(FIELD_IDS)
                or {row["champ"] for row in rows} != set(FIELD_IDS)
                or any(row["verdict"] not in VERDICTS for row in rows)
                or any(value != image_row[key] for key, value in summarize(rows).items())):
            raise ValueError(f"Le rapport et l’évaluation de {image} ne correspondent pas ({pipeline}).")
        records[image] = {row["champ"]: row for row in rows}
    return records


def latency_values(root, pipeline, report):
    extraction_times, evaluation_times = [], []
    for row in report["par_image"]:
        if row["statut"] == "ok":
            evaluation_times.append(row["evaluation_s"])
            if row["extraction_s"] is not None:
                extraction_times.append(row["extraction_s"])
        elif row["extraction_s"] is not None:
            # A successful extraction can be followed by a failed evaluation.
            raw = read_record(root, pipeline, row["image"])
            if (raw["statut"] != row["statut"] or raw["extraction_s"] != row["extraction_s"]
                    or raw.get("etape") != row["etape_erreur"]):
                raise ValueError(f"Trace de latence incompatible avec le rapport : {row['image']}.")
            if raw["extraction_ok"]:
                extraction_times.append(row["extraction_s"])

    for key, values in (("extraction_s", extraction_times), ("evaluation_s", evaluation_times)):
        mean = round(statistics.mean(values), 4) if values else None
        if mean != report[f"temps_moyen_{key}"]:
            raise ValueError(f"La moyenne de {key} ne correspond pas au rapport de {pipeline}.")
    return extraction_times, evaluation_times


def percentage(value):
    return "N. évaluable" if value is None else f"{value:.2f} %".replace(".", ",")

def color(value, threshold):
    return GREY if value is None else GREEN if value >= threshold else RED

def setup():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelcolor": "#374151", "text.color": "#172533",
        "axes.titlesize": 14, "axes.titleweight": "bold",
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })

def save(fig, out, name):
    path = out / (name + ".png")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("Créé :", path)

def threshold_label(threshold):
    return f"Seuil {threshold:g} %"

def global_chart(out, pipeline, report, threshold):
    value = report["conformite_pct"]
    n = report["evaluables"]
    compliant = report["exact"] + report["equivalent"]
    evaluated, selected = report["images_evaluees"], report["images_selectionnees"]
    fig, ax = plt.subplots(figsize=(9, 2.9), layout="constrained")
    ax.barh([0], [100], color="#E8EDF1", height=.48)
    ax.barh([0], [value or 0], color=color(value, threshold), height=.48)
    ax.axvline(threshold, linestyle="--", color="#263747", linewidth=1.7, label=threshold_label(threshold))
    ax.set_xlim(0, 100)
    ax.set_yticks([])
    ax.set_ylim(-.45, .65)
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100))
    ax.set_title(f"Conformité globale — {pipeline}", loc="left")
    ax.set_xlabel(f"{compliant}/{n} champs conformes • {evaluated}/{selected} images évaluées")
    ax.text((value or 0)/2 if (value or 0)>20 else 25, 0, percentage(value),
            va="center", ha="center", color="white" if (value or 0)>20 else "#172533",
            fontsize=17, weight="bold")
    ax.legend(loc="upper right", frameon=False)
    save(fig, out, "01_conformite_globale")

def field_chart(out, pipeline, report, threshold):
    fields = {row["champ"]: row for row in report["par_champ"]}
    vals = [fields[field]["conformite_pct"] for field in FIELDS]
    ns = [fields[field]["evaluables"] for field in FIELDS]
    fig, ax = plt.subplots(figsize=(11, 6.6), layout="constrained")
    ax.barh(range(len(vals)), [v or 0 for v in vals], color=[color(v, threshold) for v in vals], height=.65)
    for i, (v, n) in enumerate(zip(vals, ns)):
        ax.text((v or 0)+1, i, f"{percentage(v)}  (n={n})", va="center", fontsize=9)
    ax.set_yticks(range(len(vals)), list(FIELDS.values()))
    ax.invert_yaxis()
    ax.set_xlim(0, 123)
    ax.set_xticks(range(0, 101, 20))
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100))
    ax.axvline(threshold, color="#263747", linestyle="--", linewidth=1.6, label=threshold_label(threshold))
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=.18)
    ax.set_title(f"Conformité par champ — {pipeline}", loc="left")
    ax.legend(loc="lower right", frameon=False)
    save(fig, out, "02_conformite_par_champ")

def image_chart(out, pipeline, report, threshold):
    rows = {row["image"]: row for row in report["par_image"]}
    names = sorted(rows, key=natural_key)
    vals = [rows[name]["conformite_pct"] for name in names]
    fig, ax = plt.subplots(figsize=(max(9, len(names)*.30), 6), layout="constrained")
    ax.bar(range(len(names)), [v or 0 for v in vals], color=[color(v, threshold) for v in vals])
    ax.axhline(threshold, color="#263747", linestyle="--", linewidth=1.5, label=threshold_label(threshold))
    for i, (name, value) in enumerate(zip(names, vals)):
        label = "Erreur technique" if rows[name]["statut"] != "ok" else percentage(value)
        ax.text(i, (value or 0) + 1, label, va="bottom", ha="center", rotation=90, fontsize=7)
    ax.set_ylim(0, 120)
    ax.set_yticks(range(0, 101, 20))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
    ax.set_xticks(range(len(names)), names, rotation=65, ha="right", fontsize=8)
    ax.set_axisbelow(True); ax.grid(axis="y", alpha=.18)
    above = sum(v is not None and v >= threshold for v in vals)
    ax.set_title(f"Conformité par image — {pipeline}", loc="left")
    evaluated, selected = report["images_evaluees"], report["images_selectionnees"]
    ax.set_xlabel(f"{above} images atteignent le seuil • {evaluated}/{selected} images évaluées")
    ax.legend(loc="lower right", frameon=False)
    save(fig, out, "03_conformite_par_image")

def verdict_chart(out, pipeline, report):
    fig, ax = plt.subplots(figsize=(9, 5.4), layout="constrained")
    vals = [report[v] for v in VERDICTS]
    bars = ax.bar(LABELS, vals, color=COLORS, width=.67)
    ax.bar_label(bars, padding=4, fontsize=11, weight="bold")
    ax.set_ylim(0, max(1,max(vals))*1.17)
    ax.set_ylabel("Nombre de champs")
    ax.set_title(f"Répartition des verdicts — {pipeline}", loc="left")
    ax.set_axisbelow(True); ax.grid(axis="y", alpha=.18)
    save(fig, out, "04_repartition_verdicts")

def latency_chart(out, pipeline, report, timings):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), layout="constrained")
    for ax, key, label, fill, values in zip(
        axes, ("extraction_s", "evaluation_s"), ("Extraction", "Évaluation"), ("#357ABD", GREEN), timings
    ):
        ax.set_title(label)
        if not values:
            ax.text(.5,.5,"Aucune durée disponible", transform=ax.transAxes, ha="center")
            continue
        ax.hist(values, bins=min(12, max(4, round(len(values)**.5))), color=fill, edgecolor="white")
        mean = report[f"temps_moyen_{key}"]
        label = f"Moyenne : {mean:.4f} s".replace(".", ",")
        ax.axvline(mean, linestyle="--", color="#263747", label=label)
        ax.set_xlabel("Durée (s)"); ax.set_ylabel("Nombre d'images")
        ax.legend(frameon=False)
    fig.suptitle(f"Temps de traitement — {pipeline}", fontweight="bold")
    save(fig, out, "05_latence")

def comparison_chart(out, records, other, name, other_name, threshold):
    common = sorted(records.keys() & other.keys(), key=natural_key)
    a, b = {f:[] for f in FIELDS}, {f:[] for f in FIELDS}
    for image in common:
        left, right = records[image], other[image]
        for field in FIELDS:
            x, y = left[field], right[field]
            # Comparer exactement le même périmètre annoté et évaluable.
            if x["valeur_reelle"] is not None and x["valeur_reelle"] == y["valeur_reelle"]:
                a[field].append(x)
                b[field].append(y)
    if not any(a.values()):
        raise SystemExit("Aucun champ comparable sur les images communes.")
    vals_a = [summarize(a[f])["conformite_pct"] for f in FIELDS]
    vals_b = [summarize(b[f])["conformite_pct"] for f in FIELDS]
    fig, ax = plt.subplots(figsize=(12, 7.4),layout="constrained")
    for i, (x, y) in enumerate(zip(vals_a, vals_b)):
        for val, offset, hatch in ((x, -.18, ""), (y, .18, "//")):
            ax.barh(i + offset, val or 0, height=.32, color=color(val, threshold),
                    edgecolor="#263747", linewidth=.7, hatch=hatch)
            ax.text((val or 0)+.8, i+offset, percentage(val), va="center", fontsize=8)
    ax.set_yticks(range(len(FIELDS)),[f"{label} (n={len(a[f])})" for f,label in FIELDS.items()])
    ax.invert_yaxis(); ax.set_xlim(0,116); ax.set_xticks(range(0,101,20))
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100))
    line = ax.axvline(threshold, color="#263747", linestyle="--", linewidth=1.5,
                      label=threshold_label(threshold))
    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(facecolor="white", edgecolor="#263747", label=name),
        Patch(facecolor="white", edgecolor="#263747", hatch="//", label=other_name),
        Patch(facecolor=GREEN, label="Seuil atteint"), Patch(facecolor=RED, label="Sous le seuil"),
        line,
    ], frameon=False, loc="upper center", bbox_to_anchor=(.5, -.10), ncol=5)
    ax.set_axisbelow(True); ax.grid(axis="x",alpha=.18)
    ax.set_title(f"Comparaison — {len(common)} images communes | {threshold_label(threshold)}",loc="left")
    save(fig,out,"06_comparaison_pipelines")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipeline", default="gemma4-only")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--compare", help="Nom de l'autre pipeline à comparer sur les mêmes annotations.")
    args = parser.parse_args()
    for name in [args.pipeline, args.compare]:
        if name is not None and not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
            parser.error("Nom de pipeline invalide.")
        if name in (".", ".."):
            parser.error("Nom de pipeline invalide.")
    try:
        report = load_report(args.root, args.pipeline)
        timings = latency_values(args.root, args.pipeline, report)
        if args.compare:
            other_report = load_report(args.root, args.compare)
            records = comparison_records(args.root, args.pipeline, report)
            other = comparison_records(args.root, args.compare, other_report)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Rapports ou évaluations incompatibles : {exc}\n")

    os.umask(0o077)
    setup()
    out = args.root / "reports" / args.pipeline / "charts"
    out.mkdir(parents=True, exist_ok=True)
    global_chart(out, args.pipeline, report, CHART_THRESHOLD)
    field_chart(out, args.pipeline, report, CHART_THRESHOLD)
    image_chart(out, args.pipeline, report, CHART_THRESHOLD)
    verdict_chart(out, args.pipeline, report)
    latency_chart(out, args.pipeline, report, timings)
    if args.compare:
        comparison_chart(out, records, other, args.pipeline, args.compare, CHART_THRESHOLD)


if __name__ == "__main__":
    main()
