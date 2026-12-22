"""Métriques et rapports calculés à partir des verdicts validés."""

import csv
import json
from collections import Counter, defaultdict
from statistics import mean


FIELDS = (
    "montant_chiffres", "montant_lettres", "beneficiaire", "lieu", "date", "compte_rib",
    "titulaire", "numero_cheque", "banque", "mention_cheque", "signature",
)
VERDICTS = ("exact", "equivalent", "erreur", "non_extrait", "non_evaluable")


def summarize(rows):
    counts = Counter(row["verdict"] for row in rows)
    eligible = sum(counts[v] for v in VERDICTS if v != "non_evaluable")
    compliant = counts["exact"] + counts["equivalent"]
    return {**{v: counts[v] for v in VERDICTS}, "evaluables": eligible,
            "conformite_pct": round(100 * compliant / eligible, 2) if eligible else None}


def csv_value(value):
    if value is None:
        return ""
    if isinstance(value, (list, dict)):
        value = json.dumps(value, ensure_ascii=False)
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, delimiter=";")
        writer.writeheader()
        writer.writerows({key: csv_value(row.get(key)) for key in columns} for row in rows)


def md_cell(value):
    if value is None:
        return "—"
    if isinstance(value, (list, dict)):
        value = json.dumps(value, ensure_ascii=False)
    return str(value).replace("\\", "\\\\").replace("|", "\\|").replace("<", "&lt;").replace(
        ">", "&gt;"
    ).replace("\r", "").replace("\n", " ")


def md_table(columns, labels, rows):
    heading = "| " + " | ".join(labels) + " |"
    line = "| " + " | ".join("---" for _ in columns) + " |"
    return [heading, line] + [
        "| " + " | ".join(md_cell(row.get(key)) for key in columns) + " |" for row in rows
    ]


def report(directory, pipeline, records):
    directory.mkdir(parents=True, exist_ok=True)
    details = []
    fields = defaultdict(list)
    images = []
    errors = []
    extraction_times = []
    evaluation_times = []
    metric_keys = (*VERDICTS, "evaluables", "conformite_pct")
    for record in records:
        name = record["image"]
        extraction = record.get("extraction_s")
        evaluation = record.get("evaluation_s")
        if extraction is not None and record.get("extraction_ok"):
            extraction_times.append(extraction)
        if record["statut"] != "ok":
            errors.append({"image": name, "etape": record["etape"], "message": record["message"]})
            summary = {key: None for key in metric_keys}
        else:
            evaluation_times.append(evaluation)
            rows = record["evaluations"]
            details.extend({"image": name, **row} for row in rows)
            for row in rows:
                fields[row["champ"]].append(row)
            summary = summarize(rows)
        images.append({"image": name, "statut": record["statut"], **summary,
                       "extraction_s": extraction, "evaluation_s": evaluation,
                       "etape_erreur": record.get("etape"), "message": record.get("message")})
    by_field = [{"champ": name, **summarize(fields[name])} for name in FIELDS]
    global_report = {
        "pipeline": pipeline, "images_selectionnees": len(records), "images_evaluees": len(records) - len(errors),
        **summarize(details), "temps_moyen_extraction_s": round(mean(extraction_times), 4) if extraction_times else None,
        "temps_moyen_evaluation_s": round(mean(evaluation_times), 4) if evaluation_times else None,
        "erreurs_techniques": errors, "par_champ": by_field, "par_image": images,
    }
    cmc7 = [{"image": row["image"], "verdict": row["verdict_cmc7"]}
            for row in records if "verdict_cmc7" in row]
    if cmc7:
        global_report["cmc7"] = {**summarize(cmc7), "par_image": cmc7}
    (directory / "rapport_global.json").write_text(
        json.dumps(global_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    columns = ("champ", "valeur_reelle", "valeur_predite", "verdict", "observation")
    write_csv(directory / "resultats_par_image.csv", ("image", "statut", *metric_keys, "extraction_s",
              "evaluation_s", "etape_erreur", "message"), images)
    write_csv(directory / "resultats_par_champ.csv", ("champ", *metric_keys), by_field)
    write_csv(directory / "details_evaluation.csv", ("image", *columns), details)
    labels = ("Champ", "Valeur réelle", "Valeur prédite", "Verdict", "Observation")
    summary_labels = ("Champ", "Exacts", "Équivalents", "Erreurs", "Non extraits",
                      "Non évaluables", "Évaluables", "Conformité (%)")
    md = [f"# Évaluation OCR · {pipeline}", "", f"Images évaluées · {len(records) - len(errors)}/{len(records)}",
          f"Conformité globale (%) · {md_cell(global_report['conformite_pct'])}",
          f"Temps moyen d’extraction (s) · {md_cell(global_report['temps_moyen_extraction_s'])}",
          f"Temps moyen d’évaluation (s) · {md_cell(global_report['temps_moyen_evaluation_s'])}", "",
          "## Résultats par champ", "", *md_table(("champ", *metric_keys), summary_labels, by_field)]
    if cmc7:
        cmc7_summary = global_report["cmc7"]
        md += ["", "## CMC7 · Score séparé", "",
               f"Conformité (%) : {md_cell(cmc7_summary['conformite_pct'])} "
               f"({cmc7_summary['exact']}/{cmc7_summary['evaluables']} lignes évaluables).", "",
               *md_table(("image", "verdict"), ("Image", "Verdict"), cmc7)]
    if errors:
        md += ["", "## Erreurs techniques", "", *md_table(
            ("image", "etape", "message"), ("Image", "Étape", "Message"), errors)]
    for record in records:
        if record["statut"] == "ok":
            md += ["", f"## {md_cell(record['image'])}", "",
                   *md_table(columns, labels, record["evaluations"])]
    (directory / "rapport.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return global_report
