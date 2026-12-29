"""Recalculer le montant en chiffres en conservant les autres verdicts du rapport."""

import argparse
from copy import deepcopy
from decimal import Decimal
import json
from pathlib import Path
import re
import unicodedata

from evaluate import ROOT, digest, get_prediction, harmonize, json_bytes, load_dataset, write_atomic
from clients.extraction_client import APIError
from metrics import report, summarize

FIELD = "montant_chiffres"
CURRENCY = re.compile(r"(?:dirhams?|dhs?|mad|درهم|دراهم|euros?|eur|€)$", re.IGNORECASE)


def numeric_amount(value):
    if not isinstance(value, (str, int, float)):
        return None
    text = unicodedata.normalize("NFKC", str(value)).strip().strip("#").strip()
    text = CURRENCY.sub("", text).strip()
    if text.startswith("-") and text.endswith("-"):
        text = text[1:-1].strip()
    text = "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in text)
    text = text.replace("٫", ",").replace("٬", " ")
    text = re.sub(r"\s+", " ", text)
    match = re.fullmatch(
        r"(?P<whole>\d+|\d{1,3}(?: \d{3})+|\d{1,3}(?:\.\d{3})+|\d{1,3}(?:,\d{3})+)"
        r"(?:(?P<sep>[.,])(?P<cents>\d{1,2}))?", text
    )
    if not match:
        return None
    whole, separator, cents = match.group("whole", "sep", "cents")
    if separator and separator in whole:
        return None
    return Decimal(re.sub(r"[ .,]", "", whole) + ("." + cents if cents else ""))


def evaluate_amount(expected, actual):
    if expected is None:
        verdict, note = "non_evaluable", "Montant de référence absent."
    elif actual is None:
        verdict, note = "non_extrait", "Montant en chiffres absent de la réponse."
    elif isinstance(actual, (str, int, float)) and str(actual).strip() == expected.strip():
        verdict, note = "exact", ""
    elif numeric_amount(expected) is not None and numeric_amount(actual) == numeric_amount(expected):
        verdict, note = "equivalent", "Même montant numérique, présentation différente."
    else:
        verdict, note = "erreur", "Montant numérique différent ou illisible."
    return dict(champ=FIELD, valeur_reelle=expected, valeur_predite=actual,
                verdict=verdict, observation=note)


def read_baseline(source):
    directory = ROOT / "reports" / source
    summary = json.loads((directory / "rapport_global.json").read_bytes())
    records = []
    for image in summary["par_image"]:
        path = ROOT / "results" / "evaluations" / source / f"{image['image']}.json"
        record = json.loads(path.read_bytes())
        if record["statut"] != image["statut"]:
            raise ValueError(f"Les résultats enregistrés de {image['image']} diffèrent du rapport.")
        records.append(record)
    rows = [row for record in records if record["statut"] == "ok" for row in record["evaluations"]]
    for field in summary["par_champ"]:
        counts = summarize(row for row in rows if row["champ"] == field["champ"])
        if any(field[key] != value for key, value in counts.items()):
            raise ValueError(f"Les résultats enregistrés du champ {field['champ']} diffèrent du rapport.")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="gemma-only-v10-yolo")
    parser.add_argument("--pipeline", required=True)
    parser.add_argument("--extraction-url", default="http://127.0.0.1:5000/extract1")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.evaluation_only = False
    for name in (args.source, args.pipeline):
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", name):
            parser.error("Utiliser des noms de rapports simples.")
    if args.source == args.pipeline:
        parser.error("Choisir un nouveau nom de rapport.")
    output = ROOT / "reports" / args.pipeline
    marker = output / "reevaluation_montant.json"
    if output.exists() and not (args.resume and marker.is_file()):
        parser.error("Ce rapport existe déjà. Choisir un autre nom ou utiliser --resume pour reprendre ce test.")
    dataset = load_dataset(ROOT)
    records = read_baseline(args.source)
    eligible = [record for record in records if record["statut"] == "ok"]
    provenance = {
        "rapport_source": args.source,
        "empreinte_rapport_source": digest((ROOT / "reports" / args.source / "rapport_global.json").read_bytes()),
        "empreinte_url": digest(args.extraction_url.encode()),
    }
    if marker.exists():
        previous = json.loads(marker.read_bytes())
        if any(previous.get(key) != value for key, value in provenance.items()):
            parser.error("La référence ou l’URL a changé. Choisir un nouveau nom de rapport.")
    write_atomic(marker, json_bytes({**provenance, "statut": "en_cours"}))

    diagnostics = []
    for index, record in enumerate(eligible, 1):
        name = record["image"]
        expected = dataset[name][FIELD]
        previous = next(row for row in record["evaluations"] if row["champ"] == FIELD)
        if previous["valeur_reelle"] != expected:
            raise ValueError(f"L’annotation de {name} a changé depuis le rapport de référence.")
        path = ROOT / "results" / "predictions" / args.pipeline / f"{name}.json"
        try:
            raw, elapsed = get_prediction(ROOT / "dataset" / "images" / name, path, args.extraction_url, args)
            row = evaluate_amount(expected, harmonize(json.loads(raw))[FIELD])
        except (APIError, ValueError) as exc:
            diagnostics.append(dict(image=name, erreur_technique=str(exc)))
            print(f"[{index}/{len(eligible)}] {name} · résultat du rapport source conservé · {exc}", flush=True)
            continue
        diagnostics.append(dict(image=name, extraction_s=elapsed, ancien=deepcopy(previous), nouveau=row))
        record["evaluations"] = [row if item["champ"] == FIELD else item for item in record["evaluations"]]
        print(f"[{index}/{len(eligible)}] {name} · {previous['verdict']} → {row['verdict']}", flush=True)

    combined = report(output, args.pipeline, records)
    scored = [row for row in diagnostics if "nouveau" in row]
    meta = {
        **provenance,
        "statut": "termine" if len(scored) == len(eligible) else "partiel",
        "montants_retestes": len(scored),
        "montants_cibles": len(eligible),
        "score_montant_avant_meme_perimetre": summarize(row["ancien"] for row in scored),
        "score_montant_apres_meme_perimetre": summarize(row["nouveau"] for row in scored),
        "images": diagnostics,
    }
    write_atomic(marker, json_bytes(meta))
    md = output / "rapport.md"
    text = md.read_text(encoding="utf-8")
    opening, body = text.split("\n", 1)
    note = (
        f"\nRapport dérivé de `{args.source}`. "
        f"Montant en chiffres réévalué pour {len(scored)}/{len(eligible)} images du rapport source. "
        "Les autres verdicts et les temps du rapport source ont été repris. "
        "En cas de nouvel échec technique, le verdict de référence a été conservé.\n"
    )
    md.write_text(opening + "\n" + note + body, encoding="utf-8")
    print(f"Rapport · {output} · score composite {combined['conformite_pct']} %", flush=True)
    return int(len(scored) != len(eligible))


if __name__ == "__main__":
    raise SystemExit(main())
