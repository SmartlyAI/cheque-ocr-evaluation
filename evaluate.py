"""Évalue les réponses OCR d'un pipeline sans modifier les données d'origine."""

import argparse
import hashlib
import json
import os
import re
import tempfile
import unicodedata
from pathlib import Path

from dotenv import load_dotenv

from clients.evaluator_client import chat, evaluate_json
from clients.extraction_client import APIError, extract
from metrics import FIELDS, VERDICTS, report

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = "Smartly-bedrock-global.openai.gpt-6.1-sol"
STATUS_FIELDS = {"signature", "mention_cheque"}
CMC7_SEQUENCE = re.compile(r"(?:[0-9]|S[1-5])(?:\s+(?:[0-9]|S[1-5]))*", re.ASCII | re.IGNORECASE)
CMC7_DIGITS = re.compile(r"[0-9]+")
CMC7_DIGIT_INPUT = re.compile(r"(?:[0-9]+|S[1-5])(?: (?:[0-9]+|S[1-5]))*")
ABSENCE_MESSAGES = {
    "Signature absente.": "signature",
    "Mention « Chèque » absente.": "mention_cheque",
}
ALIASES = {
    "montant chiffres": "montant_chiffres",
    "montant en chiffres": "montant_chiffres",
    "montant lettres": "montant_lettres",
    "montant en lettres": "montant_lettres",
    "lieu emission": "lieu",
    "lieu d emission": "lieu",
    "date emission": "date",
    "date d emission": "date",
    "compte": "compte_rib",
    "rib": "compte_rib",
    "numero compte": "compte_rib",
    "numero de compte": "compte_rib",
    "nom du titulaire": "titulaire",
    "titulaire du compte": "titulaire",
    "numero de cheque": "numero_cheque",
    "banque tiree": "banque",
    "nom de la banque": "banque",
    "mot cheque": "mention_cheque",
    **{field.replace("_", " "): field for field in FIELDS},
}


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8") + b"\n"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(data)
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def load_dataset(root):
    directory = root / "dataset"
    entries = json.loads((directory / "annotations.json").read_text(encoding="utf-8-sig"))
    if not isinstance(entries, list) or not entries:
        raise ValueError("annotations.json doit contenir une liste non vide.")
    dataset = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Entrée d’annotation invalide.")
        name, truth = entry.get("image"), entry.get("ground_truth")
        if (not isinstance(name, str) or not name or name in {".", ".."}
                or "/" in name or "\\" in name or name in dataset):
            raise ValueError("Nom d’image invalide ou annotation en double.")
        if not isinstance(truth, dict) or set(truth) - {"cmc7"} != set(FIELDS) or any(
            value is not None and not isinstance(value, str) for value in truth.values()
        ):
            raise ValueError(f"Annotation invalide pour {name} : 11 champs texte ou null requis.")
        if any(truth[field] not in {None, "present", "absent"} for field in STATUS_FIELDS):
            raise ValueError(f"Statut de signature ou de mention invalide pour {name}.")
        cmc7 = truth.get("cmc7")
        if cmc7 is not None and not (CMC7_DIGITS.fullmatch(cmc7) or CMC7_SEQUENCE.fullmatch(cmc7)):
            raise ValueError(f"Annotation CMC7 invalide pour {name}.")
        dataset[name] = truth
    images = {path.name for path in (directory / "images").iterdir() if path.is_file()}
    if images != set(dataset):
        missing = ", ".join(sorted(set(dataset) - images)) or "aucune"
        extra = ", ".join(sorted(images - set(dataset))) or "aucune"
        raise ValueError(f"Images manquantes : {missing}. Images sans annotation : {extra}.")
    return dict(sorted(
        dataset.items(),
        key=lambda item: tuple(
            (1, int(part)) if part.isdecimal() else (0, part)
            for part in re.split(r"(\d+)", item[0].casefold())
        ),
    ))


def normalized(text):
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    return " ".join(re.findall(r"[a-z0-9]+", "".join(
        char for char in decomposed if not unicodedata.combining(char)
    )))


def harmonize(prediction):
    result = prediction.get("result") if isinstance(prediction, dict) else None
    if not isinstance(result, dict) or not isinstance(result.get("pairs"), list):
        raise APIError("Extraction : structure result.pairs invalide.")
    values = {field: [] for field in FIELDS}
    for pair in result["pairs"]:
        if not isinstance(pair, dict) or not isinstance(pair.get("key"), str):
            raise APIError("Extraction : entrée result.pairs invalide.")
        field = ALIASES.get(normalized(pair["key"]))
        if field is None:
            continue
        value = pair.get("value")
        if value is None or (isinstance(value, str) and not value.strip()):
            continue
        if field in STATUS_FIELDS:
            status = normalized(value) if isinstance(value, str) else ""
            value = {"present": "present", "presente": "present",
                     "absent": "absent", "absente": "absent"}.get(status)
            if value is None:
                continue
        elif not isinstance(value, str) and type(value) not in {int, float}:
            raise APIError(f"Extraction : valeur inattendue pour {field}.")
        if value not in values[field]:
            values[field].append(value)

    anomalies = result.get("anomalies", [])
    if not isinstance(anomalies, list):
        raise APIError("Extraction : structure result.anomalies invalide.")
    for anomaly in anomalies:
        if isinstance(anomaly, dict) and isinstance(anomaly.get("message"), str):
            field = ABSENCE_MESSAGES.get(anomaly["message"])
            if field and "absent" not in values[field]:
                values[field].append("absent")
    for field in STATUS_FIELDS:
        if field in result:
            status = result[field]
            if status is not None and status not in ("present", "absent"):
                raise APIError(f"Extraction : statut inattendu pour {field}.")
            # An explicit null takes priority over legacy pairs and anomalies.
            values[field] = [status]
    return {
        field: found if len(found) > 1 else next(iter(found), None)
        for field, found in values.items()
    }


def validate_verdicts(payload, truth, prediction):
    rows = payload.get("evaluations") if isinstance(payload, dict) else None
    if not isinstance(rows, list) or len(rows) != len(FIELDS):
        raise APIError("LiteLLM : exactement 11 verdicts attendus.")
    validated = {}
    for row in rows:
        field = row.get("champ") if isinstance(row, dict) else None
        if not isinstance(field, str) or field not in FIELDS or field in validated:
            raise APIError("LiteLLM : champ inconnu ou dupliqué.")
        verdict, note = row.get("verdict"), row.get("observation")
        if verdict not in VERDICTS or not isinstance(note, str) or (verdict != "exact" and not note.strip()):
            raise APIError(f"LiteLLM : verdict ou observation invalide pour {field}.")
        if ("valeur_reelle" not in row or row["valeur_reelle"] != truth[field]
                or "valeur_predite" not in row or row["valeur_predite"] != prediction[field]):
            raise APIError(f"LiteLLM : les valeurs fournies ont été modifiées pour {field}.")
        required = "non_evaluable" if truth[field] is None else (
            "non_extrait" if prediction[field] is None else None
        )
        if (required and verdict != required) or (
            required is None and verdict in {"non_extrait", "non_evaluable"}
        ):
            raise APIError(f"LiteLLM : verdict incompatible avec les valeurs de {field}.")
        if field in STATUS_FIELDS and required is None and prediction[field] != truth[field] and verdict != "erreur":
            raise APIError(f"LiteLLM : verdict incompatible avec le statut de {field}.")
        validated[field] = {key: row[key] for key in (
            "champ", "valeur_reelle", "valeur_predite", "verdict", "observation"
        )}
    return [validated[field] for field in FIELDS]


def compare_cmc7(expected, pairs):
    if expected is None:
        return "non_evaluable"
    values = {
        " ".join(str(pair["value"]).upper().split())
        for pair in pairs
        if normalized(pair["key"]) == "cmc7" and pair.get("value") is not None
        and str(pair["value"]).strip()
    }
    if not values:
        return "non_extrait"
    if CMC7_DIGITS.fullmatch(expected):
        digits = {
            "".join(token for token in value.split() if CMC7_DIGITS.fullmatch(token))
            if CMC7_DIGIT_INPUT.fullmatch(value) else None
            for value in values
        }
        return "exact" if digits == {expected} else "erreur"
    return "exact" if values == {" ".join(expected.upper().split())} else "erreur"


def read_cache(path):
    try:
        record = json.loads(path.read_bytes())
        return record if isinstance(record, dict) else None
    except (FileNotFoundError, ValueError):
        return None


def get_prediction(image, path, url, args):
    metadata_path = path.with_suffix(".meta.json")
    image_digest = digest(image.read_bytes())
    identity = {"sha256_image": image_digest, "sha256_url_extraction": digest(url.encode())}
    if args.resume or args.evaluation_only:
        meta = read_cache(metadata_path)
        raw = path.read_bytes() if path.is_file() else None
        if raw is not None and isinstance(meta, dict) and meta.get("sha256_prediction") == digest(raw):
            if all(meta.get(key) == value for key, value in identity.items()) or (
                args.evaluation_only and meta.get("sha256_image") == image_digest
            ):
                return raw, meta.get("extraction_s")
        if args.evaluation_only:
            if raw is not None and not metadata_path.exists():
                return raw, None
            raise APIError("Prédiction enregistrée manquante ou incompatible avec l’image.")
    raw, elapsed = extract(url, image)
    write_atomic(path, raw)
    write_atomic(metadata_path, json_bytes({
        **identity, "sha256_prediction": digest(raw), "extraction_s": elapsed,
    }))
    return raw, elapsed


def evaluate_one(args, name, truth, prompt, extraction_url, evaluator_url, key, model):
    image = ROOT / "dataset" / "images" / name
    prediction_path = ROOT / "results" / "predictions" / args.pipeline / f"{name}.json"
    evaluation_path = ROOT / "results" / "evaluations" / args.pipeline / f"{name}.json"
    record = {"image": name, "extraction_ok": False, "extraction_s": None, "evaluation_s": None}
    stage = "prédiction enregistrée" if args.evaluation_only else "extraction"
    try:
        raw, record["extraction_s"] = get_prediction(image, prediction_path, extraction_url, args)
        record["extraction_ok"] = True
        stage = "normalisation"
        payload = json.loads(raw)
        prediction = harmonize(payload)
        if "cmc7" in truth:
            record["verdict_cmc7"] = compare_cmc7(truth["cmc7"], payload["result"]["pairs"])
        fingerprint = digest(json_bytes([digest(raw), truth, prompt, evaluator_url, model]))
        if args.resume:
            previous = read_cache(evaluation_path)
            if previous and previous.get("statut") == "ok" and previous.get("sha256_evaluation") == fingerprint:
                return previous
        stage = "évaluation LiteLLM"
        payload, model_raw, record["evaluation_s"] = evaluate_json(
            evaluator_url, key, model, prompt, {field: truth[field] for field in FIELDS}, prediction,
        )
        record["reponse_brute_evaluateur"] = model_raw
        record["evaluations"] = validate_verdicts(payload, truth, prediction)
        record.update(statut="ok", sha256_evaluation=fingerprint, modele=model)
    except APIError as error:
        record.update(statut="erreur_technique", etape=stage, message=str(error))
        if stage == "évaluation LiteLLM":
            if error.elapsed is not None:
                record["evaluation_s"] = error.elapsed
            if error.raw is not None:
                record["reponse_brute_evaluateur"] = error.raw
        elif stage == "extraction":
            record["extraction_s"] = error.elapsed
    except (OSError, ValueError):
        record.update(statut="erreur_technique", etape=stage, message="Erreur locale de lecture ou de format.")
    write_atomic(evaluation_path, json_bytes(record))
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="La CMC7 est comparée localement et notée séparément. Pour une annotation "
        "en chiffres seuls, les séparateurs CMC7 sont ignorés, pas les zéros de tête.",
    )
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--image", metavar="NOM")
    selection.add_argument("--limit", type=int, metavar="N")
    selection.add_argument("--all", action="store_true")
    selection.add_argument("--check-dataset", action="store_true")
    selection.add_argument("--check-litellm", action="store_true")
    parser.add_argument("--pipeline", default="yolo-gemma4", metavar="NOM")
    parser.add_argument("--extraction-url", metavar="URL")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--evaluation-only", "--reuse-predictions", action="store_true")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", args.pipeline):
        parser.error("--pipeline doit être un identifiant simple (lettres, chiffres, tirets).")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit doit être supérieur à zéro.")

    load_dotenv(ROOT / ".env")
    model = os.environ.get("LITELLM_MODEL", DEFAULT_MODEL)
    evaluator_url = os.environ.get("LITELLM_API_URL", "")
    api_key = os.environ.get("LITELLM_API_KEY", "").strip()
    if not args.check_dataset and not (evaluator_url and api_key):
        parser.error("Renseigner LITELLM_API_URL et LITELLM_API_KEY dans .env.")
    if args.check_litellm:
        try:
            _, elapsed = chat(evaluator_url, api_key, model, "Réponds uniquement OK.")
        except APIError as error:
            parser.exit(1, f"{error}\n")
        print(f"Connexion LiteLLM vérifiée : {model}, {elapsed:.2f} s.")
        return 0

    try:
        dataset = load_dataset(ROOT)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Dataset invalide : {error}\n")
    if args.check_dataset:
        print(f"Dataset vérifié : {len(dataset)} images et {len(dataset)} annotations correspondantes.")
        return 0
    extraction_url = args.extraction_url or os.environ.get("EXTRACTION_API_URL", "")
    if not extraction_url and not args.evaluation_only:
        parser.error("Renseigner EXTRACTION_API_URL dans .env ou utiliser --extraction-url.")
    if args.image and args.image not in dataset:
        parser.error("Le nom donné à --image est absent du dataset.")

    os.umask(0o077)
    names = [args.image] if args.image else list(dataset)[:args.limit]
    prompt = (ROOT / "prompts" / "evaluation_cheque.txt").read_text(encoding="utf-8")
    records = []
    for index, name in enumerate(names, 1):
        record = evaluate_one(args, name, dataset[name], prompt, extraction_url, evaluator_url, api_key, model)
        records.append(record)
        status = "évalué" if record["statut"] == "ok" else f"{record['etape']} · {record['message']}"
        print(f"[{index}/{len(names)}] {name} · {status}", flush=True)
    report(ROOT / "reports" / args.pipeline, args.pipeline, records)
    return int(any(record["statut"] != "ok" for record in records))


if __name__ == "__main__":
    raise SystemExit(main())
