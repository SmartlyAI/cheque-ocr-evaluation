import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import requests

import evaluate
from clients.evaluator_client import evaluate_json
from clients.extraction_client import APIError, extract
from metrics import FIELDS, report


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.image = self.root / "dataset" / "images" / "1.webp"
        self.image.parent.mkdir(parents=True)
        self.image.write_bytes(b"image simulee")
        self.truth = dict.fromkeys(FIELDS)
        self.truth.update(lieu="المحمدية", signature="present", mention_cheque="present")
        (self.image.parent.parent / "annotations.json").write_bytes(
            evaluate.json_bytes([{"image": self.image.name, "ground_truth": self.truth}])
        )
        self.prediction = {"format": "json", "result": {
            "pairs": [
                {"key": "lieu", "value": "المحمدية", "confiance": 0.9, "bbox": {}},
                {"key": "CMC7", "value": "1234"},
            ],
            "anomalies": [{"message": "Signature absente.", "confiance": 0.9}],
        }}

    def test_multipart_and_original_response(self):
        raw = b'{"format":"json"}\n'
        response = Mock(status_code=200, content=raw)
        with patch("requests.post", return_value=response) as post:
            self.assertEqual(extract("http://localhost/extract1", self.image)[0], raw)
        self.assertEqual(post.call_args.kwargs["data"], {"doc_type": "cheque", "pays": "maroc"})
        self.assertEqual(post.call_args.kwargs["files"]["file"][0], "1.webp")

    def test_litellm_one_message(self):
        response = Mock(status_code=200)
        response.json.return_value = {"choices": [{"message": {"content": '{"evaluations":[]}'}}]}
        normalized = evaluate.harmonize(self.prediction)
        with patch("requests.post", return_value=response) as post:
            payload, _, _ = evaluate_json("https://localhost", "dummy", evaluate.DEFAULT_MODEL,
                                           "Instructions", self.truth, normalized)
        self.assertEqual(payload, {"evaluations": []})
        post.assert_called_once()
        self.assertEqual(post.call_args.kwargs["headers"]["Authorization"], "Bearer dummy")
        request_body = post.call_args.kwargs["json"]
        self.assertEqual(request_body["model"], evaluate.DEFAULT_MODEL)
        self.assertIs(request_body["stream"], False)
        self.assertEqual(len(request_body["messages"]), 1)
        message = request_body["messages"][0]
        self.assertEqual(message["role"], "user")
        self.assertEqual(json.loads(message["content"].split("Prédictions :\n")[1]), normalized)
        self.assertEqual(normalized["signature"], "absent")
        self.assertIsNone(normalized["mention_cheque"])
        self.assertNotIn("CMC7", message["content"])

    def test_explicit_statuses_take_priority_over_legacy_data(self):
        result = self.prediction["result"]
        result["pairs"].append({"key": "mention_cheque", "value": "present"})
        for field in ("signature", "mention_cheque"):
            for status in ("present", "absent", None):
                with self.subTest(field=field, status=status):
                    normalized = evaluate.harmonize({
                        "result": {**result, field: status},
                    })
                    self.assertIn(field, normalized)
                    self.assertEqual(normalized[field], status)
        normalized = evaluate.harmonize(self.prediction)
        self.assertEqual(normalized["signature"], "absent")
        self.assertEqual(normalized["mention_cheque"], "present")

    def test_timeout_is_technical(self):
        with patch("requests.post", side_effect=requests.Timeout):
            with self.assertRaisesRegex(APIError, "délai dépassé"):
                extract("http://localhost/extract1", self.image)

    def test_cmc7_requires_all_digits_and_symbols(self):
        for expected, values, verdict in (
            ("0 S2 1", ["0  s2  1"], "exact"),
            ("0 S2 1", ["S2 1"], "erreur"),
            ("0 S2 1", ["0 S1 1"], "erreur"),
            ("0 S2 1", ["0 S2 1", "0 S1 1"], "erreur"),
            ("0 S2 1", [], "non_extrait"),
            (None, ["0 S2 1"], "non_evaluable"),
        ):
            with self.subTest(expected=expected, values=values):
                pairs = [{"key": "CMC7", "value": value} for value in values]
                self.assertEqual(evaluate.compare_cmc7(expected, pairs), verdict)

    def test_numeric_cmc7_ignores_only_separators(self):
        for value, verdict in (
            ("0 0 S2 1 S5", "exact"),
            ("001", "exact"),
            ("0 S2 1 S5", "erreur"),
            ("0 0 2 S5", "erreur"),
            ("00 X 1", "erreur"),
        ):
            with self.subTest(value=value):
                self.assertEqual(evaluate.compare_cmc7("001", [{"key": "CMC7", "value": value}]), verdict)

    def test_dataset_resume_and_reports(self):
        self.assertEqual(evaluate.load_dataset(self.root), {self.image.name: self.truth})
        prediction = evaluate.harmonize(self.prediction)
        verdicts = {"lieu": "exact", "signature": "erreur", "mention_cheque": "non_extrait"}
        rows = [{
            "champ": field, "valeur_reelle": self.truth[field], "valeur_predite": prediction[field],
            "verdict": verdicts.get(field, "non_evaluable"), "observation": "Vérification simulée",
        } for field in FIELDS]
        self.prediction["result"]["pairs"][-1]["value"] = "0 S2 1"
        raw_pred = evaluate.json_bytes(self.prediction)
        raw_model = evaluate.json_bytes({"evaluations": rows}).decode()
        args = argparse.Namespace(pipeline="simule", resume=False, evaluation_only=False)
        inputs = (args, self.image.name, {**self.truth, "cmc7": "0 S2 1"}, "Prompt", "http://localhost/extract1",
                  "https://localhost", "dummy", evaluate.DEFAULT_MODEL)
        with (patch.object(evaluate, "ROOT", self.root),
              patch.object(evaluate, "extract", return_value=(raw_pred, 1.1)) as extractor,
              patch.object(evaluate, "evaluate_json", return_value=({"evaluations": rows}, raw_model, 2.2)) as judge):
            record = evaluate.evaluate_one(*inputs)
            self.assertEqual(record["statut"], "ok")
            args.resume = True
            self.assertEqual(evaluate.evaluate_one(*inputs), record)
            args.resume, args.evaluation_only = False, True
            self.assertEqual(evaluate.evaluate_one(*inputs), record)
            self.assertEqual(extractor.call_count, 1)
            self.assertEqual(judge.call_count, 2)
            self.assertEqual(judge.call_args.args[4], self.truth)
        self.assertEqual((self.root / "results/predictions/simule/1.webp.json").read_bytes(), raw_pred)
        output = self.root / "reports/simule"
        summary = report(output, args.pipeline, [record, {
            "image": "other.webp", "statut": "erreur_technique", "etape": "extraction",
            "message": "HTTP 500",
        }])
        self.assertEqual(summary["conformite_pct"], 33.33)
        self.assertEqual(summary["cmc7"]["conformite_pct"], 100.0)
        self.assertEqual(summary["evaluables"], 3)
        self.assertEqual(summary["non_evaluable"], 8)
        self.assertEqual(len(summary["erreurs_techniques"]), 1)
        self.assertEqual(len(list(output.iterdir())), 5)
        rows[1]["champ"] = rows[0]["champ"]
        with self.assertRaisesRegex(APIError, "dupliqué"):
            evaluate.validate_verdicts({"evaluations": rows}, self.truth, prediction)


if __name__ == "__main__":
    unittest.main()
