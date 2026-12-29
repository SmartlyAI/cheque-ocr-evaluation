# Évaluation OCR de chèques

Ce dépôt compare les champs extraits par une API OCR aux annotations d'un jeu de chèques. Un évaluateur LiteLLM applique les règles décrites dans le [prompt d'évaluation](prompts/evaluation_cheque.txt). Le score OCR compte les verdicts `exact` et `equivalent` parmi les champs évaluables. La ligne CMC7 est comparée localement et son score est présenté séparément.

## Installation

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Le jeu de données n'est pas fourni dans Git. Place les images dans `dataset/images/` et les annotations dans `dataset/annotations.json`, puis vérifie leur correspondance :

```bash
.venv/bin/python evaluate.py --check-dataset
```

Pour une évaluation complète, crée un fichier `.env` à la racine avec l'URL de l'API d'extraction et les accès à LiteLLM. Ne versionne pas ce fichier.

```dotenv
EXTRACTION_API_URL=http://127.0.0.1:5000/extract1
LITELLM_API_URL=https://litellm.example.com/v1/chat/completions
LITELLM_API_KEY=
```

## Lancer une évaluation

```bash
.venv/bin/python -u evaluate.py --all --pipeline mon-pipeline
```

Pour tester un seul chèque, remplace `--all` par `--image 3.jpg` et utilise un nom de pipeline distinct. Pour reprendre une évaluation interrompue, relance la commande avec le même nom et `--resume`.

Les réponses brutes sont enregistrées dans `results/predictions/<pipeline>/`, les verdicts par chèque dans `results/evaluations/<pipeline>/`, et les rapports Markdown et JSON dans `reports/<pipeline>/`.

## Générer et ouvrir les graphiques

```bash
.venv/bin/python -m pip install matplotlib
.venv/bin/python generate_charts.py --pipeline mon-pipeline
```

Les PNG sont créés dans `reports/mon-pipeline/charts/`. Pour les ouvrir dans une nouvelle fenêtre, depuis un terminal intégré de VS Code connecté au dépôt :

```bash
code -n reports/mon-pipeline/charts/
```
