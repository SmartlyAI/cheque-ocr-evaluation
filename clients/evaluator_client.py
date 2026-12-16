"""Client JSON de l'API LiteLLM Smartly."""

import json
import re
import time

import requests

from clients.extraction_client import APIError


def chat(url, api_key, model, content, *, timeout=(10, 180)):
    if not api_key:
        raise APIError("La clé LITELLM_API_KEY est vide.")
    started = time.perf_counter()
    try:
        response = requests.post(
            url,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={"model": model, "messages": [{"role": "user", "content": content}], "stream": False},
            timeout=timeout,
            allow_redirects=False,
        )
    except requests.Timeout:
        raise APIError("LiteLLM : délai dépassé", elapsed=time.perf_counter() - started) from None
    except requests.RequestException:
        raise APIError("LiteLLM : erreur réseau", elapsed=time.perf_counter() - started) from None
    elapsed = time.perf_counter() - started
    if not 200 <= response.status_code < 300:
        raise APIError(f"LiteLLM : HTTP {response.status_code}", elapsed=elapsed)
    try:
        message = response.json()["choices"][0]["message"]["content"]
        if not isinstance(message, str) or not message.strip():
            raise ValueError
    except (ValueError, TypeError, KeyError, IndexError):
        raise APIError("LiteLLM : réponse vide ou structure inattendue", elapsed=elapsed) from None
    return message, elapsed


def evaluate_json(url, api_key, model, prompt, ground_truth, prediction):
    content = (
        prompt
        + "\n\nAnnotations réelles :\n"
        + json.dumps(ground_truth, ensure_ascii=False)
        + "\n\nPrédictions :\n"
        + json.dumps(prediction, ensure_ascii=False)
    )
    raw, elapsed = chat(url, api_key, model, content)
    fence = re.fullmatch(r"\s*\x60\x60\x60(?:json)?\s*(.*?)\s*\x60\x60\x60\s*", raw, re.DOTALL | re.IGNORECASE)
    try:
        return json.loads(fence.group(1) if fence else raw), raw, elapsed
    except ValueError:
        raise APIError("LiteLLM : verdict JSON invalide", raw=raw, elapsed=elapsed) from None
