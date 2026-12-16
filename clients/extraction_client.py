"""Client multipart de l'API d'extraction."""

import mimetypes
import time

import requests


class APIError(Exception):
    def __init__(self, message, *, raw=None, elapsed=None):
        super().__init__(message)
        self.raw = raw
        self.elapsed = elapsed


def extract(url, image, *, timeout=(10, 240)):
    mime = mimetypes.guess_type(image.name)[0] or "application/octet-stream"
    started = time.perf_counter()
    try:
        with image.open("rb") as stream:
            response = requests.post(
                url,
                data={"doc_type": "cheque", "pays": "maroc"},
                files={"file": (image.name, stream, mime)},
                timeout=timeout,
                allow_redirects=False,
            )
    except requests.Timeout:
        raise APIError("Extraction : délai dépassé", elapsed=time.perf_counter() - started) from None
    except requests.RequestException:
        raise APIError("Extraction : erreur réseau", elapsed=time.perf_counter() - started) from None
    elapsed = time.perf_counter() - started
    if not 200 <= response.status_code < 300:
        raise APIError(f"Extraction : HTTP {response.status_code}", elapsed=elapsed)
    # Évite toute réécriture des octets renvoyés par l'API.
    try:
        response.json()
    except ValueError:
        raise APIError("Extraction : réponse JSON invalide", elapsed=elapsed) from None
    return response.content, elapsed
