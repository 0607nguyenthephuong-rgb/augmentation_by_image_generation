"""Register additional backends here and their display names in config.METHODS."""

from . import acgan, cdcgan, cddpm, flow
from .base import Backend

BACKENDS: dict[str, Backend] = {
    "E9": flow,
    "E12": flow,
    "E14": flow,
    "ACGAN": acgan,
    "CDCGAN": cdcgan,
    "CDDPM": cddpm,
}


def backend(method: str) -> Backend:
    if method not in BACKENDS:
        raise ValueError(f"Unregistered generator {method}.")
    return BACKENDS[method]
