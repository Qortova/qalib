"""Encoding shared by the model-file writer and the runtime (docs/model-format.md §1-2).

NumPy only: the runtime imports this module and must not pull in SciPy or scikit-learn.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import re

import numpy as np

FORMAT = "herschel-model"
FORMAT_MAJOR, FORMAT_MINOR = 1, 0
FORMAT_VERSION = f"{FORMAT_MAJOR}.{FORMAT_MINOR}"
PREFIX = b'{"sha256":"'
DIGEST_START, DIGEST_END = len(PREFIX), len(PREFIX) + 64  # bytes 11..74
#: A spectrum (or variable) is constant when its standard deviation is at most this fraction of
#: max(|mean|, 1) (model-format spec §5, decision D-014). Far above rounding error, so runtimes
#: that sum in different orders still agree on which spectra are constant.
CONSTANT_TOL = 1e-10
#: Limits on what a reader accepts (model-format spec §1), the same in every runtime.
MAX_INTEGER = 2**31 - 1
MAX_DEPTH = 64

ERROR_CODES = (
    "MALFORMED",
    "HASH_MISMATCH",
    "UNSUPPORTED_VERSION",
    "UNKNOWN_TYPE",
    "UNKNOWN_MEMBER",
    "SHAPE_MISMATCH",
    "AXIS_MISMATCH",
    "NON_FINITE_INPUT",
    "DEGENERATE_SPECTRUM",
)


class ModelFileError(ValueError):
    """A model file or its input was refused; ``code`` is one of ERROR_CODES (§11)."""

    def __init__(self, code: str, message: str):
        if code not in ERROR_CODES:
            raise AssertionError(f"unknown error code {code}")
        super().__init__(f"{code}: {message}")
        self.code = code


def encode_array(a) -> dict:
    a = np.ascontiguousarray(a, dtype="<f8")
    if not np.all(np.isfinite(a)):
        raise ValueError("Model files cannot hold NaN or infinite values.")
    return {"dtype": "f8", "shape": list(a.shape),
            "data": base64.b64encode(a.tobytes(order="C")).decode("ascii")}


def decode_array(obj, name: str) -> np.ndarray:
    if not isinstance(obj, dict) or set(obj) != {"dtype", "shape", "data"}:
        raise ModelFileError("MALFORMED", f"{name} is not an array object.")
    if obj["dtype"] != "f8":
        raise ModelFileError("MALFORMED", f"{name} has dtype {obj['dtype']!r}; expected 'f8'.")
    shape = obj["shape"]
    if not isinstance(shape, list) or not all(
        isinstance(d, int) and not isinstance(d, bool) and 0 <= d <= MAX_INTEGER
        for d in shape
    ):
        raise ModelFileError("MALFORMED", f"{name} has an invalid shape.")
    if not isinstance(obj["data"], str):
        raise ModelFileError("MALFORMED", f"{name} data is not a string.")
    try:
        raw = base64.b64decode(obj["data"].encode("ascii"), validate=True)
    except (ValueError, UnicodeEncodeError):
        raise ModelFileError("MALFORMED", f"{name} data is not valid base64.") from None
    count = math.prod(shape)
    if len(raw) != 8 * count:
        raise ModelFileError("MALFORMED", f"{name} holds {len(raw)} bytes for shape {shape}.")
    a = np.frombuffer(raw, dtype="<f8").astype(np.float64).reshape(shape)
    if not np.all(np.isfinite(a)):
        raise ModelFileError("MALFORMED", f"{name} contains NaN or infinite values.")
    return a


_HEX = re.compile(rb"[0-9a-f]{64}")


def digest(data: bytes) -> str:
    """SHA-256 of the file with the digest digits replaced by '0' (§2)."""
    zeroed = data[:DIGEST_START] + b"0" * 64 + data[DIGEST_END:]
    return hashlib.sha256(zeroed).hexdigest()


def verify(data: bytes) -> None:
    """Check the fixed prefix and the digest; raise ModelFileError if either fails."""
    if (
        len(data) < DIGEST_END + 1
        or data[:DIGEST_START] != PREFIX
        or not _HEX.fullmatch(data[DIGEST_START:DIGEST_END])
        or data[DIGEST_END : DIGEST_END + 1] != b'"'
    ):
        raise ModelFileError("MALFORMED", 'The file does not start with {"sha256":"<64 hex>".')
    stored = data[DIGEST_START:DIGEST_END].decode("ascii")
    if digest(data) != stored:
        raise ModelFileError("HASH_MISMATCH", "The content does not match its SHA-256 digest.")


def seal(body: dict) -> bytes:
    """Serialise a model file's members (without ``sha256``) and stamp its digest (§2)."""
    text = json.dumps(body, indent=1, ensure_ascii=True, allow_nan=False)
    data = PREFIX + b"0" * 64 + b'",' + text[1:].encode("ascii") + b"\n"
    return data[:DIGEST_START] + digest(data).encode("ascii") + data[DIGEST_END:]
