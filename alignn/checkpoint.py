"""Load model checkpoints without running code stored in them.

``torch.load(weights_only=False)`` unpickles a file in full, so a checkpoint
from someone else can run any code while it loads. ``load_checkpoint`` reads
it with ``weights_only=True`` instead, which only rebuilds tensors and plain
containers. A file that holds other pickled objects, such as the optimizer
and scheduler objects saved in the early ALIGNN training checkpoints, is
loaded in full only when

- its SHA-256 is one of the official legacy checkpoints listed in
  ``alignn/registry/legacy_checkpoints.yml``, or
- the caller passes ``trusted=True``, or the environment variable
  ``ALIGNN_TRUST_CHECKPOINTS`` is set to ``1``, for files the user made.

Otherwise it raises ``UnsafeCheckpointError``.

Before torch 2.6, ``weights_only=True`` still ran code from two kinds of
file: TorchScript archives, which ``torch.load`` handed to
``torch.jit.load``, and files in the old ``.tar`` format (CVE-2025-32434).
``load_checkpoint`` refuses both on every torch version. It also loads every
file from memory, where torch never tries its ``.tar`` loader.
"""

import hashlib
import io
import os
import pickle
from functools import lru_cache

import torch
import yaml

TRUST_ENV = "ALIGNN_TRUST_CHECKPOINTS"
_LEGACY_LIST = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "registry",
    "legacy_checkpoints.yml",
)


class UnsafeCheckpointError(pickle.UnpicklingError):
    """A checkpoint could run code while loading and is not a known file."""


@lru_cache(maxsize=None)
def legacy_checkpoints():
    """Return {SHA-256: name} for the official legacy checkpoints."""
    if not os.path.exists(_LEGACY_LIST):
        return {}
    with open(_LEGACY_LIST) as f:
        data = yaml.safe_load(f) or {}
    return dict(data.get("legacy_checkpoints") or {})


def _trusted_by_env():
    return os.environ.get(TRUST_ENV, "").strip() == "1"


def _is_torchscript(raw):
    """Return True for a TorchScript archive, by torch.load's own test."""
    ser = torch.serialization
    try:
        is_zip = ser._is_zipfile
        zip_reader = ser._open_zipfile_reader
        is_script = ser._is_torchscript_zip
    except AttributeError:
        # Not in this torch version. torch 2.6 and later refuse
        # TorchScript archives under weights_only=True themselves.
        return False
    buf = io.BytesIO(raw)
    if not is_zip(buf):
        return False
    with zip_reader(buf) as zip_file:
        return is_script(zip_file)


def _code_container(raw):
    """Name the file type if torch loads it by running code stored in it."""
    if _is_torchscript(raw):
        return "a TorchScript archive"
    if len(raw) >= 512 and raw[257:262] == b"ustar":
        return "in torch's old .tar format"
    return None


def load_checkpoint(path, map_location=None, trusted=False):
    """Load a checkpoint file safely (see the module docstring).

    Args:
        path: checkpoint file.
        map_location: passed to ``torch.load``.
        trusted: load a file with pickled objects in full. Use only for
            files you made yourself, for example your own training run.

    Returns:
        Whatever the file holds, usually a state_dict or a dict with a
        ``"model"`` state_dict.
    """
    with open(path, "rb") as f:
        raw = f.read()
    kind = _code_container(raw)
    if kind:
        raise UnsafeCheckpointError(
            "{} is {}, which can run code stored in the file while it "
            "loads, so it is refused. Load it with torch directly only if "
            "you trust where it came from.".format(path, kind)
        )
    try:
        # From memory, so torch never tries its old .tar loader.
        return torch.load(
            io.BytesIO(raw), map_location=map_location, weights_only=True
        )
    except pickle.UnpicklingError as err:
        digest = hashlib.sha256(raw).hexdigest()
        if digest in legacy_checkpoints() or trusted or _trusted_by_env():
            # Load the bytes that were hashed, not the file a second time.
            return torch.load(
                io.BytesIO(raw), map_location=map_location, weights_only=False
            )
        raise UnsafeCheckpointError(
            "{} holds pickled Python objects besides tensors, and loading "
            "it in full could run code stored in it. It is not one of the "
            "official ALIGNN checkpoints (SHA-256 {}). If you made this file "
            "yourself, load it with trusted=True or set {}=1. Details: {}"
            .format(path, digest, TRUST_ENV, err)
        ) from None


def plain_state(state):
    """Drop callables from an optimizer or scheduler state_dict.

    Some schedulers keep a bound method in their state_dict (OneCycleLR does
    in torch 2.2), which only a full unpickle can restore. The scheduler made
    before ``load_state_dict`` already has it, so it need not be saved.
    """
    return {k: v for k, v in state.items() if not callable(v)}
