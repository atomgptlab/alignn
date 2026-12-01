"""Checkpoints load without running code stored in them."""

import torch

import hashlib
import io
import json
import os
import pickle
import tarfile
import tempfile
from typing import Tuple

import pytest

from alignn import checkpoint
from alignn.checkpoint import (
    TRUST_ENV,
    UnsafeCheckpointError,
    load_checkpoint,
    plain_state,
)
from alignn.ff.calculators import AlignnAtomwiseCalculator
from alignn.models.alignn_atomwise_pure import (
    ALIGNNAtomWisePure,
    ALIGNNAtomWisePureConfig,
)

RAN = []


def _record(tag):
    """Stand in for a payload: note that unpickling called it."""
    RAN.append(tag)
    return tag


class _Gadget:
    """An object whose unpickling calls _record."""

    def __reduce__(self):
        """Ask the unpickler to call _record."""
        return (_record, ("gadget ran",))


class _Script(torch.nn.Module):
    """A TorchScript module that prints a marker when it is loaded."""

    def __init__(self):
        """Hold one tensor."""
        super().__init__()
        self.x = torch.zeros(1)

    def forward(self, a):
        """Return the input."""
        return a

    @torch.jit.export
    def __getstate__(self):
        """Save the tensor and the training flag."""
        return (self.x, self.training)

    @torch.jit.export
    def __setstate__(self, state: Tuple[torch.Tensor, bool]):
        """Run on load: print the marker, then restore the state."""
        print("TORCHSCRIPT_MARKER")
        self.x = state[0]
        self.training = state[1]


MODEL_CONFIG = {
    "name": "alignn_atomwise_pure",
    "alignn_layers": 1,
    "gcn_layers": 1,
    "atom_input_features": 92,
    "edge_input_features": 16,
    "triplet_input_features": 8,
    "embedding_features": 16,
    "hidden_features": 16,
    "output_features": 1,
    "calculate_gradient": True,
}
CONFIG = {
    "neighbor_strategy": "pure_torch",
    "cutoff": 4.0,
    "max_neighbors": 12,
    "atom_features": "cgcnn",
    "use_canonize": True,
    "three_body_cutoff": 3.5,
    "model": MODEL_CONFIG,
}


def _state():
    torch.manual_seed(0)
    return ALIGNNAtomWisePure(
        ALIGNNAtomWisePureConfig(**MODEL_CONFIG)
    ).state_dict()


def _save(obj, folder, name="best_model.pt"):
    path = os.path.join(folder, name)
    torch.save(obj, path)
    return path


def test_state_dict_and_model_key_load():
    """Plain state_dicts and {"model": state_dict} files load safely."""
    sd = _state()
    with tempfile.TemporaryDirectory() as d:
        out = load_checkpoint(_save(sd, d))
        assert set(out) == set(sd)
        out = load_checkpoint(_save({"model": sd, "epoch": 3}, d, "c.pt"))
        assert set(out["model"]) == set(sd) and out["epoch"] == 3


def test_object_in_checkpoint_is_refused_and_not_run():
    """An extra pickled object stops the load before it can run."""
    sd = _state()
    sd["_meta"] = _Gadget()
    RAN.clear()
    with tempfile.TemporaryDirectory() as d:
        path = _save(sd, d)
        with pytest.raises(UnsafeCheckpointError):
            load_checkpoint(path)
    assert RAN == []


def test_trusted_files_load_in_full(monkeypatch):
    """trusted=True or the environment variable allow a full load."""
    sd = {"w": torch.zeros(2), "_meta": _Gadget()}
    with tempfile.TemporaryDirectory() as d:
        path = _save(sd, d)
        RAN.clear()
        assert load_checkpoint(path, trusted=True)["_meta"] == "gadget ran"
        assert RAN == ["gadget ran"]
        monkeypatch.setenv(TRUST_ENV, "1")
        RAN.clear()
        load_checkpoint(path)
        assert RAN == ["gadget ran"]


def test_listed_legacy_checkpoint_loads(monkeypatch):
    """A file whose SHA-256 is on the legacy list loads in full."""
    sd = {"w": torch.zeros(2), "_meta": _Gadget()}
    with tempfile.TemporaryDirectory() as d:
        path = _save(sd, d)
        digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
        monkeypatch.setattr(
            checkpoint, "legacy_checkpoints", lambda: {digest: "test"}
        )
        RAN.clear()
        load_checkpoint(path)
        assert RAN == ["gadget ran"]
        # one changed byte and it is no longer the listed file
        with open(path, "ab") as f:
            f.write(b"\0")
        RAN.clear()
        with pytest.raises(UnsafeCheckpointError):
            load_checkpoint(path)
        assert RAN == []


def test_legacy_list_is_well_formed():
    """Every entry of the shipped list is a SHA-256 with a name."""
    for digest, name in checkpoint.legacy_checkpoints().items():
        assert len(digest) == 64 and int(digest, 16) >= 0
        assert isinstance(name, str) and name


def test_calculator_refuses_model_folder_with_object():
    """The calculator does not run an object hidden in best_model.pt."""
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "config.json"), "w") as f:
            json.dump(CONFIG, f)
        sd = _state()
        sd["_meta"] = _Gadget()
        _save(sd, d)
        RAN.clear()
        with pytest.raises(UnsafeCheckpointError):
            AlignnAtomwiseCalculator(path=d, device="cpu")
        assert RAN == []
        # control: the same folder with the clean weights loads
        _save(_state(), d)
        calc = AlignnAtomwiseCalculator(path=d, device="cpu")
        assert calc.model is not None


def test_resume_state_loads_safely_and_resumes():
    """The saved training resume state needs no full unpickle."""
    model = torch.nn.Linear(3, 1)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=1e-3, total_steps=20
    )
    for _ in range(5):
        opt.step()
        sched.step()
    state = {
        "epoch": 5,
        "optimizer": opt.state_dict(),
        "scheduler": plain_state(sched.state_dict()),
    }
    with tempfile.TemporaryDirectory() as d:
        ckpt = load_checkpoint(_save(state, d, "current_state.pt"))
    opt2 = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched2 = torch.optim.lr_scheduler.OneCycleLR(
        opt2, max_lr=1e-3, total_steps=20
    )
    opt2.load_state_dict(ckpt["optimizer"])
    sched2.load_state_dict(ckpt["scheduler"])
    for _ in range(3):
        opt.step()
        sched.step()
        opt2.step()
        sched2.step()
    assert sched2.get_last_lr() == pytest.approx(sched.get_last_lr())


def test_torchscript_file_is_refused_and_not_run(capfd):
    """A TorchScript archive is refused before any of its code runs.

    Before torch 2.6, torch.load(weights_only=True) passed such a file to
    torch.jit.load, which runs code stored in it.
    """
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "best_model.pt")
        torch.jit.save(torch.jit.script(_Script()), path)
        capfd.readouterr()
        with pytest.raises(UnsafeCheckpointError):
            load_checkpoint(path)
        with pytest.raises(UnsafeCheckpointError):
            load_checkpoint(path, trusted=True)
        # control: loading it directly does run the code, exactly once
        torch.jit.load(path)
    assert capfd.readouterr().out.count("TORCHSCRIPT_MARKER") == 1


def test_tar_loader_is_never_used(monkeypatch):
    """Files load from memory, so torch never tries its old .tar loader.

    Before torch 2.6 that loader ran code under weights_only=True
    (CVE-2025-32434).
    """
    real_open = tarfile.open
    opened = []

    def spy(*args, **kwargs):
        opened.append(1)
        return real_open(*args, **kwargs)

    payload = pickle.dumps({"w": 1})
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "best_model.pt")
        with real_open(path, "w", format=tarfile.PAX_FORMAT) as tar:
            for name in ("storages", "tensors", "pickle"):
                info = tarfile.TarInfo(name)
                info.size = len(payload)
                tar.addfile(info, io.BytesIO(payload))
        monkeypatch.setattr(tarfile, "open", spy)
        with pytest.raises(UnsafeCheckpointError):
            load_checkpoint(path)
        assert opened == []
        # control: loading the path directly does try the .tar loader
        with pytest.raises(Exception):
            torch.load(path, weights_only=True)
        assert opened
