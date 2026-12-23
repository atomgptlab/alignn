"""Write alignn/registry/legacy_checkpoints.yml from the model registry.

Downloads each registry zip, tries ``torch.load(weights_only=True)`` on
every ``.pt`` file inside, and lists the SHA-256 of the files that need a
full unpickle (the early training checkpoints that also hold the optimizer
and scheduler objects). ``alignn.checkpoint.load_checkpoint`` loads those
files in full only when their hash is on this list.

Usage:
    python make_legacy_checkpoint_list.py                 # whole registry
    python make_legacy_checkpoint_list.py --only NAME ... # some entries
    python make_legacy_checkpoint_list.py --merge         # keep old entries
"""

import argparse
import hashlib
import io
import os
import pickle
import tempfile
import time
import zipfile

import requests
import torch
import yaml

from alignn.registry import REGISTRY_DIR, REGISTRY_FILES, _load

OUT = os.path.join(REGISTRY_DIR, "legacy_checkpoints.yml")
HEADER = """\
# SHA-256 of the official ALIGNN checkpoints that cannot be read with
# torch.load(weights_only=True): early training checkpoints that also hold
# optimizer and scheduler objects. alignn.checkpoint.load_checkpoint loads a
# file in full only when its hash is listed here. Written by
# alignn/scripts/make_legacy_checkpoint_list.py. Each value names the
# registry entry and the file inside its zip.
"""


def registry_urls():
    """Return {url: [registry names]} for every model zip in the registry."""
    out = {}

    def walk(node):
        if not isinstance(node, dict):
            return
        for key, val in node.items():
            url = val if isinstance(val, str) else (
                val.get("url") if isinstance(val, dict) else None)
            if isinstance(url, str) and url.startswith("https://"):
                out.setdefault(url, []).append(key)
            elif isinstance(val, dict):
                walk(val)

    for fname in REGISTRY_FILES:
        walk(_load(fname))
    return out


def download(url, dest, tries=6):
    """Download url to dest, retrying on rate limits and dropped reads."""
    for i in range(tries):
        try:
            r = requests.get(url, stream=True, timeout=600)
            if r.status_code == 429:
                raise requests.exceptions.RetryError("429")
            r.raise_for_status()
            with open(dest, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
            return
        except requests.exceptions.RequestException as err:
            print("retry", i + 1, "after", type(err).__name__, flush=True)
            time.sleep(10 * (i + 1))
    raise RuntimeError("download failed: " + url)


def write(path, listed):
    """Write the list (after every entry, so a crash keeps the work)."""
    with open(path, "w") as f:
        f.write(HEADER)
        yaml.safe_dump({"legacy_checkpoints": dict(sorted(listed.items()))},
                       f, sort_keys=True, width=200)


def needs_full_load(raw):
    """True when torch's safe loader refuses the checkpoint bytes."""
    try:
        torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        return False
    except pickle.UnpicklingError:
        return True


def main():
    """CLI entry."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--only", nargs="*", default=None,
                   help="registry names to check (default: all)")
    p.add_argument("--merge", action="store_true",
                   help="keep the entries already in the list")
    p.add_argument("--out", default=OUT)
    args = p.parse_args()

    listed = {}
    if args.merge and os.path.exists(args.out):
        listed = (yaml.safe_load(open(args.out)) or {}).get(
            "legacy_checkpoints") or {}
    urls = registry_urls()
    if args.only:
        urls = {u: n for u, n in urls.items() if set(n) & set(args.only)}
    for k, (url, names) in enumerate(sorted(urls.items())):
        with tempfile.TemporaryDirectory() as d:
            zpath = os.path.join(d, "m.zip")
            download(url, zpath)
            with zipfile.ZipFile(zpath) as z:
                for member in z.namelist():
                    if not member.endswith(".pt") or "__MACOSX" in member:
                        continue
                    raw = z.read(member)
                    if needs_full_load(raw):
                        digest = hashlib.sha256(raw).hexdigest()
                        listed[digest] = "%s: %s" % (names[0], member)
                        print("listed", names[0], member, digest[:12],
                              flush=True)
        write(args.out, listed)
        print("[%d/%d] checked %s" % (k + 1, len(urls), names[0]),
              flush=True)
    write(args.out, listed)
    print("wrote", len(listed), "entries to", args.out)


if __name__ == "__main__":
    main()
