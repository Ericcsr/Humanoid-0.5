"""Extracts the tracker policy from the full SuperMimic training checkpoint: python -m tools.export_policy CHECKPOINT.pt"""

import os
import pathlib
import sys

import torch

from g1.tracker import CKPT

if __name__ == "__main__":
    with torch.serialization.safe_globals([pathlib.PosixPath]):
        ck = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
    os.makedirs(os.path.dirname(CKPT), exist_ok=True)
    torch.save({"config": {"policy": ck["config"]["policy"]}, "policy": ck["policy"]}, CKPT)
    print("wrote", CKPT)
