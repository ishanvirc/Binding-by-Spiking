from __future__ import annotations

import os
import random

import numpy as np


def make_rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def seed_torch(seed: int) -> None:
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def deterministic_mode(seed: int, *, strict: bool = False) -> str:
    # strict also flips use_deterministic_algorithms, which raises on ops with no deterministic kernel
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return "numpy+stdlib:no-torch"
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if strict:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        return "torch+strict-deterministic"
    return "torch+cudnn-deterministic"


def seed_everything(seed: int) -> np.random.Generator:
    # no cudnn pinning, see deterministic_mode
    random.seed(seed)
    np.random.seed(seed)
    seed_torch(seed)
    return make_rng(seed)
