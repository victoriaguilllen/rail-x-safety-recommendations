"""Fijar semillas para que los experimentos sean reproducibles."""

import os
import random

import numpy as np

SEED = 42


def set_seed(seed: int = SEED) -> None:
    """Fija la semilla de random, numpy y torch (si está instalado)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
