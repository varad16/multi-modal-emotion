import os
import random

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """Seeds python, numpy, and torch (CPU + all CUDA devices) for reproducibility."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
