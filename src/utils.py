"""Small helpers shared by the whole project."""
import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Seed every random number generator the project may use."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # Raise an error if PyTorch would use a non-deterministic operation.
    torch.use_deterministic_algorithms(True)
