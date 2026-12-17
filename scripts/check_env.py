"""Verify the installation and basic reproducibility."""
import platform

import matplotlib
import numpy as np
import torch
import torchvision
import tqdm

from configs.config import Config
from src.utils import set_seed


def main() -> None:
    cfg = Config()
    torch.set_num_threads(cfg.num_threads)

    print(f"Python       : {platform.python_version()}")
    print(f"PyTorch      : {torch.__version__}")
    print(f"torchvision  : {torchvision.__version__}")
    print(f"NumPy        : {np.__version__}")
    print(f"Matplotlib   : {matplotlib.__version__}")
    print(f"tqdm         : {tqdm.__version__}")
    print(f"CUDA         : {torch.cuda.is_available()}")
    print(f"CPU threads  : {torch.get_num_threads()}")

    set_seed(cfg.seed)
    first = torch.randn(5)
    set_seed(cfg.seed)
    second = torch.randn(5)
    print(f"Reproducible : {torch.equal(first, second)}")


if __name__ == "__main__":
    main()
