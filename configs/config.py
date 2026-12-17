"""All project settings live here."""
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Config:
    # Appendix A (fixed by the assignment)
    seed: int = 1303
    second_seed: int = 1304
    small_latent_dim: int = 3
    large_latent_dim: int = 12
    betas: tuple[float, ...] = (0.2, 1.0, 6.0)

    # Data
    image_size: int = 14
    val_size: int = 5_000
    split_seed: int = 1303  # stays fixed, even when the training seed changes

    # Model and training
    hidden_dims: tuple[int, int] = (256, 128)
    batch_size: int = 128
    learning_rate: float = 1e-3
    epochs: int = 20
    quick_epochs: int = 3
    num_threads: int = 6  # the i5-12400 has 6 physical cores

    # Folders
    data_dir: Path = PROJECT_ROOT / "data"
    results_dir: Path = PROJECT_ROOT / "results"
    checkpoint_dir: Path = PROJECT_ROOT / "checkpoints"
