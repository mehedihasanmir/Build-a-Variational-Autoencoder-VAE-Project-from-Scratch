# Variational Autoencoder (VAE) on Fashion-MNIST

A clean, CPU-friendly PyTorch implementation of a **Variational Autoencoder (VAE)** trained on downsampled (`14×14`) Fashion-MNIST images, built for studying the trade-off between reconstruction fidelity and latent-space regularization ($\beta$-VAE).

---

## The Big Idea

A plain autoencoder compresses an image into a deterministic code and reconstructs it. Because nothing organizes that latent space, decoding a random code usually produces meaningless noise.

A **VAE** maps each image $x$ to a diagonal Gaussian posterior distribution $q(z \mid x) = \mathcal{N}(\mu, \operatorname{diag}(\sigma^2))$ and pulls those distributions toward a standard normal prior $p(z) = \mathcal{N}(0, I)$. Once trained, you can discard the encoder, sample $z \sim \mathcal{N}(0, I)$, and pass it through the decoder to generate new Fashion-MNIST images.

---

## Architecture & Data Flow

```text
Image x (1×28×28, values in [0, 1])
   │  downsample with 2×2 average pooling (src/data.py)
   ▼
x (196 values = 14×14)
   │
ENCODER: 196 → 256 (ReLU) → 128 (ReLU)
   ├──► μ        (latent_dim, default 12)
   └──► log σ²   (latent_dim, default 12)
            │
REPARAMETERIZE: z = μ + exp(0.5 · log σ²) · ε,   ε ~ N(0, I)
            │
DECODER: latent_dim → 128 (ReLU) → 256 (ReLU) → 196 logits (1×14×14)
            │  sigmoid (at inference / sampling)
            ▼
Reconstruction x̂ (14×14)
```

To generate new images (`VAE.sample(n)` in `src/model.py`), the encoder is skipped: latent vectors $z \sim \mathcal{N}(0, I)$ are sampled directly and passed through `sigmoid(decoder(z))`.

---

## Objective & Math

We minimize the $\beta$-VAE objective (all values in **nats per image**):

$$\mathcal{L}(x) = \text{Reconstruction} + \beta \cdot \text{KL}$$

- **Reconstruction loss** (`reconstruction_per_image` in `src/loss.py`): Bernoulli cross-entropy summed over the $14 \times 14 = 196$ pixels and averaged over the batch, computed stably from raw logits as:
  $$\operatorname{softplus}(l) - x \cdot l = -\bigl[x \log p + (1 - x)\log(1 - p)\bigr], \quad p = \sigma(l)$$
- **KL divergence** (`kl_per_dimension` in `src/loss.py`): Closed-form $\mathrm{KL}\bigl(\mathcal{N}(\mu, \sigma^2) \,\|\, \mathcal{N}(0, 1)\bigr)$ per latent dimension, summed over latent dimensions and averaged over the batch:
  $$-\frac{1}{2}\bigl(1 + \log \sigma^2 - \mu^2 - \sigma^2\bigr)$$
- **Negative ELBO** (`neg_elbo`): $\text{Reconstruction} + \text{KL}$ (always uses $\beta = 1$).

Reconstruction pushes the model to preserve image details across the round trip; KL pulls latent codes toward the prior $\mathcal{N}(0, I)$. Most experiments in this project investigate that tension.

---

## Key Design Decisions

| Decision | Choice | Reason |
| :--- | :--- | :--- |
| **Network** | Small MLP (`196 → 256 → 128`, ~171k params at `latent_dim=12`; 171,484 exact) | Fast on CPU and easy to inspect. A CNN preserves spatial structure better at the cost of complexity. |
| **Resolution** | `14×14` via `2×2` average pooling | One quarter as many pixels as `28×28`, speeding up training while trading off fine detail. |
| **Data loading** | Preprocess once and keep `TensorDataset` in RAM (`num_workers=0`) | Fashion-MNIST floats take ~55 MB in memory, so worker processes add overhead instead of speed. |
| **Reconstruction loss** | Binary cross-entropy summed over pixels, averaged over images | Reports loss cleanly in nats per image. |
| **Tests** | Standard library `unittest` | Zero extra testing dependencies. |
| **Determinism** | `torch.use_deterministic_algorithms(True)` + seeded `DataLoader` | Guarantees reproducible runs across identical seeds (`src/utils.py`). |

---

## Three Important Subtleties

1. **Training loss is not always the negative ELBO.** The true negative ELBO uses $\beta = 1$. `vae_loss` logs both the $\beta$-weighted `loss` and the unweighted `neg_elbo` (`recon + kl`) so models trained with different $\beta$ values can still be compared fairly.
2. **Grayscale pixels are not truly Bernoulli.** Cross-entropy on continuous intensities in $[0, 1]$ is a standard practical surrogate, meaning our reported "ELBO" is not an exact discrete log-likelihood bound for this data—and the reconstruction term will not reach zero for intermediate gray pixels.
3. **Seed comparisons require a fixed data split.** In `configs/config.py`, `split_seed = 1303` stays fixed for the 55,000 train / 5,000 validation split even when the training `seed` changes (e.g. `1303` vs. `1304`). Changing the training seed only changes weight initialization, batch shuffling, and reparameterization noise. Meanwhile, `load_test()` is kept strictly separate for final evaluation.

---

## Project Structure

```text
vae-fashion-mnist/
├── configs/
│   ├── __init__.py
│   └── config.py           # Centralized Config dataclass (seeds, dims, betas, paths, CPU threads)
├── src/
│   ├── __init__.py
│   ├── data.py             # Fashion-MNIST download, 2x2 avg pooling, deterministic split, DataLoaders
│   ├── loss.py             # Hand-written BCE reconstruction, closed-form KL, neg_elbo, kl_per_dim
│   ├── model.py            # Encoder, Decoder, reparameterize(), VAE, sample()
│   ├── train.py            # Training/validation loop, JSON logging, .pt checkpoints, CLI (--quick)
│   └── utils.py            # set_seed() with torch.use_deterministic_algorithms(True)
├── scripts/
│   ├── __init__.py
│   ├── check_env.py        # Verify package versions, CPU threads, and deterministic RNG
│   ├── inspect_data.py     # Validate shapes, split overlap, class balance, save originals.png
│   ├── math_checks.py      # Numerical check: closed-form vs Monte Carlo KL & reparam gradients
│   ├── check_model.py      # Verify tensor shapes and parameter counts for z=3 and z=12
│   └── check_loss.py       # Verify kl_per_dimension, BCE equivalence, and finite gradients
├── tests/
│   ├── __init__.py
│   └── test_vae.py         # Unit tests: KL at prior, model/loss shapes, seed reproducibility
├── experiments/
│   └── __init__.py         # Reserved for Experiment A–F orchestration (Phase 9+)
├── checkpoints/            # Saved model weights + settings (.pt)
├── results/
│   ├── figures/            # Generated plots (e.g., originals.png)
│   └── logs/               # Per-epoch training/validation metrics in JSON
├── data/                   # Downloaded Fashion-MNIST dataset (auto-created on first run)
└── requirements.txt        # Pinned dependencies (torch, torchvision, numpy, matplotlib, tqdm)
```

---

## Setup & Installation

Create and activate a virtual environment, then install the pinned dependencies from `requirements.txt`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> **Note:** Default settings in `configs/config.py` target CPU execution (`num_threads = 6`, `batch_size = 128`, `learning_rate = 1e-3`, `epochs = 20`, `quick_epochs = 3`).

---

## Usage

### 1. Verification Scripts

Run any of the module checks from the project root:

```powershell
python -m scripts.check_env      # Environment versions, CPU thread count, RNG determinism
python -m scripts.inspect_data   # Dataset shapes, split checks, saves results/figures/originals.png
python -m scripts.math_checks    # Closed-form vs Monte Carlo KL & reparameterization gradients
python -m scripts.check_model    # Tensor shapes and parameter counts (z=3 and z=12)
python -m scripts.check_loss     # Loss parity with PyTorch BCE & finite gradient check
```

### 2. Unit Tests

```powershell
python -m unittest -v
```

Tests verify:
- `TestKL`: $\mathrm{KL} = 0$ when $\mu = 0$ and $\log\sigma^2 = 0$.
- `TestShapes`: Encoder, decoder, and loss dictionary shapes for `latent_dim` 3 and 12.
- `TestReproducibility`: Identical seeds yield identical first-epoch losses; different seeds (`1303` vs. `1304`) change the loss.

### 3. Training

**Quick mode** (3 epochs, prefixed with `quick_` so full checkpoints/logs are never overwritten):

```powershell
python -m src.train --quick
```

**Full training** (20 epochs, default baseline `latent_dim=12`, `beta=1.0`, `seed=1303`):

```powershell
python -m src.train
```

**Custom hyperparameters:**

```powershell
python -m src.train --latent-dim 12 --beta 0.2 --seed 1303
python -m src.train --latent-dim 3  --beta 1.0 --seed 1303
python -m src.train --latent-dim 12 --beta 6.0 --seed 1303
```

Training saves per-epoch metrics (`train_*` and `val_*` for `loss`, `recon`, `kl`, `neg_elbo`, `kl_per_dim`, plus device metadata and wall-clock time) to `results/logs/<run_name>.json` and model weights to `checkpoints/<run_name>.pt`.

---

## Baseline Snapshot (Observed)

Logs already recorded on CPU (`torch 2.14.1+cpu`, 6 threads) for the baseline configuration (`z12_beta1_seed1303`):

| Run | Epochs | Wall Time | Final Val Recon | Final Val KL | Final Val `-ELBO` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `quick_z12_beta1_seed1303` | 3 | ~3.0 s | 65.87 | 5.37 | 71.24 |
| `z12_beta1_seed1303` | 20 | ~19.1 s | 64.43 | 5.66 | 70.10 |

*(Notice in `results/logs/z12_beta1_seed1303.json` that at epoch 20, 4 of the 12 latent dimensions carry virtually all the KL—~1.16, 1.80, 0.84, and 1.87 nats—while the remaining 8 dimensions have collapsed close to 0.0002 nats.)*

---

## Planned Experiment Matrix (Experiments A–F)

Six trained models cover all six planned experiments:

| Run | Latent Size (`z`) | $\beta$ | Seed | Used In |
| :---: | :---: | :---: | :---: | :--- |
| 1 | 12 | 1 | 1303 | A, B, C, D, E, F (**baseline**) |
| 2 | 12 | 0.2 | 1303 | A ($\beta$ sweep) |
| 3 | 12 | 6 | 1303 | A ($\beta$ sweep), D (posterior collapse) |
| 4 | 3 | 1 | 1303 | B (latent capacity) |
| 5 | 12 | 0 | 1303 | E (plain autoencoder / no KL penalty) |
| 6 | 12 | 1 | 1304 | F (seed sensitivity) |

---

## Roadmap

| Phase | Milestone | Status |
| :---: | :--- | :--- |
| 1 | Blueprint & architecture defaults | Done |
| 2 | Virtual environment & CPU-only PyTorch (`scripts/check_env.py`) | Done |
| 3 | Download, `14×14` downsampling, deterministic split (`src/data.py`, `scripts/inspect_data.py`) | Done |
| 4 | Math foundations & numerical checks (`scripts/math_checks.py`) | Done |
| 5 | Encoder, reparameterization, decoder (`src/model.py`, `scripts/check_model.py`) | Done |
| 6 | Loss functions & ELBO decomposition (`src/loss.py`, `scripts/check_loss.py`) | Done |
| 7 | Training loop, JSON logging, checkpoints, quick mode (`src/train.py`) | Done |
| 8 | Required unit tests & determinism verification (`tests/test_vae.py`) | Done |
| 9 | Automated Experiments A–F (`experiments/`) | Planned |
| 10 | Figures & final held-out test-set evaluation | Planned |
| 11 | Top-level `main.py` integration | Planned |
| 12 | End-to-end verification & walkthrough | Planned |
