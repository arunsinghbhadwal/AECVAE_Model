# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**AECVAE** (Attention-Enhanced Conditional VAE) is a research implementation for SELFIES-based conditional variational autoencoder for drug-like molecule generation. It introduces three novel contributions over prior CVAE baselines (Lim 2018, Kang 2019, Dollar 2021):

1. **Classifier-Free Guidance (CFG)** — property-conditioned generation via logit interpolation at sampling time
2. **β-TCVAE + Property-Aware Contrastive Learning** — disentangled latent space measured by Mutual Information Gap (MIG)
3. **Multi-Objective REINFORCE with Pareto-Ranked Rewards** — RL fine-tuning via NSGA-II non-dominated sorting

## Environment Setup

```bash
pip install -r requirements.txt
# OR
conda env create -f environment.yml && conda activate aecvae
```

Key dependencies: `torch>=2.0.0`, `rdkit>=2023.9.1`, `selfies>=2.1.1`, `molsets`

## Common Commands

```bash
# Download datasets
python prepare_zinc250k.py       # → data/zinc250k.smi
python prepare_moses.py          # → data/moses_train.smi, data/moses_test.smi

# Quick end-to-end test on 100-molecule demo set
python main.py pretrain          # default data: data/moses_train.smi (or data/sample.smi for quick test)

# Generate molecules (CVAE only)
python main.py generate --n 500 --cfg-scale 2.0 --logp 2.5 --mw 350 --tpsa 75 --qed 0.85

# RL fine-tune, then generate with RL model
python main.py finetune --logp 3.0 --mw 380 --tpsa 60 --qed 0.85
python main.py generate --rl --n 500 --logp 3.0 --mw 380 --tpsa 60 --qed 0.85

# Evaluate generated molecules
python main.py evaluate --file outputs/generated.smi

# Measure latent disentanglement (MIG + dominant dims per property)
python main.py disentangle

# Traverse a single latent dimension
python main.py traverse --dim 0

# Device selection (all commands)
python main.py pretrain --device cuda   # or cpu, auto
```

## Configuration

All hyperparameters are centralized in [config.py](config.py) as frozen dataclasses. Change values there — no CLI flags exist for most hyperparameters.

Key defaults:
- **Model**: `embed_dim=128`, `hidden_dim=256`, `latent_dim=128`, `n_attn_heads=4`
- **Training**: `batch_size=64`, `lr=3e-4`, `epochs=30`, `beta_tc=6.0` (TC upweighting for disentanglement)
- **RL**: `rollouts_per_step=64`, `cfg_scale=2.0`
- **Paths**: checkpoints → `checkpoints/`, outputs → `outputs/generated.smi`

## Architecture

### Data Flow: Pretraining

```
SMILES file → Tokenizer (SELFIES default) → MoleculeDataset (computes RDKit props, normalizes)
→ Encoder (BiGRU + self-attn pooling) → (mu, logvar, z)
→ Decoder (GRU + cross-attn to encoder states + property embedding with CFG dropout) → logits
→ Loss: CE reconstruction + β-TCVAE KL (MI/TC/DW decomposition) + free-bits + InfoNCE contrastive + property-pred MSE
```

### Data Flow: CFG Sampling

```
Target properties → PropertyEmbed → conditional token
Sample z ~ N(0,I)
Step-by-step decode: logits = (1+w)*logits_cond - w*logits_uncond
→ SELFIES string → validate with RDKit → SMILES
```

### Data Flow: RL Fine-tuning

```
Generate rollouts (CFG) → score on 5 objectives (logP, MW, TPSA, QED, SA via desirability functions)
→ NSGA-II Pareto ranking → rank-based rewards
→ REINFORCE: loss = -(advantage * log_prob) + entropy_bonus
```

### Module Responsibilities

| Module | Responsibility |
|---|---|
| [config.py](config.py) | All hyperparameters; single source of truth |
| [models/encoder.py](models/encoder.py) | BiGRU + multi-head self-attention pooling → `(mu, logvar, attn_weights)` |
| [models/decoder.py](models/decoder.py) | GRU decoder with cross-attention to encoder hidden states |
| [models/aecvae.py](models/aecvae.py) | Top-level model: `PropertyEmbed` (CFG), `PropertyPredictor`, forward |
| [training/losses.py](training/losses.py) | ELBO, β-TCVAE decomposition, free-bits, InfoNCE, property MSE |
| [training/train.py](training/train.py) | Pretraining loop with KL annealing, checkpoint saving |
| [generation/sampler.py](generation/sampler.py) | CFG decoding, latent traversal |
| [generation/pareto.py](generation/pareto.py) | NSGA-II non-dominated sorting + crowding distance |
| [generation/rl_finetune.py](generation/rl_finetune.py) | REINFORCE + Pareto rewards |
| [data/tokenizer.py](data/tokenizer.py) | SELFIES/SMILES tokenizer with serializable JSON vocab |
| [data/dataset.py](data/dataset.py) | PyTorch Dataset, property normalization |
| [utils/properties.py](utils/properties.py) | RDKit property computation, hardcoded normalization stats |
| [utils/metrics.py](utils/metrics.py) | Validity, uniqueness, novelty, diversity |
| [utils/disentangle.py](utils/disentangle.py) | MIG computation, per-property top latent dims |

## Non-Obvious Implementation Details

- **β-TCVAE minibatch KL estimation**: Uses logsumexp over pairwise batch posteriors in `losses.py` to estimate `log q(z)` — this is a minibatch approximation; a larger batch improves the TC estimate.
- **Free-bits**: Per-dimension KL is clamped to a minimum (`free_bits=0.05` nats) to prevent posterior collapse without suppressing useful dimensions.
- **CFG dropout during training**: `PropertyEmbed` randomly replaces property tokens with a learnable `uncond` embedding at rate `cfg_dropout` — this is what enables guidance interpolation at inference without any retraining.
- **Property normalization**: Stats are hardcoded empirical ranges in `utils/properties.py`, not computed from data, for reproducibility across datasets.
- **Contrastive positive selection**: Positives are selected by minimum property-vector L2 distance within a batch (self-supervised), not by class labels.
- **RL checkpoint separation**: Fine-tuning saves to a separate `aecvae_rl.pt`; `generate --rl` loads this. Pretrained weights are preserved at `aecvae_pretrain.pt`.

## Scaling from Demo to Real Experiments

The repo ships with `data/sample.smi` (100 molecules) for quick end-to-end checks. For real experiments:
- Use ZINC-250k or MOSES (download via `prepare_*.py` scripts)
- Set `config.PATHS.data_file` to the downloaded file
- Increase `epochs` to 100+, `batch_size` to 256+, run on GPU
- Validate against MOSES and GuacaMol benchmarks using `evaluate` command
