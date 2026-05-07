# AECVAE — Attention-Enhanced Conditional VAE for Molecular Generation

A SELFIES-based conditional VAE with attention, designed around three contributions
that target the weaknesses of prior CVAE molecular generators (Lim 2018, Kang 2019,
Dollar 2021):

1. **Classifier-Free Guidance (CFG)** for property conditioning. Property vectors
   are randomly dropped during training to a learned unconditional embedding;
   sampling interpolates between conditional and unconditional decoders with
   guidance scale `w`. Replaces simple property concatenation.
2. **β-TCVAE + property-aware contrastive latent** for a *disentangled* and
   *property-aligned* latent space. The KL term is decomposed into MI / TC /
   dimension-wise KL (Chen et al. 2018) with the TC term up-weighted; an
   InfoNCE term pulls together latents of property-similar molecules.
   Provides *measurable* interpretability via MIG.
3. **Multi-objective REINFORCE fine-tuning with NSGA-II Pareto reward.** After
   pretraining, rollouts are scored on (logP, MW, TPSA, QED, SA) desirability
   functions, ranked by Pareto front, and the rank-derived reward drives the
   policy gradient. Replaces beam-search-as-contribution.

## Project layout

```
AECVAE/
├── config.py                   # all hyperparameters
├── main.py                     # CLI: pretrain / finetune / generate / evaluate / disentangle / traverse
├── data/
│   ├── tokenizer.py            # SELFIES (default) or SMILES tokenization
│   ├── dataset.py              # PyTorch Dataset + property normalization
│   └── sample.smi              # 100-molecule demo dataset
├── models/
│   ├── encoder.py              # BiGRU + multi-head self-attention pooling
│   ├── decoder.py              # GRU decoder with cross-attention to encoder
│   └── aecvae.py               # AECVAE + CFG property embedding + property predictor head
├── training/
│   ├── losses.py               # ELBO + β-TCVAE decomposition + free-bits + InfoNCE + property-pred MSE
│   └── train.py                # Pretraining loop with KL annealing
├── generation/
│   ├── sampler.py              # CFG decoding, latent traversal
│   ├── pareto.py               # NSGA-II non-dominated sorting + crowding distance
│   └── rl_finetune.py          # REINFORCE with Pareto-rank reward
└── utils/
    ├── properties.py           # RDKit logP / MW / TPSA / QED / SA + Morgan / Tanimoto
    ├── metrics.py              # validity / uniqueness / novelty / internal diversity
    └── disentangle.py          # MIG (Mutual Information Gap)
```

## Quickstart

```bash
pip install -r requirements.txt

# 1. Pretrain on the demo dataset (or your own .smi file — point config.PATHS.data_file at it)
python main.py pretrain

# 2. Generate with CFG (no RL yet)
python main.py generate --n 500 --cfg-scale 2.0 --logp 2.5 --mw 350 --tpsa 75 --qed 0.85

# 3. RL fine-tune toward a target property profile
python main.py finetune --logp 3.0 --mw 380 --tpsa 60 --qed 0.85

# 4. Generate from the RL-tuned model
python main.py generate --rl --n 500 --cfg-scale 2.0 --logp 3.0 --mw 380 --tpsa 60 --qed 0.85

# 5. Quantitative interpretability
python main.py disentangle           # prints MIG and dominant latent dim per property

# 6. Latent traversal — sweep one dim and watch the molecule change
python main.py traverse --dim 0
```

## Mapping contributions → code

| Contribution | Files |
|---|---|
| **CFG-CVAE** | `models/aecvae.py` (`PropertyEmbed.uncond`, `forward(drop_prob=...)`); `generation/sampler.py` (`cfg_sample`) |
| **β-TCVAE + contrastive** | `training/losses.py` (`beta_tcvae_kl`, `property_contrastive`, `free_bits`); `utils/disentangle.py` (`mig`) |
| **Pareto RL fine-tuning** | `generation/pareto.py` (`non_dominated_sort`, `pareto_rank_reward`); `generation/rl_finetune.py` |

## Where to scale up

The demo dataset (`data/sample.smi`) is 100 molecules — enough to verify the
pipeline runs end-to-end, not enough to learn meaningful chemistry. For real
experiments:

- Swap `data/sample.smi` for ZINC-250k or ChEMBL-25 (point `config.PATHS.data_file`).
- Bump `TrainConfig.epochs` to 100+ and `batch_size` to 256+.
- Run on GPU (`--device cuda`).
- Compare on MOSES (`Polykovskiy et al., 2020`) and GuacaMol (`Brown et al., 2019`)
  benchmarks — both have standard Python harnesses.

## Recommended baselines to compare against

- **Lim 2018** — original property-conditioned CVAE (your most direct baseline)
- **Dollar 2021** — attention-based molecular VAE
- **MolGPT** (Bagal 2022) — Transformer baseline
- **REINVENT 4** (Loeffler 2024) — RL-finetuning baseline
