"""Central configuration for AECVAE."""
from dataclasses import dataclass, field
from typing import List


@dataclass
class ModelConfig:
    representation: str = "selfies"          # "selfies" or "smiles"
    max_len: int = 100
    embed_dim: int = 128
    hidden_dim: int = 256
    latent_dim: int = 128
    n_attn_heads: int = 4
    enc_layers: int = 1
    dec_layers: int = 1
    dropout: float = 0.1
    property_names: List[str] = field(default_factory=lambda: ["logP", "MW", "TPSA", "QED"])
    property_dropout: float = 0.15           # CFG: probability of dropping property vector during training


@dataclass
class TrainConfig:
    batch_size: int = 64
    lr: float = 3e-4
    epochs: int = 30
    grad_clip: float = 5.0
    # KL / β-TCVAE coefficients (Chen et al. 2018 decomposition)
    beta_mi: float = 1.0                     # weight on index-code MI term
    beta_tc: float = 6.0                     # weight on Total Correlation term (high → disentanglement)
    beta_dw: float = 1.0                     # weight on dimension-wise KL term
    kl_anneal_epochs: int = 5                # linearly ramp KL weight over first N epochs
    free_bits: float = 0.05                  # min nats per latent dim (anti-collapse)
    # Contrastive regularizer (property-aware)
    contrastive_weight: float = 0.5
    contrastive_temp: float = 0.3
    # Property predictor auxiliary loss
    prop_pred_weight: float = 0.2


@dataclass
class RLConfig:
    epochs: int = 10
    rollouts_per_step: int = 64
    lr: float = 1e-5
    cfg_scale: float = 2.0
    # Pareto reward components and target ranges (used as desirability functions)
    target_logP: float = 2.5
    target_MW: float = 350.0
    target_TPSA: float = 75.0
    target_QED: float = 0.8
    entropy_bonus: float = 0.01


@dataclass
class GenerateConfig:
    n_samples: int = 1000
    cfg_scale: float = 2.0
    temperature: float = 1.0
    top_k: int = 0


@dataclass
class Paths:
    data_file: str = "data/moses_train.smi"
    vocab_file: str = "checkpoints/vocab.json"
    pretrain_ckpt: str = "checkpoints/aecvae_pretrain.pt"
    rl_ckpt: str = "checkpoints/aecvae_rl.pt"
    output_dir: str = "outputs"


MODEL = ModelConfig()
TRAIN = TrainConfig()
RL = RLConfig()
GEN = GenerateConfig()
PATHS = Paths()
