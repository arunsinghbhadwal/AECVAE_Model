"""Pretraining loop for AECVAE."""
import os
from typing import Dict

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

import config as C
from data.dataset import MolDataset, collate, read_smiles_file
from data.tokenizer import Tokenizer
from models.aecvae import AECVAE
from training.losses import total_loss


def _avg(d: Dict[str, torch.Tensor], n: int) -> Dict[str, float]:
    return {k: float(v) / n for k, v in d.items()}


def pretrain(device: str = "cpu") -> str:
    smiles = read_smiles_file(C.PATHS.data_file)
    print(f"[data] loaded {len(smiles)} smiles from {C.PATHS.data_file}")

    tokenizer = Tokenizer(representation=C.MODEL.representation)
    tokenizer.fit(smiles)
    tokenizer.save(C.PATHS.vocab_file)
    print(f"[vocab] size={tokenizer.vocab_size} -> {C.PATHS.vocab_file}")

    stem = os.path.splitext(os.path.basename(C.PATHS.data_file))[0]
    cache_path = os.path.join("data", f"{stem}_maxlen{C.MODEL.max_len}_cache.pt")
    ds = MolDataset(smiles, tokenizer, C.MODEL.max_len, C.MODEL.property_names, cache_path=cache_path)
    print(f"[data] kept {len(ds):,} usable examples")
    loader = DataLoader(ds, batch_size=C.TRAIN.batch_size, shuffle=True, collate_fn=collate, drop_last=True)

    model = AECVAE(C.MODEL, tokenizer.vocab_size, tokenizer.pad_id).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=C.TRAIN.lr)
    print(f"[model] params={sum(p.numel() for p in model.parameters()):,}")

    for epoch in range(C.TRAIN.epochs):
        model.train()
        kl_w = min(1.0, (epoch + 1) / max(1, C.TRAIN.kl_anneal_epochs))
        running, n_batches = {}, 0
        pbar = tqdm(loader, desc=f"epoch {epoch+1}/{C.TRAIN.epochs} (kl_w={kl_w:.2f})")
        for batch in pbar:
            batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            out = model(batch["ids"], batch["props"], drop_prob=C.MODEL.property_dropout)
            loss, logs = total_loss(out, batch, C.TRAIN, model.pad_id, len(ds), kl_w)

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), C.TRAIN.grad_clip)
            opt.step()

            for k, v in logs.items():
                running[k] = running.get(k, 0.0) + float(v)
            n_batches += 1
            pbar.set_postfix({k: f"{v:.3f}" for k, v in _avg(logs, 1).items() if k in ("loss", "rec", "kl")})
        print(f"  epoch {epoch+1} avg:", _avg(running, n_batches))

    os.makedirs(os.path.dirname(C.PATHS.pretrain_ckpt), exist_ok=True)
    torch.save({"model": model.state_dict(), "vocab_size": tokenizer.vocab_size, "pad_id": tokenizer.pad_id}, C.PATHS.pretrain_ckpt)
    print(f"[ckpt] saved -> {C.PATHS.pretrain_ckpt}")
    return C.PATHS.pretrain_ckpt


def load_pretrained(path: str, device: str):
    ckpt = torch.load(path, map_location=device)
    tokenizer = Tokenizer.load(C.PATHS.vocab_file)
    model = AECVAE(C.MODEL, ckpt["vocab_size"], ckpt["pad_id"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, tokenizer
