"""AECVAE entry point.

Usage:
    python main.py pretrain
    python main.py finetune
    python main.py generate --n 500 --cfg-scale 2.0 --logp 2.5 --mw 350 --tpsa 75 --qed 0.85
    python main.py evaluate --file outputs/generated.smi
    python main.py disentangle
    python main.py traverse --dim 0
"""
import argparse
import json
import os

import numpy as np
import torch

import config as C
from data.dataset import MolDataset, read_smiles_file
from generation.rl_finetune import rl_finetune
from generation.sampler import cfg_sample, latent_traversal
from training.train import load_pretrained, pretrain
from utils.disentangle import mig, per_property_top_dim
from utils.metrics import report
from utils.properties import normalize_props


def _device(arg: str) -> str:
    if arg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return arg


def _build_target(args) -> torch.Tensor:
    raw = np.array([
        args.logp if args.logp is not None else 2.5,
        args.mw   if args.mw   is not None else 350.0,
        args.tpsa if args.tpsa is not None else 75.0,
        args.qed  if args.qed  is not None else 0.8,
    ], dtype=np.float32)
    norm = normalize_props(raw, C.MODEL.property_names)
    return torch.from_numpy(norm)


def cmd_pretrain(args):
    pretrain(device=_device(args.device))


def cmd_finetune(args):
    device = _device(args.device)
    model, tokenizer = load_pretrained(C.PATHS.pretrain_ckpt, device)
    target = _build_target(args).to(device)
    rl_finetune(model, tokenizer, device=device, target_props=target)


def cmd_generate(args):
    device = _device(args.device)
    ckpt = C.PATHS.rl_ckpt if (args.rl and os.path.exists(C.PATHS.rl_ckpt)) else C.PATHS.pretrain_ckpt
    model, tokenizer = load_pretrained(ckpt, device)
    target = _build_target(args).to(device)
    smis, _ = cfg_sample(
        model, tokenizer, args.n, target,
        cfg_scale=args.cfg_scale, temperature=args.temperature,
        top_k=args.top_k, max_len=C.MODEL.max_len,
    )
    os.makedirs(C.PATHS.output_dir, exist_ok=True)
    out_path = os.path.join(C.PATHS.output_dir, "generated.smi")
    with open(out_path, "w") as f:
        f.write("\n".join(smis))
    print(f"[gen] wrote {len(smis)} samples -> {out_path} (ckpt={ckpt})")
    rep = report(smis, reference=read_smiles_file(C.PATHS.data_file))
    print("[metrics]", json.dumps(rep, indent=2))


def cmd_evaluate(args):
    smis = [s.strip() for s in open(args.file) if s.strip()]
    ref = read_smiles_file(C.PATHS.data_file)
    rep = report(smis, reference=ref)
    print(json.dumps(rep, indent=2))


def cmd_disentangle(args):
    """Encode the training set, compute MIG against ground-truth properties."""
    from data.tokenizer import Tokenizer
    device = _device(args.device)
    model, tokenizer = load_pretrained(C.PATHS.pretrain_ckpt, device)
    smiles = read_smiles_file(C.PATHS.data_file)
    ds = MolDataset(smiles, tokenizer, C.MODEL.max_len, C.MODEL.property_names)
    zs, props = [], []
    with torch.no_grad():
        for ex in ds:
            ids = ex["ids"].unsqueeze(0).to(device)
            mu, _, _, _ = model.encoder(ids)
            zs.append(mu.cpu().numpy()[0])
            props.append(ex["props"].numpy())
    zs = np.stack(zs); props = np.stack(props)
    score = mig(zs, props)
    top = per_property_top_dim(zs, props, C.MODEL.property_names)
    print(f"[disentangle] MIG = {score:.4f}")
    print(f"[disentangle] dominant latent dim per property: {top}")


def cmd_traverse(args):
    device = _device(args.device)
    model, tokenizer = load_pretrained(C.PATHS.pretrain_ckpt, device)
    target = _build_target(args).to(device)
    base_z = torch.zeros(1, C.MODEL.latent_dim, device=device)
    sweeps = latent_traversal(
        model, tokenizer, base_z, args.dim,
        values=np.linspace(-3, 3, 7), target_props=target,
    )
    print(f"[traverse] dim={args.dim}")
    for v, smis in sweeps:
        print(f"  z[{args.dim}]={v:+.2f} -> {smis[0]}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="auto")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("pretrain")

    f = sub.add_parser("finetune")
    for n, t in [("logp", float), ("mw", float), ("tpsa", float), ("qed", float)]:
        f.add_argument(f"--{n}", type=t, default=None)

    g = sub.add_parser("generate")
    g.add_argument("--n", type=int, default=C.GEN.n_samples)
    g.add_argument("--cfg-scale", type=float, default=C.GEN.cfg_scale)
    g.add_argument("--temperature", type=float, default=C.GEN.temperature)
    g.add_argument("--top-k", type=int, default=C.GEN.top_k)
    g.add_argument("--rl", action="store_true", help="use RL-finetuned checkpoint if available")
    for n, t in [("logp", float), ("mw", float), ("tpsa", float), ("qed", float)]:
        g.add_argument(f"--{n}", type=t, default=None)

    e = sub.add_parser("evaluate"); e.add_argument("--file", required=True)

    sub.add_parser("disentangle")

    t = sub.add_parser("traverse")
    t.add_argument("--dim", type=int, required=True)
    for n, tt in [("logp", float), ("mw", float), ("tpsa", float), ("qed", float)]:
        t.add_argument(f"--{n}", type=tt, default=None)

    args = p.parse_args()
    {
        "pretrain": cmd_pretrain, "finetune": cmd_finetune,
        "generate": cmd_generate, "evaluate": cmd_evaluate,
        "disentangle": cmd_disentangle, "traverse": cmd_traverse,
    }[args.cmd](args)


if __name__ == "__main__":
    main()
