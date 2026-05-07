"""Download ZINC250k from Hugging Face and write data/zinc250k.smi"""
from datasets import load_dataset
from pathlib import Path

print("Downloading ZINC250k...")
ds = load_dataset("edmanft/zinc250k", split="train")

out = Path("data/zinc250k.smi")
out.parent.mkdir(exist_ok=True)

smiles = [row["smiles"].strip() for row in ds if row["smiles"]]
out.write_text("\n".join(smiles))

print(f"Saved {len(smiles):,} SMILES to {out}")
