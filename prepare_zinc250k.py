"""Download ZINC250k, convert to SELFIES, and preview model-input format."""
import sys
from pathlib import Path

import numpy as np

# -- 1. Download --------------------------------------------------------------
print("=" * 60)
print("Step 1: Downloading ZINC250k from Hugging Face ...")
print("=" * 60)

try:
    from datasets import load_dataset
    ds = load_dataset("edmanft/zinc250k", split="train")
    smiles = [row["smiles"].strip() for row in ds if row["smiles"]]
except Exception as e:
    print(f"[warn] HF datasets failed ({e}); trying fallback URL ...")
    import urllib.request
    url = ("https://raw.githubusercontent.com/aspuru-guzik-group/"
           "chemical_vae/master/models/zinc_properties/250k_rndm_zinc_drugs_clean_3.csv")
    with urllib.request.urlopen(url) as resp:
        lines = resp.read().decode().splitlines()
    smiles = [ln.split(",")[0].strip() for ln in lines[1:] if ln.strip()]

out_smi = Path("data/zinc250k.smi")
out_smi.parent.mkdir(exist_ok=True)
out_smi.write_text("\n".join(smiles))
print(f"  Saved {len(smiles):,} SMILES -> {out_smi}\n")

# -- 2. Convert to SELFIES ----------------------------------------------------
print("=" * 60)
print("Step 2: Converting SMILES -> SELFIES ...")
print("=" * 60)

import selfies as sf

converted, failed = [], 0
for smi in smiles:
    try:
        sel = sf.encoder(smi)
        if sel:
            converted.append(sel)
        else:
            failed += 1
    except Exception:
        failed += 1

out_sel = Path("data/zinc250k_selfies.txt")
out_sel.write_text("\n".join(converted))
print(f"  Converted : {len(converted):,}  |  Failed : {failed:,}")
print(f"  Saved SELFIES -> {out_sel}\n")

# -- 3. Preview model-input format --------------------------------------------
print("=" * 60)
print("Step 3: Preview - what the model actually sees as input")
print("=" * 60)

import config as C
from data.tokenizer import Tokenizer
from utils.properties import compute_properties, normalize_props

tokenizer = Tokenizer(representation="selfies")
tokenizer.fit(smiles[:5000])          # fit on first 5k for speed

PREVIEW_N = 5
print(f"\nShowing {PREVIEW_N} sample molecules:\n")

ok = 0
for smi in smiles:
    if ok >= PREVIEW_N:
        break
    # Properties
    props_raw = compute_properties(smi, C.MODEL.property_names)
    if props_raw is None:
        continue
    props_norm = normalize_props(props_raw, C.MODEL.property_names)

    # Tokenize
    ids, length = tokenizer.encode(smi, C.MODEL.max_len)
    if not ids:
        continue

    sel = sf.encoder(smi) or ""
    tokens = list(sf.split_selfies(sel)) if sel else []

    print(f"  -- Molecule {ok+1} ------------------------------------------")
    print(f"  SMILES     : {smi}")
    print(f"  SELFIES    : {sel}")
    print(f"  Tokens     : {tokens}")
    print(f"  Token IDs  : {ids[:length]}")
    print(f"  Seq length : {length} / {C.MODEL.max_len}  (rest is <pad>={tokenizer.pad_id})")
    print(f"  Properties (raw)  : logP={props_raw[0]:.3f}  MW={props_raw[1]:.1f}  "
          f"TPSA={props_raw[2]:.1f}  QED={props_raw[3]:.3f}")
    print(f"  Properties (norm) : {np.round(props_norm, 4).tolist()}")
    print()
    ok += 1

print("=" * 60)
print(f"Vocab size  : {tokenizer.vocab_size}")
print(f"Pad ID      : {tokenizer.pad_id}")
print(f"BOS ID      : {tokenizer.bos_id}   EOS ID : {tokenizer.eos_id}")
print(f"Max seq len : {C.MODEL.max_len}")
print(f"Property dim: {len(C.MODEL.property_names)}  -> {C.MODEL.property_names}")
print("=" * 60)
print("\nDone. Set  config.PATHS.data_file = 'data/zinc250k.smi'  to train on this dataset.")
