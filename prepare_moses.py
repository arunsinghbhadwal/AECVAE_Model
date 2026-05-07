"""Download MOSES train split (~250k molecules) and write data/moses_train.smi"""
from pathlib import Path
import moses

print("Loading MOSES train split...")
train_smiles = moses.get_dataset("train")   # returns list of ~250k SMILES strings

out = Path("data/moses_train.smi")
out.parent.mkdir(exist_ok=True)
out.write_text("\n".join(train_smiles))

print(f"Saved {len(train_smiles):,} SMILES to {out}")

# Also save test split for evaluation later
test_smiles = moses.get_dataset("test")
test_out = Path("data/moses_test.smi")
test_out.write_text("\n".join(test_smiles))
print(f"Saved {len(test_smiles):,} test SMILES to {test_out}")
