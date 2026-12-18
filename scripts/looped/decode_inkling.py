"""Decode Inkling reference greedy outputs (sanity check of tokenizer/stream)."""
import os
import sys

import numpy as np
from transformers import AutoTokenizer

path = sys.argv[1]
npz = sys.argv[2]
tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=True)
z = np.load(npz, allow_pickle=True)
ids = z["top1_ref"]
print("n", len(ids), "ids[:40]", ids[:40].tolist())
print("decoded:", repr(tok.decode(ids[:120].tolist(), skip_special_tokens=False)))
print("decoded skip:", repr(tok.decode(ids[:120].tolist(), skip_special_tokens=True)))
print("prompt ids", z["prompt_ids"][:20].tolist(), "len", len(z["prompt_ids"]))
print("prompt decoded:", repr(tok.decode(z["prompt_ids"].tolist())[:200]))
third = np.load(sys.argv[3], allow_pickle=True) if len(sys.argv) > 3 else None
if third is not None:
    ids3 = third["top1_ref"]
    print("other n", len(ids3), "ids[:40]", ids3[:40].tolist())
    print("other decoded:", repr(tok.decode(ids3[:120].tolist(), skip_special_tokens=False)))
