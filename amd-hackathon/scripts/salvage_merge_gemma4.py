#!/usr/bin/env python3
"""Salvage a trained LoRA adapter when Unsloth's GGUF merge fails with
'infinite elements in ...weight' (fp16 overflow during merge/dequant).

Bypasses Unsloth entirely: scans the adapter for inf/nan, then merges into
the base model in float32 with plain PEFT and saves an HF checkpoint.
Convert that to GGUF with llama.cpp afterwards (bf16 out — NOT f16, the
overflow would just come back):

    python llama.cpp/convert_hf_to_gguf.py merged/ --outfile ft-bf16.gguf --outtype bf16
    llama-quantize ft-bf16.gguf gemma4-e2b-track1-Q4_K_M.gguf Q4_K_M

Usage: python scripts/salvage_merge_gemma4.py [checkpoint_dir]
       (default: newest out/checkpoint-*)
"""

import glob
import sys

import torch
from safetensors.torch import load_file

ckpt = sys.argv[1] if len(sys.argv) > 1 else sorted(
    glob.glob("out/checkpoint-*"), key=lambda p: int(p.rsplit("-", 1)[1]))[-1]
print(f"checkpoint: {ckpt}")

# --- 1. is the adapter itself poisoned, or only the merge path?
sd = load_file(f"{ckpt}/adapter_model.safetensors")
bad = [k for k, v in sd.items() if not torch.isfinite(v).all()]
if bad:
    print("ADAPTER IS POISONED — inf/nan in:")
    for k in bad:
        print("  ", k)
    print("Training diverged; a float32 merge cannot fix this. Retrain with the")
    print("updated script (explicit bf16) — on this hardware that's minutes.")
    sys.exit(1)
print(f"adapter clean: {len(sd)} tensors, all finite -> merge path was the problem")

# --- 2. merge in float32 with plain PEFT (no Unsloth, no fp16 anywhere)
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from peft import PeftModel  # noqa: E402

BASE = "unsloth/gemma-4-E2B-it"
print(f"loading base {BASE} in float32 (CPU is fine, needs ~25GB RAM)...")
base = AutoModelForCausalLM.from_pretrained(
    BASE, torch_dtype=torch.float32, trust_remote_code=True)
model = PeftModel.from_pretrained(base, ckpt)
model = model.merge_and_unload()

# verify the merge produced finite weights
poisoned = [n for n, p in model.named_parameters() if not torch.isfinite(p).all()]
if poisoned:
    print("STILL INFINITE after fp32 merge (base itself is bad?):", poisoned[:5])
    sys.exit(1)

print("merge OK — saving HF checkpoint to merged/")
model.save_pretrained("merged", safetensors=True)
AutoTokenizer.from_pretrained(BASE).save_pretrained("merged")
print("done. Now convert with llama.cpp (see docstring). Use --outtype bf16.")
