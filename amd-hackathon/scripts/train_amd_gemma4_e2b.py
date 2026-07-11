#!/usr/bin/env python3
"""Fine-tune Gemma 4 E2B on an AMD GPU instance (MI300X-class, ROCm 7+).

Merges two proven recipes:
  * environment/precision: github.com/noob-master-jpb/ROCm-bridge (Unsloth on
    ROCm; bf16 LoRA, NO 4-bit — bitsandbytes 4-bit is buggy on ROCm)
  * training recipe: Unsloth's official Gemma4 (E4B)-Text notebook (gemma-4
    non-thinking template, <|turn> loss markers, double-BOS guard, adamw_8bit
    swapped for adamw_torch since 8-bit optim relies on bitsandbytes)

Run after scripts/amd_setup.sh:
    source venv/bin/activate
    python scripts/train_amd_gemma4_e2b.py

Expects data/finetune_train.jsonl + data/finetune_val.jsonl next to the repo
root (generate with scripts/gen_finetune_dataset.py).
"""

import glob
import os

from unsloth import FastModel
from unsloth.chat_templates import get_chat_template, train_on_responses_only
from datasets import load_dataset
from trl import SFTTrainer, SFTConfig

MODEL_ID = "unsloth/gemma-4-E2B-it"
OUT_DIR = "gemma4-e2b-track1"

# --- model: bf16 LoRA, no quantization (192GB HBM; avoids ROCm bnb 4-bit bugs)
import torch as _torch
model, tokenizer = FastModel.from_pretrained(
    model_name=MODEL_ID,
    # EXPLICIT bf16: dtype=None auto-picked fp16 on ROCm, and Gemma weights
    # overflow fp16 -> 'infinite elements in ...down_proj.weight' at merge.
    dtype=_torch.bfloat16,
    max_seq_length=1024,
    load_in_4bit=False,          # ROCm: full-precision weights, LoRA on top
    full_finetuning=False,
)

model = FastModel.get_peft_model(
    model,
    finetune_vision_layers=False,      # text-only
    finetune_language_layers=True,
    finetune_attention_modules=True,
    finetune_mlp_modules=True,
    r=8,
    lora_alpha=8,
    lora_dropout=0,
    bias="none",
    random_state=3407,
    use_gradient_checkpointing="unsloth",
)

# --- gemma-4 NON-thinking template (matches --reasoning-budget 0 at serving)
tokenizer = get_chat_template(tokenizer, chat_template="gemma-4")

# --- data
ds = load_dataset("json", data_files={
    "train": "data/finetune_train.jsonl",
    "val": "data/finetune_val.jsonl",
})


def formatting_prompts_func(examples):
    texts = [tokenizer.apply_chat_template(
                 convo, tokenize=False, add_generation_prompt=False
             ).removeprefix("<bos>")          # double-BOS guard (official)
             for convo in examples["messages"]]
    return {"text": texts}


ds = ds.map(formatting_prompts_func, batched=True,
            remove_columns=["messages", "category"])

# --- trainer: official settings; bigger batch than the T4 recipe (VRAM is ample)
trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=ds["train"],
    eval_dataset=ds["val"],
    args=SFTConfig(
        output_dir="out",
        dataset_text_field="text",
        per_device_train_batch_size=8,     # MI300X headroom (T4 recipe: 1)
        gradient_accumulation_steps=2,     # effective 16
        num_train_epochs=2,
        learning_rate=2e-4,
        lr_scheduler_type="linear",
        warmup_steps=15,
        optim="adamw_torch",               # NOT adamw_8bit: that needs bnb (buggy on ROCm)
        weight_decay=0.001,
        logging_steps=20,
        eval_strategy="epoch",
        save_strategy="epoch",
        seed=3407,
        report_to="none",
    ),
)

# --- loss only on assistant answers, with AUTO-DETECTED turn markers.
# The official notebook says '<|turn>' but some unsloth versions render the
# gemma-4 template with '<start_of_turn>'. A marker mismatch masks EVERY
# label -> nan loss -> nan gradients -> every LoRA weight poisoned (this, not
# fp16, likely killed both earlier runs). Detect from the real rendering.
probe = tokenizer.apply_chat_template(
    [{"role": "user", "content": "U"}, {"role": "assistant", "content": "A"}],
    tokenize=False)
print("TEMPLATE PROBE:", repr(probe[:300]))
if "<start_of_turn>model" in probe:
    parts = ("<start_of_turn>user\n", "<start_of_turn>model\n")
elif "<|turn>model" in probe:
    parts = ("<|turn>user\n", "<|turn>model\n")
else:
    parts = None
    print("WARNING: no known turn marker found -> plain SFT (no response masking)")

if parts:
    print(f"masking with markers: {parts}")
    trainer = train_on_responses_only(
        trainer, instruction_part=parts[0], response_part=parts[1])

    # HARD GATE: refuse to train if masking ate the labels.
    checked, fully_masked = 0, 0
    for i in range(0, min(len(trainer.train_dataset), 200), 10):
        labels = trainer.train_dataset[i]["labels"]
        checked += 1
        if all(x == -100 for x in labels):
            fully_masked += 1
    print(f"mask check: {fully_masked}/{checked} samples fully masked")
    if fully_masked > checked // 2:
        raise SystemExit("ABORT: loss mask removed all labels — markers wrong. "
                         "Fix markers or remove train_on_responses_only.")

# --- show what the model actually trains on (eyeball check)
sample = trainer.train_dataset[100]
print("=" * 80)
print(tokenizer.decode(sample["input_ids"])[:600])
print("=" * 80, "\nTRAINED-ON PART (must be ONLY the assistant answer):")
print(tokenizer.decode([tokenizer.pad_token_id if x == -100 else x
                        for x in sample["labels"]]).replace(tokenizer.pad_token, " ")[:600])
print("=" * 80)

trainer.train()

# --- export GGUF (Q8_0 is the highest quant unsloth supports for Gemma 4);
# re-quantize to Q4_K_M on any machine with llama.cpp:
#   llama-quantize --allow-requantize <q8_0.gguf> models/gemma4-e2b-track1-Q4_K_M.gguf Q4_K_M
model.save_pretrained_gguf(OUT_DIR, tokenizer, quantization_method="Q8_0")
for f in glob.glob(f"{OUT_DIR}/*.gguf"):
    print("EXPORTED:", f, f"{os.path.getsize(f)/1e9:.2f} GB")
print("scp this .gguf off the instance BEFORE it is released.")
