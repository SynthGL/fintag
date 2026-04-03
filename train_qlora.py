"""QLoRA fine-tuning for SynthGL AccountantGPT.

Usage:
    # Run 1: Journal entry generation (primary)
    python train_qlora.py --run journal

    # Run 2: CPA Q&A (after running prepare_cpa_sft.py)
    python train_qlora.py --run cpa

    # Run 3: Combined (both datasets merged)
    python train_qlora.py --run combined
"""

import argparse
import json
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from trl import SFTTrainer

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR.parent / "data"
HACK_DATA = SCRIPT_DIR / "data"
OUTPUT_BASE = SCRIPT_DIR / "models"

# Training data locations
JOURNAL_TRAIN = DATA_DIR / "training" / "e2_sft_train.jsonl"
JOURNAL_VAL = DATA_DIR / "training" / "e2_sft_val.jsonl"
CPA_TRAIN = HACK_DATA / "cpa_sft_train.jsonl"
CPA_VAL = HACK_DATA / "cpa_sft_val.jsonl"

# Model
BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"  # Apache 2.0, no gating


def load_jsonl(path: Path) -> list[dict]:
    items = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def build_dataset(items: list[dict]) -> Dataset:
    """Extract just the messages field for SFTTrainer."""
    return Dataset.from_list([{"messages": item["messages"]} for item in items])


def get_data(run_type: str) -> tuple[Dataset, Dataset]:
    if run_type == "journal":
        train = load_jsonl(JOURNAL_TRAIN)
        val = load_jsonl(JOURNAL_VAL)
    elif run_type == "cpa":
        if not CPA_TRAIN.exists():
            raise FileNotFoundError(
                f"CPA data not found at {CPA_TRAIN}. Run prepare_cpa_sft.py first."
            )
        train = load_jsonl(CPA_TRAIN)
        val = load_jsonl(CPA_VAL)
    elif run_type == "combined":
        train = load_jsonl(JOURNAL_TRAIN)
        val = load_jsonl(JOURNAL_VAL)
        if CPA_TRAIN.exists():
            train.extend(load_jsonl(CPA_TRAIN))
            val.extend(load_jsonl(CPA_VAL))
        else:
            print("Warning: CPA data not found, using journal data only")
    else:
        raise ValueError(f"Unknown run type: {run_type}")

    print(f"Train: {len(train)} examples, Val: {len(val)} examples")
    return build_dataset(train), build_dataset(val)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run",
        choices=["journal", "cpa", "combined"],
        default="journal",
        help="Which dataset to train on",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-seq-len", type=int, default=8192)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--base-model", type=str, default=BASE_MODEL)
    parser.add_argument("--wandb-project", type=str, default="accountant-gpt")
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()

    output_dir = OUTPUT_BASE / f"accountant-gpt-{args.run}"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== AccountantGPT QLoRA Training ===")
    print(f"Run type: {args.run}")
    print(f"Base model: {args.base_model}")
    print(f"Output: {output_dir}")
    print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print()

    # Load data
    train_ds, val_ds = get_data(args.run)

    # Quantization config (4-bit NF4)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    # Load model
    print("Loading base model...")
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_config,
        device_map="auto",
        attn_implementation="flash_attention_2",
        torch_dtype=torch.bfloat16,
    )
    model = prepare_model_for_kbit_training(model)

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # LoRA config - target all linear layers for best quality
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )

    model = get_peft_model(model, lora_config)
    trainable, total = model.get_nb_trainable_parameters()
    print(f"Trainable params: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")

    # Training args
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        weight_decay=0.01,
        bf16=True,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=100,
        save_strategy="steps",
        save_steps=200,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="wandb" if not args.no_wandb else "none",
        run_name=f"accountant-gpt-{args.run}",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit",
        max_grad_norm=0.3,
        dataloader_num_workers=4,
        remove_unused_columns=False,
    )

    # SFTTrainer handles chat template formatting automatically
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        max_seq_length=args.max_seq_len,
        packing=False,
    )

    print("\nStarting training...")
    trainer.train()

    # Save the LoRA adapter + tokenizer
    final_dir = output_dir / "final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    print(f"\n=== Training complete! ===")
    print(f"Model saved to: {final_dir}")
    print(f"To merge and export: see merge_and_export() or use the adapter directly")


if __name__ == "__main__":
    main()
