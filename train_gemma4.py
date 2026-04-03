"""Fine-tune Gemma 4 for AccountantGPT using Unsloth.

Unsloth handles the three known Gemma 4 bugs internally:
  1. Transformers architecture not recognized
  2. Gemma4ClippableLinear not supported by PEFT
  3. Missing mm_token_type_ids

Usage:
    # Gemma 4 31B Dense (best quality, ~60 min on H100)
    python train_gemma4.py --model 31b --run journal

    # Gemma 4 E4B (fast, ~15 min on H100)
    python train_gemma4.py --model e4b --run journal

    # Combined data
    python train_gemma4.py --model 31b --run combined
"""

import argparse
import json
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR.parent / "data"
HACK_DATA = SCRIPT_DIR / "data"
OUTPUT_BASE = SCRIPT_DIR / "models"

# Training data
JOURNAL_TRAIN = DATA_DIR / "training" / "e2_sft_train.jsonl"
JOURNAL_VAL = DATA_DIR / "training" / "e2_sft_val.jsonl"
CPA_TRAIN = HACK_DATA / "cpa_sft_train.jsonl"
CPA_VAL = HACK_DATA / "cpa_sft_val.jsonl"

MODEL_MAP = {
    "e2b": "google/gemma-4-E2b-it",
    "e4b": "google/gemma-4-E4b-it",
    "26b": "unsloth/Gemma-4-26B-A4B-it",
    "31b": "google/gemma-4-31b-it",
}


def load_jsonl(path: Path) -> list[dict]:
    items = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def get_data(run_type: str) -> tuple[list[dict], list[dict]]:
    if run_type == "journal":
        train = load_jsonl(JOURNAL_TRAIN)
        val = load_jsonl(JOURNAL_VAL)
    elif run_type == "cpa":
        train = load_jsonl(CPA_TRAIN)
        val = load_jsonl(CPA_VAL)
    elif run_type == "combined":
        train = load_jsonl(JOURNAL_TRAIN)
        val = load_jsonl(JOURNAL_VAL)
        if CPA_TRAIN.exists():
            train.extend(load_jsonl(CPA_TRAIN))
            val.extend(load_jsonl(CPA_VAL))
    else:
        raise ValueError(f"Unknown run type: {run_type}")

    print(f"Train: {len(train)} examples, Val: {len(val)} examples")
    return train, val


def format_for_unsloth(examples: list[dict], tokenizer) -> list[str]:
    """Convert message dicts to formatted chat strings."""
    formatted = []
    for ex in examples:
        messages = ex["messages"]
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        formatted.append(text)
    return formatted


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(MODEL_MAP.keys()), default="31b")
    parser.add_argument("--run", choices=["journal", "cpa", "combined"], default="journal")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-seq-len", type=int, default=8192)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--use-4bit", action="store_true", help="Use 4-bit quantization (saves VRAM)")
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()

    model_id = MODEL_MAP[args.model]
    output_dir = OUTPUT_BASE / f"accountant-gpt-gemma4-{args.model}-{args.run}"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== AccountantGPT Gemma 4 Training ===")
    print(f"Model: {model_id}")
    print(f"Run: {args.run}")
    print(f"Output: {output_dir}")
    print(f"4-bit: {args.use_4bit}")
    print()

    # --- Unsloth model loading ---
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_id,
        max_seq_length=args.max_seq_len,
        load_in_4bit=args.use_4bit,
        load_in_16bit=not args.use_4bit,
        full_finetuning=False,
    )

    # --- LoRA config ---
    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_r,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_alpha=args.lora_alpha,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=3407,
        max_seq_length=args.max_seq_len,
    )

    # --- Data ---
    train_data, val_data = get_data(args.run)

    # Convert to formatted text strings
    from datasets import Dataset

    train_texts = format_for_unsloth(train_data, tokenizer)
    val_texts = format_for_unsloth(val_data, tokenizer)

    train_ds = Dataset.from_dict({"text": train_texts})
    val_ds = Dataset.from_dict({"text": val_texts})

    print(f"Formatted {len(train_texts)} train, {len(val_texts)} val examples")

    # --- Training ---
    from trl import SFTTrainer, SFTConfig

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        args=SFTConfig(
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
            run_name=f"accountant-gpt-gemma4-{args.model}-{args.run}",
            optim="adamw_8bit",
            max_grad_norm=0.3,
            max_seq_length=args.max_seq_len,
            dataset_text_field="text",
            packing=False,
            seed=3407,
        ),
    )

    print("\nStarting training...")
    trainer.train()

    # Save
    final_dir = output_dir / "final"
    model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    print(f"\n=== Training complete! ===")
    print(f"Adapter saved to: {final_dir}")
    print(f"\nTo export merged GGUF (optional):")
    print(f"  model.save_pretrained_gguf('{final_dir}/gguf', tokenizer)")


if __name__ == "__main__":
    main()
