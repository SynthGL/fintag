"""Modal-based GPU training for AccountantGPT hackathon.

Runs fine-tuning on Modal's serverless GPU infrastructure.
No instance provisioning needed - just `modal run`.

Usage:
    # Qwen2.5-7B combined training (recommended, most reliable)
    modal run hackathon/modal_train.py --model qwen7b --run combined

    # Gemma 4 E4B combined (smaller, fast)
    modal run hackathon/modal_train.py --model gemma-e4b --run combined

    # Download trained model after completion
    modal volume get hackathon-models /accountant-gpt-qwen7b-combined ./hackathon/models/
"""

import modal
import os

app = modal.App("accountant-gpt-hackathon")

# --- Container Image ---
# Standard transformers stack (no Unsloth - more reliable on Modal)
training_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "transformers==4.44.2",
        "peft==0.12.0",
        "trl==0.9.6",
        "bitsandbytes==0.43.3",
        "datasets==2.20.0",
        "accelerate==0.33.0",
        "scipy",
        "huggingface_hub",
        "sentencepiece",
        "protobuf",
        "rich",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "0"})
)

# Persistent volumes
model_volume = modal.Volume.from_name("hackathon-models", create_if_missing=True)
data_volume = modal.Volume.from_name("hackathon-training-data")

# Model registry
MODEL_MAP = {
    "qwen7b": "Qwen/Qwen2.5-7B-Instruct",
    "qwen3b": "Qwen/Qwen2.5-3B-Instruct",
    "gemma-e4b": "google/gemma-4-E4b-it",
    "gemma-e2b": "google/gemma-4-E2b-it",
}


def load_jsonl(path: str) -> list[dict]:
    import json
    items = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


@app.function(
    image=training_image,
    gpu="H100",
    timeout=14400,  # 4 hours
    volumes={
        "/output": model_volume,
        "/data": data_volume,
    },
)
def train(
    model: str = "qwen7b",
    run: str = "combined",
    epochs: int = 3,
    batch_size: int = 4,
    grad_accum: int = 4,
    lr: float = 2e-4,
    max_seq_len: int = 2048,
    lora_r: int = 16,
    lora_alpha: int = 32,
):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import TrainingArguments
    from trl import SFTTrainer
    from datasets import Dataset

    model_id = MODEL_MAP[model]
    output_name = f"accountant-gpt-{model}-{run}"
    output_dir = f"/output/{output_name}"
    os.makedirs(output_dir, exist_ok=True)

    print(f"=== AccountantGPT Training on Modal ===")
    print(f"Model: {model_id}")
    print(f"Run type: {run}")
    print(f"Output: {output_dir}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print()

    # --- Load data (from Modal Volume) ---
    journal_train_path = "/data/journal/e2_sft_train.jsonl"
    journal_val_path = "/data/journal/e2_sft_val.jsonl"
    cpa_train_path = "/data/cpa/cpa_sft_train.jsonl"
    cpa_val_path = "/data/cpa/cpa_sft_val.jsonl"

    if run == "journal":
        train_data = load_jsonl(journal_train_path)
        val_data = load_jsonl(journal_val_path)
    elif run == "cpa":
        train_data = load_jsonl(cpa_train_path)
        val_data = load_jsonl(cpa_val_path)
    elif run == "combined":
        train_data = load_jsonl(journal_train_path)
        val_data = load_jsonl(journal_val_path)
        train_data.extend(load_jsonl(cpa_train_path))
        val_data.extend(load_jsonl(cpa_val_path))
    else:
        raise ValueError(f"Unknown run type: {run}")

    print(f"Train: {len(train_data)} examples, Val: {len(val_data)} examples")

    # --- Quantization config ---
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    # --- Load model ---
    print(f"Loading {model_id}...")
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # --- LoRA config ---
    base_model = prepare_model_for_kbit_training(base_model)
    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules="all-linear",
    )
    peft_model = get_peft_model(base_model, lora_config)

    trainable, total = peft_model.get_nb_trainable_parameters()
    print(f"Trainable: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")

    # --- Format data ---
    def format_example(ex):
        return tokenizer.apply_chat_template(
            ex["messages"], tokenize=False, add_generation_prompt=False
        )

    train_texts = [format_example(ex) for ex in train_data]
    val_texts = [format_example(ex) for ex in val_data]
    train_ds = Dataset.from_dict({"text": train_texts})
    val_ds = Dataset.from_dict({"text": val_texts})

    # --- Train (trl 0.9.6 API: TrainingArguments + SFTTrainer kwargs) ---
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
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
        report_to="none",
        run_name=output_name,
        optim="paged_adamw_8bit",
        max_grad_norm=0.3,
        seed=3407,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    trainer = SFTTrainer(
        model=peft_model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        args=training_args,
        dataset_text_field="text",
        max_seq_length=max_seq_len,
        packing=False,
    )

    print("\nStarting training...")
    result = trainer.train()
    print(f"\nTraining complete! Loss: {result.training_loss:.4f}")

    # Save final adapter
    final_dir = f"{output_dir}/final"
    peft_model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)

    # Commit volume so model persists
    model_volume.commit()

    print(f"\nAdapter saved to: {final_dir}")
    print(f"Download with: modal volume get hackathon-models /{output_name}/final ./models/")

    return {
        "model": model_id,
        "run_type": run,
        "train_examples": len(train_data),
        "val_examples": len(val_data),
        "final_loss": result.training_loss,
        "output_dir": final_dir,
    }


@app.local_entrypoint()
def main(
    model: str = "qwen7b",
    run: str = "combined",
    epochs: int = 3,
):
    print(f"Launching training on Modal GPU...")
    print(f"Model: {MODEL_MAP.get(model, model)}, Run: {run}, Epochs: {epochs}")
    print()

    result = train.remote(model=model, run=run, epochs=epochs)

    print("\n" + "=" * 50)
    print("TRAINING COMPLETE")
    print("=" * 50)
    for k, v in result.items():
        print(f"  {k}: {v}")
    print(f"\nDownload model:")
    print(f"  modal volume get hackathon-models /accountant-gpt-{model}-{run}/final ./hackathon/models/{model}-{run}/")
