"""Run CPA benchmark on Modal GPU - no local GPU needed.

Tests the fine-tuned adapter against CPA exam questions and compares
to the base Qwen2.5-7B-Instruct model.

Usage:
    # Benchmark fine-tuned model (default: 100 questions)
    modal run hackathon/modal_benchmark.py

    # More questions
    modal run hackathon/modal_benchmark.py --n 500

    # Also benchmark base model for comparison
    modal run hackathon/modal_benchmark.py --compare-base --n 100

    # Use a specific checkpoint
    modal run hackathon/modal_benchmark.py --checkpoint checkpoint-200
"""

import modal
import os

app = modal.App("accountant-gpt-benchmark")

bench_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "transformers==4.44.2",
        "peft==0.12.0",
        "bitsandbytes==0.43.3",
        "accelerate==0.33.0",
        "scipy",
        "sentencepiece",
        "protobuf",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "0"})
)

model_volume = modal.Volume.from_name("hackathon-models", create_if_missing=True)
data_volume = modal.Volume.from_name("hackathon-training-data")

BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"


@app.function(
    image=bench_image,
    gpu="A10G",
    timeout=3600,
    volumes={
        "/models": model_volume,
        "/data": data_volume,
    },
)
def benchmark(
    n: int = 100,
    compare_base: bool = False,
    checkpoint: str = "",
):
    import json
    import random
    import re
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel

    # --- Load CPA questions from data volume ---
    cpa_val_path = "/data/cpa/cpa_sft_val.jsonl"
    all_questions = []
    with open(cpa_val_path) as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                # Extract question/answer from SFT format
                messages = item["messages"]
                user_msg = next(m for m in messages if m["role"] == "user")
                assistant_msg = next(m for m in messages if m["role"] == "assistant")
                all_questions.append({
                    "prompt": user_msg["content"],
                    "reference_answer": assistant_msg["content"],
                })

    random.seed(42)
    questions = random.sample(all_questions, min(n, len(all_questions)))
    print(f"Loaded {len(questions)} CPA validation questions")

    # --- Find best adapter ---
    adapter_candidates = [
        "/models/accountant-gpt-qwen7b-combined/final",
        "/models/accountant-gpt-qwen7b-combined/checkpoint-600",
        "/models/accountant-gpt-qwen7b-combined/checkpoint-400",
        "/models/accountant-gpt-qwen7b-combined/checkpoint-200",
    ]

    if checkpoint:
        adapter_candidates.insert(0, f"/models/accountant-gpt-qwen7b-combined/{checkpoint}")

    adapter_path = None
    for path in adapter_candidates:
        if os.path.exists(path) and os.path.exists(f"{path}/adapter_config.json"):
            adapter_path = path
            break

    if adapter_path is None:
        # List what's actually on the volume
        base = "/models/accountant-gpt-qwen7b-combined"
        if os.path.exists(base):
            contents = os.listdir(base)
            print(f"Volume contents at {base}: {contents}")
        else:
            print(f"Volume path {base} does not exist")
            if os.path.exists("/models"):
                print(f"Volume root contents: {os.listdir('/models')}")
        raise FileNotFoundError("No adapter found on volume")

    print(f"Using adapter: {adapter_path}")

    # --- Load model ---
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    print(f"Loading base model: {BASE_MODEL}")
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    tokenizer = AutoTokenizer.from_pretrained(adapter_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def generate(model, prompt, system="", max_tokens=256):
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt").to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=0.1,
                top_p=0.9,
                do_sample=True,
                pad_token_id=tokenizer.pad_token_id,
            )
        return tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    def extract_letter(text):
        first_line = text.split("\n")[0].strip()
        match = re.search(r"\b([A-D])\b", first_line)
        if match:
            return match.group(1)
        match = re.search(r"(?:answer|correct)\s+(?:is\s+)?([A-D])\b", text, re.I)
        if match:
            return match.group(1)
        return ""

    system = "You are an expert CPA exam tutor. Answer accurately and concisely."

    results = {}

    # --- Benchmark base model (optional) ---
    if compare_base:
        print(f"\n{'='*60}")
        print(f"Benchmarking BASE model: {BASE_MODEL}")
        print(f"{'='*60}")

        base_correct = 0
        for i, q in enumerate(questions):
            resp = generate(base_model, q["prompt"], system=system)
            predicted = extract_letter(resp)
            ref = extract_letter(q["reference_answer"])
            if predicted and predicted == ref:
                base_correct += 1
            if (i + 1) % 25 == 0:
                print(f"  [{i+1}/{len(questions)}] Base accuracy: {base_correct/(i+1):.1%}")

        base_acc = base_correct / len(questions)
        results["base"] = {"accuracy": base_acc, "correct": base_correct, "total": len(questions)}
        print(f"\nBase model accuracy: {base_correct}/{len(questions)} = {base_acc:.1%}")

    # --- Benchmark fine-tuned model ---
    print(f"\n{'='*60}")
    print(f"Benchmarking FINE-TUNED model: {adapter_path}")
    print(f"{'='*60}")

    ft_model = PeftModel.from_pretrained(base_model, adapter_path)
    ft_correct = 0
    for i, q in enumerate(questions):
        resp = generate(ft_model, q["prompt"], system=system)
        predicted = extract_letter(resp)
        ref = extract_letter(q["reference_answer"])
        if predicted and predicted == ref:
            ft_correct += 1
        if (i + 1) % 25 == 0:
            print(f"  [{i+1}/{len(questions)}] Fine-tuned accuracy: {ft_correct/(i+1):.1%}")

    ft_acc = ft_correct / len(questions)
    results["fine_tuned"] = {
        "accuracy": ft_acc,
        "correct": ft_correct,
        "total": len(questions),
        "adapter": adapter_path,
    }

    print(f"\n{'='*60}")
    print(f"RESULTS")
    print(f"{'='*60}")
    if compare_base:
        print(f"Base model:      {results['base']['correct']}/{results['base']['total']} = {results['base']['accuracy']:.1%}")
    print(f"Fine-tuned:      {results['fine_tuned']['correct']}/{results['fine_tuned']['total']} = {results['fine_tuned']['accuracy']:.1%}")
    if compare_base:
        delta = results["fine_tuned"]["accuracy"] - results["base"]["accuracy"]
        print(f"Improvement:     {delta:+.1%}")
    print(f"Adapter:         {adapter_path}")

    return results


@app.local_entrypoint()
def main(
    n: int = 100,
    compare_base: bool = False,
    checkpoint: str = "",
):
    print(f"Launching CPA benchmark on Modal GPU...")
    print(f"Questions: {n}, Compare base: {compare_base}")
    if checkpoint:
        print(f"Checkpoint: {checkpoint}")
    print()

    results = benchmark.remote(n=n, compare_base=compare_base, checkpoint=checkpoint)

    print("\n" + "=" * 60)
    print("BENCHMARK COMPLETE")
    print("=" * 60)
    for model_type, data in results.items():
        print(f"  {model_type}: {data['accuracy']:.1%} ({data['correct']}/{data['total']})")
