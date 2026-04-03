"""Convert CPA FAR questions to SFT instruction format.

Reads questions.jsonl and outputs cpa_sft_train.jsonl in the same
{"messages": [...]} format used by the journal-entry SFT data.
"""

import json
import random
from pathlib import Path

CPA_DIR = Path(__file__).resolve().parent.parent / "data" / "cpa-far"
OUT_DIR = Path(__file__).resolve().parent / "data"

SYSTEM_PROMPT = (
    "You are an expert CPA exam tutor specializing in Financial Accounting "
    "and Reporting (FAR). Answer the multiple-choice question, state the "
    "correct letter, and give a concise explanation."
)


def format_question(entry: dict) -> dict:
    """Turn one CPA FAR question into an SFT message triple."""
    choices_str = "\n".join(
        f"{letter}) {text}" for letter, text in sorted(entry["choices"].items())
    )
    user_content = f"{entry['question']}\n\n{choices_str}"

    correct = entry["correct_answer"]
    correct_text = entry["choices"].get(correct, "")

    # Build explanation - use provided explanation if available, else minimal
    if entry.get("explanation") and len(entry["explanation"].strip()) > 10:
        explanation = entry["explanation"].strip()
    else:
        explanation = f"{correct_text} is the correct answer."

    assistant_content = f"The correct answer is {correct}) {correct_text}.\n\n{explanation}"

    if entry.get("topic"):
        user_content = f"[Topic: {entry['topic']}]\n\n{user_content}"

    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content},
        ]
    }


def load_questions_jsonl(path: Path) -> list[dict]:
    items = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def load_huggingface_extra(path: Path) -> list[dict]:
    """HuggingFace extra has a different schema - normalize it."""
    with open(path) as f:
        raw = json.load(f)

    items = []
    for entry in raw:
        # Adapt field names if needed
        if "question" in entry and "choices" in entry:
            items.append(entry)
        elif "input" in entry:
            # Alternative format
            q = {
                "question": entry.get("input", entry.get("question", "")),
                "choices": entry.get("choices", {}),
                "correct_answer": entry.get("target", entry.get("correct_answer", "")),
                "explanation": entry.get("explanation", ""),
                "topic": entry.get("topic", entry.get("subject", "")),
            }
            items.append(q)
    return items


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    all_questions = []

    # Primary: questions.jsonl
    qpath = CPA_DIR / "questions.jsonl"
    if qpath.exists():
        qs = load_questions_jsonl(qpath)
        print(f"Loaded {len(qs)} from questions.jsonl")
        all_questions.extend(qs)

    # MMLU professional accounting
    mmlu_path = CPA_DIR / "mmlu_professional_accounting.json"
    if mmlu_path.exists():
        with open(mmlu_path) as f:
            mmlu = json.load(f)
        print(f"Loaded {len(mmlu)} from mmlu_professional_accounting.json")
        all_questions.extend(mmlu)

    # HuggingFace extra (larger, may have different format)
    hf_path = CPA_DIR / "huggingface_extra.json"
    if hf_path.exists():
        hf = load_huggingface_extra(hf_path)
        print(f"Loaded {len(hf)} from huggingface_extra.json")
        all_questions.extend(hf)

    print(f"\nTotal raw questions: {len(all_questions)}")

    # Deduplicate by fingerprint if available, else by question text
    seen = set()
    unique = []
    for q in all_questions:
        key = q.get("fingerprint") or q.get("question", "")[:200]
        if key not in seen:
            seen.add(key)
            unique.append(q)

    print(f"After dedup: {len(unique)}")

    # Convert to SFT format
    sft_examples = []
    skipped = 0
    for q in unique:
        if not q.get("question") or not q.get("choices") or not q.get("correct_answer"):
            skipped += 1
            continue
        sft_examples.append(format_question(q))

    print(f"Converted: {len(sft_examples)} (skipped {skipped} incomplete)")

    # Shuffle and split 90/10
    random.seed(42)
    random.shuffle(sft_examples)

    split = int(len(sft_examples) * 0.9)
    train = sft_examples[:split]
    val = sft_examples[split:]

    train_path = OUT_DIR / "cpa_sft_train.jsonl"
    val_path = OUT_DIR / "cpa_sft_val.jsonl"

    for path, data in [(train_path, train), (val_path, val)]:
        with open(path, "w") as f:
            for item in data:
                f.write(json.dumps(item) + "\n")
        print(f"Wrote {len(data)} examples to {path}")


if __name__ == "__main__":
    main()
