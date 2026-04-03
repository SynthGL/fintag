"""Modal serving endpoint for AccountantGPT fine-tuned model.

Deploys the QLoRA adapter as a web API on Modal's GPU infrastructure.

Usage:
    # Deploy (creates persistent web endpoint)
    modal deploy hackathon/serve_model.py

    # Test locally (ephemeral)
    modal serve hackathon/serve_model.py

    # Query the endpoint
    curl -X POST https://<your-modal-url>/generate \
        -H "Content-Type: application/json" \
        -d '{"messages": [{"role": "user", "content": "What is GAAP?"}]}'

    # CPA question shortcut
    curl -X POST https://<your-modal-url>/cpa \
        -H "Content-Type: application/json" \
        -d '{"question": "Under GAAP, which method...", "choices": {"A": "...", "B": "..."}}'
"""

import modal

app = modal.App("accountant-gpt-serve")

serving_image = (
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
        "fastapi[standard]",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "0"})
)

model_volume = modal.Volume.from_name("hackathon-models", create_if_missing=True)

BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"
# Try final first, fall back to best checkpoint
ADAPTER_PATHS = [
    "/models/accountant-gpt-qwen7b-combined/final",
    "/models/accountant-gpt-qwen7b-combined/checkpoint-600",
    "/models/accountant-gpt-qwen7b-combined/checkpoint-400",
    "/models/accountant-gpt-qwen7b-combined/checkpoint-200",
]

SYSTEM_PROMPT = (
    "You are AccountantGPT, an expert AI assistant specialized in accounting, "
    "financial reporting, and CPA exam preparation. You provide accurate, "
    "well-reasoned answers grounded in US GAAP and IFRS standards."
)


@app.cls(
    image=serving_image,
    gpu="A10G",
    timeout=300,
    volumes={"/models": model_volume},
    allow_concurrent_inputs=4,
    container_idle_timeout=600,
)
class Model:
    @modal.enter()
    def load(self):
        import os
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from peft import PeftModel

        # Find best available adapter
        adapter_path = None
        for path in ADAPTER_PATHS:
            if os.path.exists(path) and os.path.exists(f"{path}/adapter_config.json"):
                adapter_path = path
                break

        if adapter_path is None:
            raise FileNotFoundError(
                f"No adapter found. Checked: {ADAPTER_PATHS}. "
                "Run training first or check the volume."
            )

        print(f"Loading adapter from {adapter_path}")

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

        base_model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL,
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=torch.bfloat16,
        )

        self.model = PeftModel.from_pretrained(base_model, adapter_path)
        self.tokenizer = AutoTokenizer.from_pretrained(adapter_path)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        print(f"Model loaded from {adapter_path}")

    @modal.method()
    def generate(
        self,
        messages: list[dict],
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        system: str = "",
    ) -> str:
        import torch

        full_messages = []
        if system or SYSTEM_PROMPT:
            full_messages.append({"role": "system", "content": system or SYSTEM_PROMPT})
        full_messages.extend(messages)

        input_text = self.tokenizer.apply_chat_template(
            full_messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(input_text, return_tensors="pt").to(self.model.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=max(temperature, 0.01),
                top_p=0.9,
                do_sample=temperature > 0.01,
                pad_token_id=self.tokenizer.pad_token_id,
            )

        response = self.tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )
        return response.strip()

    @modal.web_endpoint(method="POST")
    def web_generate(self, item: dict) -> dict:
        messages = item.get("messages", [])
        if not messages:
            return {"error": "No messages provided"}

        response = self.generate.local(
            messages=messages,
            max_new_tokens=item.get("max_new_tokens", 512),
            temperature=item.get("temperature", 0.7),
            system=item.get("system", ""),
        )
        return {"response": response, "model": "accountant-gpt-qwen7b-combined"}

    @modal.web_endpoint(method="POST", label="cpa")
    def web_cpa(self, item: dict) -> dict:
        """Shortcut for CPA exam questions."""
        question = item.get("question", "")
        choices = item.get("choices", {})

        if not question:
            return {"error": "No question provided"}

        choices_text = "\n".join(f"{k}) {v}" for k, v in sorted(choices.items()))
        prompt = (
            f"Answer this CPA exam question. State ONLY the correct letter "
            f"(A, B, C, or D) on the first line, then explain briefly.\n\n"
            f"{question}\n\n{choices_text}"
        )

        response = self.generate.local(
            messages=[{"role": "user", "content": prompt}],
            max_new_tokens=512,
            temperature=0.1,
        )
        return {
            "response": response,
            "question": question[:100],
            "model": "accountant-gpt-qwen7b-combined",
        }

    @modal.web_endpoint(method="GET", label="health")
    def health(self) -> dict:
        return {"status": "ok", "model": "accountant-gpt-qwen7b-combined"}
