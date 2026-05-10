import json
import os
import sys
from pathlib import Path
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM

model_path = "base/qwen35_08b/hf_cache_link"
out_path = "manifests/qwen35_08b_integrity.json"

results = {
    "config_json_exists": False,
    "tokenizer_files_exist": False,
    "model_load_success": False,
    "inference_success": False,
    "inference_output": None,
    "error": None
}

try:
    # 1. Check config.json
    config_file = Path(model_path) / "config.json"
    if config_file.exists():
        results["config_json_exists"] = True

    # 2. Check tokenizer files
    vocab_file = Path(model_path) / "vocab.json"
    tokenizer_config = Path(model_path) / "tokenizer_config.json"
    if vocab_file.exists() or tokenizer_config.exists():
        results["tokenizer_files_exist"] = True

    # 3. Load model and tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True, device_map="auto")
    results["model_load_success"] = True

    # 4. Minimal inference
    prompt = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nCalculate 1+1.<|im_end|>\n<|im_start|>assistant\n"
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=10)
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    results["inference_success"] = True
    results["inference_output"] = response

except Exception as e:
    results["error"] = str(e)

with open(out_path, "w") as f:
    json.dump(results, f, indent=2)

if results["error"]:
    sys.exit(1)
