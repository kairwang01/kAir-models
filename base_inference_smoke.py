import json
import sys
from transformers import AutoTokenizer, AutoModelForCausalLM

model_path = "base/qwen35_08b/hf_cache_link"

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
print("Loading model...")
model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True, device_map="auto")

# Very simple tool schema for router
system_prompt = """You are a routing agent. Your task is to extract the user's intent and output a JSON object adhering to the following schema:
{
  "tool": "string (one of: music.search_play, message.compose_send, route.plan_navigate, search.web, answer.direct)",
  "needs_clarification": "boolean",
  "arguments": "object containing extracted entities"
}
Output ONLY valid JSON.
"""

user_prompt = "Send a text to John saying I'll be late."

messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": user_prompt}
]

text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(text, return_tensors="pt").to(model.device)

print("Generating output...")
outputs = model.generate(**inputs, max_new_tokens=100)
response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)

print("\n--- INFERENCE OUTPUT ---")
print(response)

try:
    parsed = json.loads(response.strip())
    if "tool" in parsed:
        print("\nJSON Validity Check: PASS")
        sys.exit(0)
    else:
        print("\nJSON Validity Check: FAIL (Missing 'tool')")
        sys.exit(1)
except json.JSONDecodeError:
    print("\nJSON Validity Check: FAIL (Invalid JSON)")
    sys.exit(1)
