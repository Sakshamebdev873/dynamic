from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"   # light model
lora_model_dir = "./edify-phi3-lora"                   # your LoRA folder
merged_dir = "./edify-tinyllama-merged"

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(base_model_id)

# Load base model + LoRA adapters
base_model = AutoModelForCausalLM.from_pretrained(base_model_id, torch_dtype="float32")
model = PeftModel.from_pretrained(base_model, lora_model_dir)

# Merge LoRA into base
model = model.merge_and_unload()

# Save final merged model
model.save_pretrained(merged_dir)
tokenizer.save_pretrained(merged_dir)

print(f"Merged TinyLlama model saved at: {merged_dir}")
