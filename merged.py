from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer
import torch
import time

# Path to your merged TinyLlama model
model_path = "./edify-tinyllama-merged"

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_path)

# Load model in CPU-friendly way
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.float32,   # safer on CPU
    low_cpu_mem_usage=True,      # optimize memory
    device_map="auto"
)

# Streamer to print output as it generates
streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

print("✅ Edify TinyLlama ready (optimized for CPU). Type 'exit' to quit.")

while True:
    prompt = input("\nYou: ")
    if prompt.lower() in ["exit", "quit"]:
        break

    # Tokenize
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    # Measure time
    start = time.time()

    # Generate with smaller memory footprint
    outputs = model.generate(
        **inputs,
        max_new_tokens=100,   # lower = faster
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        streamer=streamer     # prints live instead of waiting
    )

    end = time.time()
    print(f"\n⏱️ Response generated in {end - start:.2f} sec")
