from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from peft import LoraConfig, get_peft_model, TaskType
from trl import SFTTrainer

model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_id)

# Load model fully on CPU (no meta device)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    device_map=None,
    torch_dtype="float32",
    low_cpu_mem_usage=False
)

# Apply LoRA adapters
lora_config = LoraConfig(
    r=8,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,
    task_type=TaskType.CAUSAL_LM
)
model = get_peft_model(model, lora_config)

# Load + format dataset
dataset = load_dataset("json", data_files="train.jsonl")["train"]

def format(example):
    return {"text": f"Instruction: {example['instruction']}\nResponse: {example['output']}"}

dataset = dataset.map(format)

# Training args
args = TrainingArguments(
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    num_train_epochs=3,
    learning_rate=2e-4,
    fp16=False,  # must be False on CPU
    output_dir="./edify-phi3",
    logging_steps=20,
    save_strategy="epoch"
)

# Trainer
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    args=args
)

trainer.train()
trainer.save_model("./edify-phi3-lora")
