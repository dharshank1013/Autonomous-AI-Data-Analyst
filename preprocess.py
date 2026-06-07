import os
import torch
import intel_extension_for_pytorch as ipex 
import warnings
import pandas as pd
from datasets import Dataset
import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, DataCollatorForLanguageModeling
from peft import LoraConfig, get_peft_model

warnings.filterwarnings('ignore')

# 1. Hardware Initialization
# Checks if Intel GPU (XPU) is available via IPEX
if hasattr(torch, "xpu") and torch.xpu.is_available():
    device = "xpu"
    print("Intel XPU Detected")
else:
    device = "cpu"
    print("XPU not found, using CPU")

# 2. Rotary Embedding Patch
# Fixes a known positional ID bug in the Transformers library for Qwen models
original_forward = transformers.models.qwen2.modeling_qwen2.Qwen2RotaryEmbedding.forward

def patched_forward(self, x, position_ids=None, seq_len=None, **kwargs):
    if position_ids is None:
        q_len = x.shape[2] 
        if seq_len is not None:
            start_pos = seq_len - q_len
            position_ids = torch.arange(start_pos, seq_len, dtype=torch.long, device=x.device).unsqueeze(0)
        else:
            position_ids = torch.arange(q_len, dtype=torch.long, device=x.device).unsqueeze(0)
    return original_forward(self, x, position_ids=position_ids)

transformers.models.qwen2.modeling_qwen2.Qwen2RotaryEmbedding.forward = patched_forward

# 3. Model and Tokenizer Loading
# Uses bfloat16 to fit the 3B model into memory on consumer hardware
base_dir = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(base_dir, "dataset_sample.csv")
hf_model_id = "Qwen/Qwen2.5-Coder-3B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(hf_model_id, trust_remote_code=False)
tokenizer.pad_token = tokenizer.eos_token 

model = AutoModelForCausalLM.from_pretrained(
    hf_model_id, 
    torch_dtype=torch.bfloat16, 
    trust_remote_code=False
).to(device)

# 4. Data Preparation
# Loads local CSV and formats it into the Qwen ChatML template
df = pd.read_csv(data_path)
df['text'] = df.apply(lambda row: f"<|im_start|>user\n{row['instruction']}<|im_end|>\n<|im_start|>assistant\n{row['response']}<|im_end|>", axis=1)
train_dataset = Dataset.from_pandas(df[['text']])

def tokenize_function(examples):
    return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=128)

tokenized_datasets = train_dataset.map(tokenize_function, batched=True)

# The Data Collator automatically creates the labels for loss calculation
data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

# 5. LoRA Configuration
# Sets up Parameter-Efficient Fine-Tuning targeting specific attention layers
lora_config = LoraConfig(
    r=8, 
    lora_alpha=16, 
    target_modules=["q_proj", "v_proj"], 
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters() 

# 6. Training Arguments
# Configures the training loop parameters for local XPU execution
training_args = TrainingArguments(
    output_dir="./qwen_finetuned_results",
    per_device_train_batch_size=1, 
    gradient_accumulation_steps=4, 
    num_train_epochs=1, 
    learning_rate=2e-4,
    logging_steps=1,
    save_steps=10,
    use_cpu=False,
    optim="adamw_torch" 
)

# 7. Trainer Initialization and Execution
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets,
    data_collator=data_collator
)

if __name__ == "__main__":
    try:
        print("Starting Fine-Tuning Process")
        trainer.train()
        print("Training Complete")
        model.save_pretrained("./qwen_finetuned_final")
        print("Saved adapters to local directory")
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            print("Error: Hardware memory limit reached")
        else:
            print(f"Error: {e}")