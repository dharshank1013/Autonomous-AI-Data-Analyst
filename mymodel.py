import os
import warnings
import torch
import intel_extension_for_pytorch as ipex 
from transformers import AutoTokenizer, AutoModelForCausalLM
import transformers
from peft import PeftModel 

warnings.filterwarnings('ignore')

# Runtime Monkey Patch: Fixes Rotary Positional Embedding stability for Qwen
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

class QwenDataAnalyst:
    def __init__(self):
        # Hardware Check: Default to Intel XPU, fallback to CPU
        self.device = "xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu"
        print(f"Initializing AI Engine on: {self.device}")
        
        base_dir = os.path.dirname(os.path.abspath(__file__))
        hf_model_id = "Qwen/Qwen2.5-Coder-3B-Instruct"
        
        self.tokenizer = AutoTokenizer.from_pretrained(hf_model_id, trust_remote_code=False)
        
        # Load Base Model in BF16 for maximum Intel XPU compatibility
        print("Loading Base Model in Native BF16 Precision")
        base_model = AutoModelForCausalLM.from_pretrained(
            hf_model_id,
            torch_dtype=torch.bfloat16, 
            trust_remote_code=False
        ).to(self.device)

        # Merge custom Fine-Tuned LoRA adapters if they exist
        adapter_path = os.path.join(base_dir, "qwen_finetuned_final")
        if os.path.exists(adapter_path):
            print("Merging custom LoRA adapters")
            self.model = PeftModel.from_pretrained(base_model, adapter_path)
        else:
            print("Using Base Model (No adapters found)")
            self.model = base_model
            
        self.model.eval()

    def generate_code(self, prompt_text):
        inputs = self.tokenizer(prompt_text, return_tensors="pt").to(self.device)
        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=250,
                do_sample=False
            )
        input_length = inputs['input_ids'].shape[1]
        return self.tokenizer.decode(output[0][input_length:], skip_special_tokens=True).strip()