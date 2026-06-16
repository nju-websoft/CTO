import os
import torch

from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel,AutoPeftModelForCausalLM


def merge_peft_adapter(
    adapter_dir: str = '', 
    output_dir: str = ''
    ):
    torch.cuda.empty_cache()
    model = AutoPeftModelForCausalLM.from_pretrained(adapter_dir, device_map="cpu", torch_dtype=torch.bfloat16)
    model = model.merge_and_unload()

    tokenizer = AutoTokenizer.from_pretrained(adapter_dir)
    output_dir = os.path.join(output_dir, 'final_checkpoint')
    model.save_pretrained(output_dir, safe_serialization=True)
    tokenizer.save_pretrained(output_dir)

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Description of your program')
    parser.add_argument('--adapter_dir', type=str, default='', help='Base model path.')
    parser.add_argument('--output_dir', type=str, default='', help='Output dir path.')
    args = parser.parse_args()
    
    merge_peft_adapter(
        adapter_dir = args.adapter_dir,
        output_dir = args.output_dir
    )