import os
import torch

from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments,BitsAndBytesConfig
from datasets import load_dataset
from trl import SFTTrainer, DataCollatorForCompletionOnlyLM, SFTConfig 
from peft import AutoPeftModelForCausalLM, LoraConfig, get_peft_model, prepare_model_for_kbit_training

from utils import find_all_linear_names, print_trainable_parameters
import data_utils
import fire


def formatting_prompts_func(example):
    output_texts = []
    for i in range(len(example['src_code'])):
        text = f"An AI tool that translate codes.\n### Input: {example['src_lang'][i]}:\n ```{example['src_lang'][i]}\n{example['src_code'][i]}```\n ### Output:\n ```{example['tgt_lang'][i]}\n{example['tgt_code'][i]}```"
        output_texts.append(text)
    
    return output_texts

def sft_train(
    model_name: str = '',
    output_dir: str = '',
    dataset_path: str = '',
    use_bnb: bool = False
    ):

    dataset = data_utils.read_dataset_for_sft_xlcost(dataset_path)['train']

    if use_bnb:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

        base_model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16, quantization_config=bnb_config)
        base_model.config.use_cache = False
        base_model = prepare_model_for_kbit_training(base_model)
    else:
        base_model = AutoModelForCausalLM.from_pretrained(model_name, device_map='auto')
        base_model.config.use_cache = False
    
    if 'qwen' in model_name:
        tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side = "right", trust_remote_code = True)
        tokenizer.pad_token = '<|extra_0|>'
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"

    peft_config = LoraConfig(
        r=128,
        lora_alpha=16,
        target_modules=find_all_linear_names(base_model),
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    base_model = get_peft_model(base_model, peft_config)
    print_trainable_parameters(base_model)
    
    # Parameters for training arguments details => https://github.com/huggingface/transformers/blob/main/src/transformers/training_args.py#L158
    training_args = SFTConfig(
        per_device_train_batch_size=1,
        gradient_accumulation_steps=64,
        # gradient_checkpointing =True,
        max_grad_norm= 0.3,
        num_train_epochs=3, 
        learning_rate=3e-5,
        # bf16=True,
        save_total_limit=3,
        logging_steps=10,
        output_dir=output_dir,
        optim="paged_adamw_32bit",
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        max_seq_length=1024,
    )

    response_template = "### Output:"
    collator = DataCollatorForCompletionOnlyLM(instruction_template=None, response_template=response_template, tokenizer=tokenizer)

    trainer = SFTTrainer(
        base_model,
        train_dataset=dataset,
        tokenizer=tokenizer,
        formatting_func=formatting_prompts_func,
        data_collator=collator,
        args=training_args
    )

    trainer.train() 
    trainer.save_model(output_dir)

    output_dir = os.path.join(output_dir, "final_checkpoint")
    trainer.model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Description of your program')
    parser.add_argument('--model_name_or_path', type=str, default='', help='Base model path.')
    parser.add_argument('--output_dir', type=str, default='', help='Output dir path.')
    parser.add_argument('--dataset_path', type=str, default='', help='Dataset path.')
    args = parser.parse_args()
    
    sft_train(
        model_name = args.model_name_or_path,
        output_dir = args.output_dir,
        dataset_path = args.dataset_path,
    )
    