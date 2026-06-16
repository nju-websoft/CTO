from dataset import TransCoder, HumanEvalX, write_jsonl, stream_jsonl
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, GenerationConfig
from tqdm import tqdm
import torch
import os
from vllm import LLM, SamplingParams
import re

def generate_prompt_humaneval(src_lang, src_code, tgt_lang, tgt_declaration):
    text = f"An AI tool that translate codes. \n### Input {src_lang}:\n ```{src_lang}\n{src_code}```\n ### Output:\n ```{tgt_lang}\n{tgt_declaration}"
    return text


def load_model(model_path):
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path, device_map='auto')
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    return model, tokenizer

def load_dataset(dataset_name, src_lang, tgt_lang):
    if dataset_name == 'transcoder':
        dataset = TransCoder()
    
    elif dataset_name == 'humanevalx':
        dataset = HumanEvalX()
    
    dataset.dataset_test_reader(src_lang, tgt_lang)
    return dataset

def generation(model, tokenizer, dataset, generation_config):
    encoder_inputs = dataset.test_dataset_encoder
    decoder_inputs = dataset.test_dataset_decoder
    translations = []
    tokenizer.padding_side = "left"
    for id, encoder_input in tqdm(encoder_inputs.items(), desc="Processing prompts", unit="batch"):
        encoder_input_ids = tokenizer(encoder_input, return_tensors="pt", padding=True, truncation=True).input_ids.to('cuda')
        if decoder_inputs:
            decoder_input_ids = tokenizer(decoder_inputs[id], return_tensors="pt", padding=True, truncation=True, add_special_tokens=False).input_ids.to('cuda')
            decoder_input_ids = decoder_input_ids[:, :-1]
            with torch.no_grad():
                generated_ids = model.generate(encoder_input_ids, decoder_input_ids=decoder_input_ids, generation_config=generation_config)
        else:
            with torch.no_grad():
                generated_ids = model.generate(encoder_input_ids, generation_config=generation_config)
        
        generation = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
        line = {
            'id': id,
            'generation': generation
        }
        translations.append(line) 
    
    return translations

def llama_main(model_path, dataset_name, src_lang, tgt_lang, sample_k, save_path):
    
    dataset = load_dataset(dataset_name, src_lang, tgt_lang)
    prompts = []
    if dataset_name == 'humanevalx':
        encoder_inputs = dataset.test_dataset_encoder
        decoder_inputs = dataset.test_dataset_decoder
        
        for id, encoder_input in tqdm(encoder_inputs.items(), desc="Processing prompts", unit="batch"):
            decoder_input = decoder_inputs[id]
            prompt = generate_prompt_humaneval(src_lang, encoder_input, tgt_lang, decoder_input)
            prompts.append(prompt)
    elif dataset_name == 'transcoder':
        encoder_inputs = dataset.test_dataset_encoder
        for id, encoder_input in tqdm(encoder_inputs.items(), desc="Processing prompts", unit="batch"):
            if tgt_lang == 'java' and 'CodeLlama-7b-hf' in model_path:
                prompt = generate_prompt_humaneval(src_lang, encoder_input, tgt_lang, '\nclass GFG {')
            else:
                prompt = generate_prompt_humaneval(src_lang, encoder_input, tgt_lang, '')
            prompts.append(prompt)
    if os.path.exists(save_path):
        translations = [line for line in stream_jsonl(save_path)]
    else:
        
        sampling_params = SamplingParams(temperature=0, max_tokens=2048)
        # llm = LLM(model=model, dtype=torch.bfloat16, gpu_memory_utilization=0.6)
        llm = LLM(model=model_path, max_model_len=2048, gpu_memory_utilization=0.6)
        completions = llm.generate(prompts, sampling_params)
        
        translations = []
        print("Generating...")
        for i, (output, idx) in enumerate(zip(completions, encoder_inputs.keys())):
            prompt_temp = output.prompt
            generated_text = output.outputs[0].text
            if 'llama' or 'Qwen2.5' in model_path:
                prefix = prompt_temp.split(f'```{tgt_lang}')[-1]
                extracted_code = prefix + generated_text.split('```')[0]
            else:
                match_string = re.findall(r'```(\w+)([\s\S]*?)```', generated_text)
                try:
                    extracted_code = match_string[0][1]
                except:
                    extracted_code = ''
            line = {
                'id': idx,
                'generation': extracted_code
            }
            translations.append(line) 
        write_jsonl(save_path, translations)
    
    samples = dataset.prepare_generation_samples(save_path)
    results = dataset.compute_ca(samples)
    write_jsonl(save_path.replace('.jsonl', '_exec.jsonl'), results)
    
    passed = 0
    compile_errors = 0
    wrong_answers = 0
    others = 0
    for r in results:
        result = r['result']
        if result['exec_result'] == 'passed':
            passed += 1
        elif 'compile error' in result['exec_result'] or 'compilation error' in result['exec_result']:
            compile_errors += 1
        elif 'wrong answer' in result['exec_result']:
            wrong_answers += 1
        else:
            others += 1

    print(f"Passed: {passed}")
    print(f"Compile Errors: {compile_errors}")
    print(f"Wrong Answer: {wrong_answers}")
    print(f"Other Errors: {others}")
    print("CA: " + str(passed / len(results) * 100) + "%")

