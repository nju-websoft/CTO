from dataset import TransCoder, HumanEvalX, write_jsonl, stream_jsonl
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, GenerationConfig
from tqdm import tqdm
import torch
import os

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
        # encoder_input = f'Translate {dataset.src_lang} to {dataset.tgt_lang}:'
        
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

def main(model_path, dataset_name, src_lang, tgt_lang, sample_k, save_path):
    
    dataset = load_dataset(dataset_name, src_lang, tgt_lang)
    if sample_k == 10:
        generation_config = GenerationConfig(
            num_return_sequences=sample_k,
            max_length=512,
            do_sample=True,
            temperature=0.9
        )
    else:
        generation_config = GenerationConfig(
            max_length=512,
            do_sample=False
        )
    if os.path.exists(save_path):
        translations = [line for line in stream_jsonl(save_path)]
    else:
        model, tokenizer = load_model(model_path)
        translations = generation(model, tokenizer, dataset, generation_config)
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
        elif 'compile error' in result['exec_result']:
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

def cal_codebleu(dataset_name, src_lang, tgt_lang, save_path):
    dataset = load_dataset(dataset_name, src_lang, tgt_lang)
    dataset.dataset_test_reader(src_lang, tgt_lang)
    dataset.compute_codebleu(save_path)
    