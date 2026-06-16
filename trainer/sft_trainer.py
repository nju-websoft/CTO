from dataset import XLCost
from transformers import AutoTokenizer,AutoModelForSeq2SeqLM, DataCollatorForSeq2Seq, Seq2SeqTrainingArguments, Seq2SeqTrainer
from datasets import Dataset
import numpy as np
import evaluate
from trl import DataCollatorForCompletionOnlyLM, SFTConfig
import os

def process_dataset_fort5(example, tokenizer, max_length=512):
    output_texts = []
    responses = []
    for i in range(len(example['src_code'])):
        text = example['src_code'][i]
        response = example['tgt_code'][i]
        output_texts.append(text)
        responses.append(response)
    
    inputs = output_texts
    targets = responses
    
    model_inputs = tokenizer(inputs, max_length=max_length, padding="max_length", truncation=True)
    labels = tokenizer(targets, max_length=max_length, padding="max_length", truncation=True)
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

def sft_train(model_path, src_lang, tgt_lang, output_dir, max_length=512):
    
    dataset = XLCost()
    dataset.dataset_train_reader(src_lang, tgt_lang)
    train_dataset = [line for id, line in dataset.train_dataset.items()]
    valid_dataset = [line for id, line in dataset.valid_dataset.items()]
    train_dataset = Dataset.from_list(train_dataset)
    valid_dataset = Dataset.from_list(valid_dataset)

    train_dataset = train_dataset.select(range(100))
    valid_dataset = valid_dataset.select(range(100))
    
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    train_dataset = train_dataset.map(
        process_dataset_fort5, 
        batched=True,
        remove_columns=['tgt_code', 'tgt_lang', 'src_code', 'src_lang'],
        fn_kwargs={"tokenizer": tokenizer, "max_length": max_length}
    )
    valid_dataset = valid_dataset.map(
        process_dataset_fort5, 
        batched=True,
        remove_columns=['tgt_code', 'tgt_lang', 'src_code', 'src_lang'],
        fn_kwargs={"tokenizer": tokenizer, "max_length": max_length}
    )
    
    base_model = AutoModelForSeq2SeqLM.from_pretrained(model_path, device_map='auto')
    
    def compute_metrics(eval_pred):
        predictions, labels = eval_pred

        predictions = np.where(predictions != -100, predictions, tokenizer.pad_token_id)
        decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
        
        assert isinstance(decoded_preds, list)
        assert isinstance(decoded_labels, list)
        bleu = evaluate.load("bleu")
        result = bleu.compute(predictions=decoded_preds, references=[[label] for label in decoded_labels])
        return {"bleu": result["bleu"]}
    
    
    collator = DataCollatorForSeq2Seq(tokenizer, base_model)
    training_args = Seq2SeqTrainingArguments(
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=16,
        max_grad_norm= 0.3,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        greater_is_better=True,
        metric_for_best_model="bleu",
        num_train_epochs=10, 
        learning_rate=5e-5,
        save_total_limit=3,
        logging_steps=10,
        output_dir=output_dir,
        optim="paged_adamw_32bit",
        lr_scheduler_type="cosine",
        warmup_ratio=0.2,
        predict_with_generate=True,
        generation_max_length=512
    )
    trainer = Seq2SeqTrainer(
        base_model,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        tokenizer=tokenizer,
        data_collator=collator,
        compute_metrics=compute_metrics,
        args=training_args,
    )
    
    trainer.train() 
    trainer.save_model(output_dir)
    output_dir = os.path.join(output_dir, "final_checkpoint")
    trainer.model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)


