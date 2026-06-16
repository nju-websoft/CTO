basedir="<BASEDIR HERE>"
pairs=("python_java" "python_cpp" "cpp_java" "cpp_python" "java_python")
for pair in "${pairs[@]}"; do
    nproc_per_node=1
    NPROC_PER_NODE=$nproc_per_node \
    swift sft \
        --model Qwen/Qwen3-Embedding-0.6B \
        --task_type embedding \
        --model_type qwen3_emb \
        --train_type full \
        --dataset ${basedir}/data/reward_data/python_cpp.jsonl \
        --split_dataset_ratio 0.05 \
        --eval_strategy steps \
        --output_dir ${basedir}/saved_model/${pair} \
        --eval_steps 20 \
        --num_train_epochs 5 \
        --save_strategy epoch \
        --save_only_model true \
        --per_device_train_batch_size 4 \
        --per_device_eval_batch_size 4 \
        --gradient_accumulation_steps 32 \
        --learning_rate 6e-6 \
        --loss_type infonce \
        --label_names labels \
        --dataloader_drop_last true
done