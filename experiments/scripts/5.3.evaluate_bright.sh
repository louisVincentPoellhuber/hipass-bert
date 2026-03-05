#!/bin/bash

python preprocessing/bright.py --datapath $STORAGE_DIR/datasets/vault --overwrite False

Base model trained on NQ
base_model=$STORAGE_DIR/models/vault/nq-hipassbert

# BRIGHT dataset subsets
datasets=("aops" "biology" "earth_science" "economics" "leetcode" "pony" "psychology" "robotics" "stackoverflow" "sustainable_living" "theoremqa_questions" "theoremqa_theorems")

# Loop through each BRIGHT dataset
for dataset in "${datasets[@]}"; do
    task="bright_${dataset}"
    output_dir=$STORAGE_DIR/models/vault/nq-hipassbert/bright_${dataset}

    echo "================================="
    echo "Evaluating on BRIGHT dataset: ${dataset}"
    echo "Task: ${task}"
    echo "Output directory: ${output_dir}"
    echo "================================="

    # Create output directory if it doesn't exist
    if [[ ! -d $output_dir ]]; then
        mkdir -p $output_dir
    fi

    # Set experiment name for logging
    export EXP_NAME=${task}_eval

    # Run evaluation
    python experiments/evaluate.py \
        --task $task \
        --corpus_file $STORAGE_DIR/datasets/vault/bright_${dataset}/corpus.jsonl \
        --qrels_file $STORAGE_DIR/datasets/vault/bright_${dataset}/qrels/test.tsv \
        --query_file $STORAGE_DIR/datasets/vault/bright_${dataset}/queries.jsonl \
        --streaming False \
        --max_query_length 64 \
        --max_corpus_length 64 \
        --max_corpus_sent_num 160 \
        --model_type hipassbert \
        --model_name_or_path $base_model \
        --output_dir $output_dir \
        --do_train False \
        --per_device_eval_batch_size 32 \
        --dataloader_drop_last True \
        --fp16 False \
        --overwrite_output_dir False \
        --dataloader_num_workers 16 \
        --disable_tqdm False \
        --report_to comet_ml \
        --run_name bright_${dataset}_eval \
        --ncls_window_size 1 \
        --nosummary_fct wikipedia \
        --corpus_chunk_size 25000

    echo "Completed evaluation for ${dataset}"
    echo ""
done


base_model=$STORAGE_DIR/models/vault/nq-bert

# BRIGHT dataset subsets
datasets=("aops" "biology" "earth_science" "economics" "leetcode" "pony" "psychology" "robotics" "stackoverflow" "sustainable_living" "theoremqa_questions" "theoremqa_theorems")

# Loop through each BRIGHT dataset
for dataset in "${datasets[@]}"; do
    task="bright_${dataset}"
    output_dir=$STORAGE_DIR/models/vault/nq-bert/bright_${dataset}

    echo "================================="
    echo "Evaluating on BRIGHT dataset: ${dataset}"
    echo "Task: ${task}"
    echo "Output directory: ${output_dir}"
    echo "================================="

    # Create output directory if it doesn't exist
    if [[ ! -d $output_dir ]]; then
        mkdir -p $output_dir
    fi

    # Set experiment name for logging
    export EXP_NAME=${task}_eval

    # Run evaluation
    python experiments/evaluate.py \
        --task $task \
        --corpus_file $STORAGE_DIR/datasets/vault/bright_${dataset}/corpus.jsonl \
        --qrels_file $STORAGE_DIR/datasets/vault/bright_${dataset}/qrels/test.tsv \
        --query_file $STORAGE_DIR/datasets/vault/bright_${dataset}/queries.jsonl \
        --streaming False \
        --max_query_length 64 \
        --max_corpus_length 64 \
        --max_corpus_sent_num 160 \
        --model_type bert \
        --model_name_or_path $base_model \
        --output_dir $output_dir \
        --do_train False \
        --per_device_eval_batch_size 32 \
        --dataloader_drop_last True \
        --fp16 False \
        --overwrite_output_dir False \
        --dataloader_num_workers 16 \
        --disable_tqdm False \
        --report_to comet_ml \
        --run_name bright_${dataset}_eval \
        --ncls_window_size 1 \
        --nosummary_fct wikipedia \
        --corpus_chunk_size 25000

    echo "Completed evaluation for ${dataset}"
    echo ""
done



Base model trained on NQ
base_model=$STORAGE_DIR/models/vault/msmarco-hipassbert

# BRIGHT dataset subsets
datasets=("aops" "biology" "earth_science" "economics" "leetcode" "pony" "psychology" "robotics" "stackoverflow" "sustainable_living" "theoremqa_questions" "theoremqa_theorems")

# Loop through each BRIGHT dataset
for dataset in "${datasets[@]}"; do
    task="bright_${dataset}"
    output_dir=$STORAGE_DIR/models/vault/msmarco-hipassbert/bright_${dataset}

    echo "================================="
    echo "Evaluating on BRIGHT dataset: ${dataset}"
    echo "Task: ${task}"
    echo "Output directory: ${output_dir}"
    echo "================================="s

    # Create output directory if it doesn't exist
    if [[ ! -d $output_dir ]]; then
        mkdir -p $output_dir
    fi

    # Set experiment name for logging
    export EXP_NAME=${task}_eval

    # Run evaluation
    python experiments/evaluate.py \
        --task $task \
        --corpus_file $STORAGE_DIR/datasets/vault/bright_${dataset}/corpus.jsonl \
        --qrels_file $STORAGE_DIR/datasets/vault/bright_${dataset}/qrels/test.tsv \
        --query_file $STORAGE_DIR/datasets/vault/bright_${dataset}/queries.jsonl \
        --streaming False \
        --max_query_length 64 \
        --max_corpus_length 64 \
        --max_corpus_sent_num 160 \
        --model_type hipassbert \
        --model_name_or_path $base_model \
        --output_dir $output_dir \
        --do_train False \
        --per_device_eval_batch_size 32 \
        --dataloader_drop_last True \
        --fp16 False \
        --overwrite_output_dir False \
        --dataloader_num_workers 16 \
        --disable_tqdm False \
        --report_to comet_ml \
        --run_name bright_${dataset}_eval \
        --ncls_window_size 1 \
        --nosummary_fct wikipedia \
        --corpus_chunk_size 25000

    echo "Completed evaluation for ${dataset}"
    echo ""
done



echo "All BRIGHT dataset evaluations completed!"
