
# =============================================================================
# qmsum HIPASSBERT ABLATION STUDY
# =============================================================================

task="qmsum"

# =============================================================================
# ABLATION STUDY CONFIGURATION
# =============================================================================
# Choose which ablation study to run: "window_size" or "length_ratio"
ABLATION_TYPE="window_size"  # Change to "length_ratio" for length experiments

# Experiment 1: NCLS Window Size Ablation
WINDOW_SIZES=(0 1 3 5)
WINDOW_SIZE_SENT_NUM=64  # Will fall back to 60 if crashes

# Experiment 2: Length/Sent Ratio Ablation
# Format: "max_corpus_length max_corpus_sent_num"
LENGTH_CONFIGS=(
    "64 64"
    "128 32"
    "256 16"
    "512 8"
)

# =============================================================================
# HELPER FUNCTION TO RUN TRAINING AND EVALUATION
# =============================================================================
run_experiment() {
    local exp_suffix=$1
    local max_query_length=$2
    local max_corpus_length=$3
    local max_corpus_sent_num=$4
    local ncls_window_size=$5

    exp_name=$task'-hipassbert_'$exp_suffix
    model_path=$STORAGE_DIR'/models/vault/'$exp_name

    echo "========================================="
    echo "Running experiment: $exp_name"
    echo "Task: $task"
    echo "Model Type: hipassbert"
    echo "Max Query Length: $max_query_length"
    echo "Max Corpus Length: $max_corpus_length"
    echo "Max Corpus Sent Num: $max_corpus_sent_num"
    echo "NCLS Window Size: $ncls_window_size"
    echo "========================================="

    if [[ ! -d $model_path ]]; then
        mkdir -p $model_path
    fi
    export EXP_NAME=$exp_name

    echo "Training HiPassBERT..."
    torchrun --nproc_per_node=4 experiments/train.py \
            --task $task \
            --corpus_file $STORAGE_DIR/datasets/vault/$task/corpus.jsonl \
            --qrels_file $STORAGE_DIR/datasets/vault/$task/qrels/train.tsv \
            --query_file $STORAGE_DIR/datasets/vault/$task/queries.jsonl \
            --streaming False \
            --max_query_length $max_query_length \
            --max_corpus_length $max_corpus_length \
            --max_corpus_sent_num $max_corpus_sent_num \
            --model_type hipassbert \
            --model_name_or_path $STORAGE_DIR/models/longtriever/pretrained/bert-base-uncased \
            --output_dir $model_path \
            --do_train True \
            --num_train_epochs 6 \
            --save_strategy epoch \
            --per_device_train_batch_size 8 \
            --dataloader_drop_last True \
            --fp16 False \
            --learning_rate 1e-4 \
            --overwrite_output_dir True \
            --dataloader_num_workers 16 \
            --disable_tqdm False \
            --report_to comet_ml \
            --run_name $exp_name \
            --logging_steps 100 \
            --ncls_window_size $ncls_window_size \
            --corpus_chunk_size 25000
    
    train_exit_code=$?
    
    if [ $train_exit_code -ne 0 ]; then
        echo "Training failed with exit code $train_exit_code"
        return $train_exit_code
    fi

    echo "Evaluating HiPassBERT..."
    python experiments/evaluate.py \
            --task $task \
            --corpus_file $STORAGE_DIR/datasets/vault/$task/corpus.jsonl \
            --qrels_file $STORAGE_DIR/datasets/vault/$task/qrels/test.tsv \
            --query_file $STORAGE_DIR/datasets/vault/$task/queries.jsonl \
            --streaming False \
            --max_query_length $max_query_length \
            --max_corpus_length $max_corpus_length \
            --max_corpus_sent_num $max_corpus_sent_num \
            --model_type hipassbert \
            --model_name_or_path $model_path \
            --output_dir $model_path \
            --do_train False \
            --num_train_epochs 6 \
            --save_strategy epoch \
            --per_device_train_batch_size 8 \
            --per_device_eval_batch_size 32 \
            --dataloader_drop_last True \
            --fp16 False \
            --learning_rate 1e-4 \
            --overwrite_output_dir True \
            --dataloader_num_workers 16 \
            --disable_tqdm False \
            --report_to comet_ml \
            --run_name $exp_name \
            --logging_steps 100 \
            --ncls_window_size $ncls_window_size \
            --corpus_chunk_size 72
    
    eval_exit_code=$?
    
    if [ $eval_exit_code -ne 0 ]; then
        echo "Evaluation failed with exit code $eval_exit_code"
        return $eval_exit_code
    fi

    echo "Completed experiment: $exp_name"
    echo ""
    return 0
}

# =============================================================================
# RUN ABLATION STUDIES
# =============================================================================

echo "========================================================================"
echo "STARTING ALL ABLATION STUDIES"
echo "========================================================================"
echo ""

# =============================================================================
# ABLATION 1: NCLS WINDOW SIZE
# =============================================================================

echo "Running NCLS Window Size Ablation Study (HiPassBERT on qmsum)"
echo "===================================================================="

# First attempt with sent_num=64
sent_num=$WINDOW_SIZE_SENT_NUM
echo "Attempting experiments with max_corpus_sent_num=$sent_num"
echo ""

all_succeeded=true
for window_size in "${WINDOW_SIZES[@]}"; do
    run_experiment \
        "window${window_size}" \
        64 \
        64 \
        $sent_num \
        $window_size
    
    if [ $? -ne 0 ]; then
        echo "ERROR: Experiment with window_size=$window_size failed!"
        all_succeeded=false
        break
    fi
done

# If any experiment failed, retry all with sent_num=60
if [ "$all_succeeded" = false ]; then
    echo ""
    echo "========================================="
    echo "FALLBACK: Retrying all experiments with max_corpus_sent_num=60"
    echo "========================================="
    echo ""
    
    sent_num=60
    
    for window_size in "${WINDOW_SIZES[@]}"; do
        run_experiment \
            "window${window_size}_fallback" \
            64 \
            64 \
            $sent_num \
            $window_size
        
        if [ $? -ne 0 ]; then
            echo "ERROR: Fallback experiment with window_size=$window_size also failed!"
        fi
    done
fi

echo ""
echo "========================================================================"
echo "Window Size Ablation Complete"
echo "========================================================================"
echo ""

# =============================================================================
# ABLATION 2: LENGTH/SENT RATIO
# =============================================================================

echo "Running Length/Sent Ratio Ablation Study (HiPassBERT on qmsum)"
echo "====================================================================="

for config in "${LENGTH_CONFIGS[@]}"; do
    read -r max_corpus_length max_corpus_sent_num <<< "$config"
    max_query_length=$max_corpus_length
    
    run_experiment \
        "len${max_corpus_length}_sent${max_corpus_sent_num}" \
        $max_query_length \
        $max_corpus_length \
        $max_corpus_sent_num \
        1
done

echo ""
echo "========================================================================"
echo "Length/Sent Ratio Ablation Complete"
echo "========================================================================"
echo ""

# =============================================================================
# SUMMARY
# =============================================================================

echo "========================================================================"
echo "ALL ABLATION STUDIES COMPLETED!"
echo "========================================================================"
echo ""
echo "Completed ablations:"
echo "  1. NCLS Window Size Ablation (window sizes: ${WINDOW_SIZES[@]})"
echo "  2. Length/Sent Ratio Ablation (configs: ${#LENGTH_CONFIGS[@]} total)"
echo ""
echo "All experiments finished!"