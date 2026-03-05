task="hotpotqa"

exp_name=$task'-hipassbert'
model_path=$STORAGE_DIR'/models/vault/'$exp_name
echo $model_path
if [[ ! -d $model_path ]]; then
  mkdir -p $model_path
fi
export EXP_NAME=$exp_name

echo Training HiPassBert on documents.
torchrun --nproc_per_node=4 experiments/train.py \
        --task $task \
        --corpus_file $STORAGE_DIR/datasets/vault/wikipedia/corpus.db \
        --qrels_file $STORAGE_DIR/datasets/vault/$task/qrels/train.tsv \
        --query_file $STORAGE_DIR/datasets/vault/$task/queries.jsonl \
        --streaming True \
        --max_query_length 64 \
        --max_corpus_length 64 \
        --max_corpus_sent_num 100 \
        --model_type hipassbert \
        --model_name_or_path $STORAGE_DIR/models/longtriever/pretrained/bert-base-uncased \
        --output_dir $model_path \
        --do_train True \
        --num_train_epochs 6 \
        --save_strategy epoch \
        --per_device_train_batch_size 10 \
        --dataloader_drop_last True \
        --fp16 False \
        --learning_rate 1e-4 \
        --overwrite_output_dir True \
        --dataloader_num_workers 16 \
        --disable_tqdm False \
        --report_to comet_ml \
        --run_name $exp_name\
        --logging_steps 100 \
        --ncls_window_size 1 \
        --corpus_chunk_size 25000


echo Evaluating HiPassBert.

torchrun --nproc_per_node=4 experiments/evaluate.py \
        --task $task \
        --corpus_file $STORAGE_DIR/datasets/vault/wikipedia/corpus.db \
        --qrels_file $STORAGE_DIR/datasets/vault/$task/qrels/test.tsv \
        --query_file $STORAGE_DIR/datasets/vault/$task/queries.jsonl \
        --streaming True \
        --max_query_length 64 \
        --max_corpus_length 64 \
        --max_corpus_sent_num 100 \
        --model_type hipassbert\
        --model_name_or_path $model_path \
        --output_dir $model_path \
        --do_train False \
        --num_train_epochs 6 \
        --save_strategy epoch \
        --per_device_train_batch_size 10 \
        --per_device_eval_batch_size 32 \
        --dataloader_drop_last True \
        --fp16 False \
        --learning_rate 1e-4 \
        --overwrite_output_dir True \
        --dataloader_num_workers 16 \
        --disable_tqdm False \
        --report_to comet_ml \
        --run_name $exp_name\
        --logging_steps 100 \
        --ncls_window_size 1 \
        --corpus_chunk_size 72


task="nq"

exp_name=$task'-hipassbert'
model_path=$STORAGE_DIR'/models/vault/'$exp_name
echo $model_path
if [[ ! -d $model_path ]]; then
  mkdir -p $model_path
fi
export EXP_NAME=$exp_name

echo Training HiPassBert on documents.
torchrun --nproc_per_node=4 experiments/train.py \
        --task $task \
        --corpus_file $STORAGE_DIR/datasets/vault/wikipedia/corpus.db \
        --qrels_file $STORAGE_DIR/datasets/vault/$task/qrels/train.tsv \
        --query_file $STORAGE_DIR/datasets/vault/$task/queries.jsonl \
        --streaming True \
        --max_query_length 64 \
        --max_corpus_length 64 \
        --max_corpus_sent_num 160 \
        --model_type hipassbert \
        --model_name_or_path $STORAGE_DIR/models/longtriever/pretrained/bert-base-uncased \
        --output_dir $model_path \
        --do_train True \
        --num_train_epochs 6 \
        --save_strategy epoch \
        --per_device_train_batch_size 6 \
        --dataloader_drop_last True \
        --fp16 False \
        --learning_rate 1e-4 \
        --overwrite_output_dir True \
        --dataloader_num_workers 16 \
        --disable_tqdm False \
        --report_to comet_ml \
        --run_name $exp_name\
        --logging_steps 100 \
        --ncls_window_size 1 \
        --corpus_chunk_size 25000


echo Evaluating HiPassBert.

python experiments/evaluate.py \
        --task $task \
        --corpus_file $STORAGE_DIR/datasets/vault/wikipedia/corpus.db \
        --qrels_file $STORAGE_DIR/datasets/vault/$task/qrels/test.tsv \
        --query_file $STORAGE_DIR/datasets/vault/$task/queries.jsonl \
        --streaming True \
        --max_query_length 64 \
        --max_corpus_length 64 \
        --max_corpus_sent_num 160 \
        --model_type hipassbert\
        --model_name_or_path $model_path \
        --output_dir $model_path \
        --do_train False \
        --num_train_epochs 6 \
        --save_strategy epoch \
        --per_device_train_batch_size 6 \
        --per_device_eval_batch_size 32 \
        --dataloader_drop_last True \
        --fp16 False \
        --learning_rate 1e-4 \
        --overwrite_output_dir False \
        --dataloader_num_workers 16 \
        --disable_tqdm False \
        --report_to comet_ml \
        --run_name $exp_name\
        --logging_steps 100 \
        --ncls_window_size 1 \
        --corpus_chunk_size 72


task="msmarco"

exp_name=$task'-hipassbert'
model_path=$STORAGE_DIR'/models/vault/'$exp_name
echo $model_path
if [[ ! -d $model_path ]]; then
  mkdir -p $model_path
fi
export EXP_NAME=$exp_name

echo Training HiPassBert on documents.
torchrun --nproc_per_node=4 experiments/train.py \
        --task $task \
        --corpus_file $STORAGE_DIR/datasets/vault/$task/corpus.jsonl \
        --qrels_file $STORAGE_DIR/datasets/vault/$task/qrels/train.tsv \
        --query_file $STORAGE_DIR/datasets/vault/$task/queries.jsonl \
        --streaming False \
        --max_query_length 64 \
        --max_corpus_length 64 \
        --max_corpus_sent_num 100 \
        --model_type hipassbert \
        --model_name_or_path $STORAGE_DIR/models/longtriever/pretrained/bert-base-uncased \
        --output_dir $model_path \
        --do_train True \
        --num_train_epochs 6 \
        --save_strategy epoch \
        --per_device_train_batch_size 6 \
        --dataloader_drop_last True \
        --fp16 False \
        --learning_rate 1e-4 \
        --overwrite_output_dir True \
        --dataloader_num_workers 16 \
        --disable_tqdm False \
        --report_to comet_ml \
        --run_name $exp_name\
        --logging_steps 10 \
        --ncls_window_size 1 \
        --corpus_chunk_size 25000


echo Evaluating HiPassBert.

torchrun --nproc_per_node=4 experiments/evaluate.py \
        --task $task \
        --corpus_file $STORAGE_DIR/datasets/vault/$task/corpus.jsonl \
        --qrels_file $STORAGE_DIR/datasets/vault/$task/qrels/test.tsv \
        --query_file $STORAGE_DIR/datasets/vault/$task/queries.jsonl \
        --streaming False \
        --max_query_length 64 \
        --max_corpus_length 64 \
        --max_corpus_sent_num 100 \
        --model_type hipassbert\
        --model_name_or_path $model_path \
        --output_dir $model_path \
        --do_train False \
        --num_train_epochs 6 \
        --save_strategy epoch \
        --per_device_train_batch_size 10 \
        --per_device_eval_batch_size 32 \
        --dataloader_drop_last True \
        --fp16 False \
        --learning_rate 1e-4 \
        --overwrite_output_dir True \
        --dataloader_num_workers 16 \
        --disable_tqdm False \
        --report_to comet_ml \
        --run_name $exp_name\
        --logging_steps 100 \
        --ncls_window_size 1 \
        --corpus_chunk_size 72

task="summscreen"
exp_name=$task'-hipassbert'

model_path=$STORAGE_DIR'/models/vault/'$exp_name
echo $model_path
if [[ ! -d $model_path ]]; then
  mkdir -p $model_path
fi
export EXP_NAME=$exp_name

echo Training HiPassBert on documents.
torchrun --nproc_per_node=4 experiments/train.py \
        --task $task \
        --corpus_file $STORAGE_DIR/datasets/vault/$task/corpus.jsonl \
        --qrels_file $STORAGE_DIR/datasets/vault/$task/qrels/train.tsv \
        --query_file $STORAGE_DIR/datasets/vault/$task/queries.jsonl \
        --streaming False \
        --max_query_length 64 \
        --max_corpus_length 64 \
        --max_corpus_sent_num 60 \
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
        --run_name $exp_name\
        --logging_steps 100 \
        --ncls_window_size 1 \
        --corpus_chunk_size 25000

echo Evaluating HiPassBert.
python experiments/evaluate.py \
        --task $task \
        --corpus_file $STORAGE_DIR/datasets/vault/$task/corpus.jsonl \
        --qrels_file $STORAGE_DIR/datasets/vault/$task/qrels/test.tsv \
        --query_file $STORAGE_DIR/datasets/vault/$task/queries.jsonl \
        --streaming False \
        --max_query_length 64 \
        --max_corpus_length 64 \
        --max_corpus_sent_num 70 \
        --model_type hipassbert\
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
        --run_name $exp_name\
        --logging_steps 100 \
        --ncls_window_size 1 \
        --corpus_chunk_size 72



task="gov-report"
exp_name=$task'-hipassbert'

model_path=$STORAGE_DIR'/models/vault/'$exp_name
echo $model_path
if [[ ! -d $model_path ]]; then
  mkdir -p $model_path
fi
export EXP_NAME=$exp_name

echo Training HiPassBert on documents.
torchrun --nproc_per_node=4 experiments/train.py \
        --task $task \
        --corpus_file $STORAGE_DIR/datasets/vault/$task/corpus.jsonl \
        --qrels_file $STORAGE_DIR/datasets/vault/$task/qrels/train.tsv \
        --query_file $STORAGE_DIR/datasets/vault/$task/queries.jsonl \
        --streaming False \
        --max_query_length 64 \
        --max_corpus_length 64 \
        --max_corpus_sent_num 70 \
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
        --run_name $exp_name\
        --logging_steps 100 \
        --ncls_window_size 1 \
        --corpus_chunk_size 25000

echo Evaluating HiPassBert.
python experiments/evaluate.py \
        --task $task \
        --corpus_file $STORAGE_DIR/datasets/vault/$task/corpus.jsonl \
        --qrels_file $STORAGE_DIR/datasets/vault/$task/qrels/test.tsv \
        --query_file $STORAGE_DIR/datasets/vault/$task/queries.jsonl \
        --streaming False \
        --max_query_length 64 \
        --max_corpus_length 64 \
        --max_corpus_sent_num 70 \
        --model_type hipassbert\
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
        --run_name $exp_name\
        --logging_steps 100 \
        --ncls_window_size 1 \
        --corpus_chunk_size 72



task="qmsum"
exp_name=$task'-hipassbert'

model_path=$STORAGE_DIR'/models/vault/'$exp_name
echo $model_path
if [[ ! -d $model_path ]]; then
  mkdir -p $model_path
fi
export EXP_NAME=$exp_name

echo Training HiPassBert on documents.
torchrun --nproc_per_node=4 experiments/train.py \
        --task $task \
        --corpus_file $STORAGE_DIR/datasets/vault/$task/corpus.jsonl \
        --qrels_file $STORAGE_DIR/datasets/vault/$task/qrels/train.tsv \
        --query_file $STORAGE_DIR/datasets/vault/$task/queries.jsonl \
        --streaming False \
        --max_query_length 64 \
        --max_corpus_length 64 \
        --max_corpus_sent_num 70 \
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
        --run_name $exp_name\
        --logging_steps 100 \
        --ncls_window_size 1 \
        --corpus_chunk_size 25000

echo Evaluating HiPassBert.
python experiments/evaluate.py \
        --task $task \
        --corpus_file $STORAGE_DIR/datasets/vault/$task/corpus.jsonl \
        --qrels_file $STORAGE_DIR/datasets/vault/$task/qrels/test.tsv \
        --query_file $STORAGE_DIR/datasets/vault/$task/queries.jsonl \
        --streaming False \
        --max_query_length 64 \
        --max_corpus_length 64 \
        --max_corpus_sent_num 70 \
        --model_type hipassbert\
        --model_name_or_path $STORAGE_DIR'/models/vault/gov-report-hipassbert' \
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
        --run_name $exp_name\
        --logging_steps 100 \
        --ncls_window_size 1 \
        --corpus_chunk_size 72