task="hotpotqa"

exp_name=$task'-bert'
model_path=$STORAGE_DIR'/models/vault/'$exp_name
echo $model_path
if [[ ! -d $model_path ]]; then
  mkdir -p $model_path
fi
export EXP_NAME=$exp_name


echo Training on documents.
torchrun --nproc_per_node=4 experiments/train.py \
        --task $task \
        --corpus_file $STORAGE_DIR/datasets/vault/wikipedia/corpus.db \
        --qrels_file $STORAGE_DIR/datasets/vault/$task/qrels/train.tsv \
        --query_file $STORAGE_DIR/datasets/vault/$task/queries.jsonl \
        --streaming True \
        --max_query_length 512 \
        --max_corpus_length 512 \
        --model_type bert\
        --model_name_or_path bert-base-uncased \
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
        --logging_steps 100 

echo Evaluating.
python experiments/evaluate.py \
        --task $task \
        --corpus_file $STORAGE_DIR/datasets/vault/wikipedia/corpus.db \
        --qrels_file $STORAGE_DIR/datasets/vault/$task/qrels/test.tsv \
        --query_file $STORAGE_DIR/datasets/vault/$task/queries.jsonl \
        --max_query_length 512 \
        --max_corpus_length 512 \
        --model_type bert\
        --model_name_or_path $model_path \
        --output_dir $model_path \
        --do_train False \
        --num_train_epochs 3 \
        --save_strategy epoch \
        --per_device_train_batch_size 10 \
        --per_device_eval_batch_size 10 \
        --dataloader_drop_last True \
        --fp16 False \
        --learning_rate 1e-4 \
        --overwrite_output_dir True \
        --dataloader_num_workers 16 \
        --disable_tqdm False \
        --report_to comet_ml \
        --run_name $exp_name\
        --logging_steps 100

task="nq"

exp_name=$task'-bert-TEST'
model_path=$STORAGE_DIR'/models/vault/'$exp_name
echo $model_path
if [[ ! -d $model_path ]]; then
  mkdir -p $model_path
fi
export EXP_NAME=$exp_name


echo Training on documents.
torchrun --nproc_per_node=4 experiments/train.py \
        --task $task \
        --corpus_file $STORAGE_DIR/datasets/vault/wikipedia/corpus.db \
        --qrels_file $STORAGE_DIR/datasets/vault/$task/qrels/train.tsv \
        --query_file $STORAGE_DIR/datasets/vault/$task/queries.jsonl \
        --streaming True \
        --max_query_length 512 \
        --max_corpus_length 512 \
        --model_type bert\
        --model_name_or_path bert-base-uncased \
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
        --logging_steps 100 

echo Evaluating.
python experiments/evaluate.py \
        --task $task \
        --corpus_file $STORAGE_DIR/datasets/vault/wikipedia/corpus.db \
        --qrels_file $STORAGE_DIR/datasets/vault/$task/qrels/test.tsv \
        --query_file $STORAGE_DIR/datasets/vault/$task/queries.jsonl \
        --max_query_length 512 \
        --max_corpus_length 512 \
        --model_type bert\
        --model_name_or_path $model_path \
        --output_dir $model_path \
        --do_train False \
        --num_train_epochs 3 \
        --save_strategy epoch \
        --per_device_train_batch_size 10 \
        --per_device_eval_batch_size 10 \
        --dataloader_drop_last True \
        --fp16 False \
        --learning_rate 1e-4 \
        --overwrite_output_dir True \
        --dataloader_num_workers 16 \
        --disable_tqdm False \
        --report_to comet_ml \
        --run_name $exp_name\
        --logging_steps 100



task="msmarco"

exp_name=$task'-bert'
model_path=$STORAGE_DIR'/models/vault/'$exp_name
echo $model_path
if [[ ! -d $model_path ]]; then
  mkdir -p $model_path
fi
export EXP_NAME=$exp_name


echo Training on documents.
torchrun --nproc_per_node=4 experiments/train.py \
        --task $task \
        --corpus_file $STORAGE_DIR/datasets/vault/$task/corpus.jsonl \
        --qrels_file $STORAGE_DIR/datasets/vault/$task/qrels/train.tsv \
        --query_file $STORAGE_DIR/datasets/vault/$task/queries.jsonl \
        --streaming False \
        --max_query_length 512 \
        --max_corpus_length 512 \
        --model_type bert\
        --model_name_or_path bert-base-uncased \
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
        --logging_steps 100 

echo Evaluating.
python experiments/evaluate.py \
        --task $task \
        --corpus_file $STORAGE_DIR/datasets/vault/$task/corpus.jsonl \
        --qrels_file $STORAGE_DIR/datasets/vault/$task/qrels/test.tsv \
        --query_file $STORAGE_DIR/datasets/vault/$task/queries.jsonl \
        --max_query_length 512 \
        --max_corpus_length 512 \
        --model_type bert\
        --model_name_or_path $model_path \
        --output_dir $model_path \
        --do_train False \
        --num_train_epochs 3 \
        --save_strategy epoch \
        --per_device_train_batch_size 10 \
        --per_device_eval_batch_size 10 \
        --dataloader_drop_last True \
        --fp16 False \
        --learning_rate 1e-4 \
        --overwrite_output_dir True \
        --dataloader_num_workers 16 \
        --disable_tqdm False \
        --report_to comet_ml \
        --run_name $exp_name\
        --logging_steps 100

task="summscreen"
exp_name=$task'-bert'
model_path=$STORAGE_DIR'/models/vault/'$exp_name
echo $model_path
if [[ ! -d $model_path ]]; then
  mkdir -p $model_path
fi
export EXP_NAME=$exp_name
echo Training on documents.
torchrun --nproc_per_node=4 experiments/train.py \
        --task $task \
        --corpus_file $STORAGE_DIR/datasets/vault/$task/corpus.jsonl \
        --qrels_file $STORAGE_DIR/datasets/vault/$task/qrels/train.tsv \
        --query_file $STORAGE_DIR/datasets/vault/$task/queries.jsonl \
        --streaming False \
        --max_query_length 512 \
        --max_corpus_length 512 \
        --model_type bert\
        --model_name_or_path bert-base-uncased \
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
        --logging_steps 100 
echo Evaluating.
python experiments/evaluate.py \
        --task $task \
        --corpus_file $STORAGE_DIR/datasets/vault/$task/corpus.jsonl \
        --qrels_file $STORAGE_DIR/datasets/vault/$task/qrels/test.tsv \
        --query_file $STORAGE_DIR/datasets/vault/$task/queries.jsonl \
        --max_query_length 512 \
        --max_corpus_length 512 \
        --model_type bert\
        --model_name_or_path $model_path \
        --output_dir $model_path \
        --do_train False \
        --num_train_epochs 3 \
        --save_strategy epoch \
        --per_device_train_batch_size 10 \
        --per_device_eval_batch_size 10 \
        --dataloader_drop_last True \
        --fp16 False \
        --learning_rate 1e-4 \
        --overwrite_output_dir True \
        --dataloader_num_workers 16 \
        --disable_tqdm False \
        --report_to comet_ml \
        --run_name $exp_name\
        --logging_steps 100


task="gov-report"
exp_name=$task'-bert'
model_path=$STORAGE_DIR'/models/vault/'$exp_name
echo $model_path
if [[ ! -d $model_path ]]; then
  mkdir -p $model_path
fi
export EXP_NAME=$exp_name
echo Training on documents.
torchrun --nproc_per_node=4 experiments/train.py \
        --task $task \
        --corpus_file $STORAGE_DIR/datasets/vault/$task/corpus.jsonl \
        --qrels_file $STORAGE_DIR/datasets/vault/$task/qrels/train.tsv \
        --query_file $STORAGE_DIR/datasets/vault/$task/queries.jsonl \
        --streaming False \
        --max_query_length 512 \
        --max_corpus_length 512 \
        --model_type bert\
        --model_name_or_path bert-base-uncased \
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
        --logging_steps 100 

echo Evaluating.
python experiments/evaluate.py \
        --task $task \
        --corpus_file $STORAGE_DIR/datasets/vault/$task/corpus.jsonl \
        --qrels_file $STORAGE_DIR/datasets/vault/$task/qrels/test.tsv \
        --query_file $STORAGE_DIR/datasets/vault/$task/queries.jsonl \
        --streaming False \
        --max_query_length 512 \
        --max_corpus_length 512 \
        --model_type bert\
        --model_name_or_path $model_path \
        --output_dir $model_path \
        --do_train False \
        --num_train_epochs 3 \
        --save_strategy epoch \
        --per_device_train_batch_size 10 \
        --per_device_eval_batch_size 10 \
        --dataloader_drop_last True \
        --fp16 False \
        --learning_rate 1e-4 \
        --overwrite_output_dir True \
        --dataloader_num_workers 16 \
        --disable_tqdm False \
        --report_to comet_ml \
        --run_name $exp_name\
        --logging_steps 100

task="qmsum"
exp_name=$task'-bert_nq'

model_path=$STORAGE_DIR'/models/vault/'$exp_name
echo $model_path
if [[ ! -d $model_path ]]; then
  mkdir -p $model_path
fi
export EXP_NAME=$exp_name

echo Evaluating.
python experiments/evaluate.py \
        --task $task \
        --corpus_file $STORAGE_DIR/datasets/vault/$task/corpus.jsonl \
        --qrels_file $STORAGE_DIR/datasets/vault/$task/qrels/test.tsv \
        --query_file $STORAGE_DIR/datasets/vault/$task/queries.jsonl \
        --max_query_length 512 \
        --max_corpus_length 512 \
        --model_type bert\
        --model_name_or_path $STORAGE_DIR'/models/vault/nq-bert' \
        --output_dir $model_path \
        --do_train False \
        --num_train_epochs 3 \
        --save_strategy epoch \
        --per_device_train_batch_size 10 \
        --per_device_eval_batch_size 10 \
        --dataloader_drop_last True \
        --fp16 False \
        --learning_rate 1e-4 \
        --overwrite_output_dir True \
        --dataloader_num_workers 16 \
        --disable_tqdm False \
        --report_to comet_ml \
        --run_name $exp_name\
        --logging_steps 100