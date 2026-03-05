# HiPass-BERT

Official implementation of **VAULT** and **HiPass-BERT** — a diagnostic benchmark and hierarchical encoding architecture for long-context information retrieval. VAULT reveals that naive passage-to-document extensions encourage shortcut learning; HiPass-BERT is designed to overcome them.

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Environment Variables

Create a `.env` file at the project root:

```env
# Root directory for all datasets and model checkpoints
STORAGE_DIR=/path/to/storage
```

`STORAGE_DIR`: Root path for model checkpoints and datasets. Datasets are expected at `$STORAGE_DIR/datasets/` and models at `$STORAGE_DIR/models/`. 

---

## Data Preprocessing

Dataset preprocessing scripts are in `vault/`. To download and preprocess all VAULT datasets at once:

```bash
bash vault/process_all.sh
```

This:
1. Extracts the Wikipedia dump (shared corpus for HotPotQA and Natural Questions)
2. Processes each dataset into the standard format

Individual dataset processors can also be run independently:

```bash
python vault/hotpotqa.py
python vault/nq.py
python vault/msmarco.py
python vault/govreport.py
python vault/summscreen.py
python vault/qmsum.py
```

All datasets are normalized to:
- **Corpus:** JSONL or SQLite (`.db`) with `_id`, `title`, `text` fields
- **Queries:** JSONL with `_id`, `text` fields
- **Qrels:** TSV with `query_id`, `doc_id`, `relevance` columns

---

## Model Initialization

Before fine-tuning HiPass-BERT for the first time, initialize its weights from a pretrained BERT checkpoint. This copies BERT's transformer layers into both of HiPass-BERT's encoder branches (intra-block and inter-block).

```bash
python hipassbert/init_hipassbert.py \
    --base_model bert-base-uncased \
    --base_model_postfix true
```

The initialized model is saved to `$STORAGE_DIR/models/vault/pretrained/<model_name>`.

| Argument | Default | Description |
|---|---|---|
| `--base_model` | `bert-base-uncased` | HuggingFace model ID or local path to copy weights from. |
| `--base_model_postfix` | `"true"` | Suffix for the output directory. `"true"` auto-increments; a string uses that value literally. |
| `--overwrite_output_dir` | `False` | Re-initialize even if the output path already exists. |

---

## Training

Fine-tune a retrieval model using contrastive learning.

```bash
python experiments/train.py \
    --model_type hipassbert \
    --model_name_or_path $STORAGE_DIR/models/vault/pretrained/bert-base-uncased-1 \
    --query_file $STORAGE_DIR/datasets/vault/msmarco/queries.jsonl \
    --corpus_file $STORAGE_DIR/datasets/vault/msmarco/corpus.jsonl \
    --qrels_file $STORAGE_DIR/datasets/vault/msmarco/qrels/train.tsv \
    --max_query_length 64 \
    --max_corpus_length 64 \
    --max_corpus_sent_num 100 \
    --output_dir $STORAGE_DIR/models/vault/hipassbert-msmarco \
    --num_train_epochs 6 \
    --per_device_train_batch_size 10 \
    --learning_rate 1e-4
```

For multi-GPU training with `torchrun`:

```bash
torchrun --nproc_per_node=4 experiments/train.py \
    --model_type hipassbert \
    ...
```

Arguments can also be passed via a JSON config file:

```bash
python experiments/train.py experiments/configs/hipassbert_summ.json
```

### Model types

| `--model_type` | Description |
|---|---|
| `hipassbert` | HiPass-BERT hierarchical encoder (recommended) |
| `bert` | Standard flat BERT dense retriever (baseline) |

### Key training arguments

| Argument | Default | Description |
|---|---|---|
| `--model_type` | `hipassbert` | Model architecture. |
| `--model_name_or_path` | — | Path to an initialized or previously fine-tuned checkpoint. |
| `--max_query_length` | `512` | Max tokens for queries. |
| `--max_corpus_length` | `512` | Max tokens per passage block. |
| `--max_corpus_sent_num` | `8` | Max number of passage blocks per document. |
| `--ncls_window_size` | `1` | Neighboring CLS window for HiPass-BERT inter-block attention. |
| `--loss_function` | `contrastive` | Training objective. |
| `--normalize` | `False` | L2-normalize embeddings before scoring. |
| `--streaming` | `False` | Use SQLite-backed streaming corpus (`.db` files) to avoid loading the full corpus into memory. |
| `--nosummary_fct` | `None` | Strip leading summary/abstract before encoding: `"wikipedia"` or `"abstract"`. |
| `--output_doc_embedding` | `True` | Output the hierarchical DOC token embedding (HiPass-BERT). |
| `--output_passage_embeddings` | `False` | Also output per-passage embeddings (non-contextualized). |
| `--output_ctx_passage_embeddings` | `False` | Also output contextualized per-passage embeddings (after inter-block). |
| `--corpus_chunk_size` | `None` | Index the corpus in chunks of this size; reduces peak memory. |

---

## Evaluation

Evaluate a trained model on any VAULT dataset using FAISS dense retrieval.

```bash
python experiments/evaluate.py \
    --model_type hipassbert \
    --model_name_or_path $STORAGE_DIR/models/vault/hipassbert-msmarco \
    --task hotpotqa \
    --max_query_length 64 \
    --max_corpus_length 64 \
    --max_corpus_sent_num 100 \
    --per_device_eval_batch_size 32
```

For distributed evaluation:

```bash
torchrun --nproc_per_node=4 experiments/evaluate.py \
    --model_type hipassbert \
    ...
```

Results are written to `$output_dir/<run_name>_metrics.txt` and include: **NDCG@k**, **MAP**, **Recall@k**, **Precision@k**, and **MRR**.

### Supported datasets (`--task`)

| Task | Description |
|---|---|
| `hotpotqa` | Multi-hop QA over Wikipedia |
| `nq` | Natural Questions over Wikipedia |
| `msmarco` | MS MARCO document retrieval |
| `summscreen` | TV show summarization retrieval |
| `qmsum` | Meeting summarization retrieval |
| `govreport` | Government report retrieval |
| `trec-covid` | COVID-19 biomedical retrieval |

For datasets that use the shared Wikipedia corpus (`hotpotqa`, `nq`), set `--streaming True` and point `--corpus_file` to `$STORAGE_DIR/datasets/vault/wikipedia/corpus.db`.

---

## Experiments

Pre-built scripts for all paper experiments are in `experiments/scripts/` and the corresponding JSON configs are in `experiments/configs/`.

> Details on individual experiments to be added.

---

## Project Structure

```
hipass-bert/
├── hipassbert/                   # Core library
│   ├── modeling_hipassbert.py    # HiPass-BERT model definition
│   ├── modeling_retriever.py     # Retriever wrappers (HiPassBertRetriever, BertRetriever, SiameseRetriever)
│   ├── trainer.py                # Custom Trainer subclass
│   ├── arguments.py              # Argument dataclasses
│   ├── search.py                 # FAISS search classes
│   ├── init_hipassbert.py        # Weight initialization from BERT
│   └── data_handler/
│       ├── loaders.py            # VaultDataLoader, StreamingCorpus, StreamedDataLoader
│       ├── datasets.py           # DatasetForFineTuning
│       ├── collators.py          # Data collators for training and evaluation
│       └── text_utils.py         # Text cleaning and summary detection
├── vault/                        # Dataset preprocessing scripts
│   ├── process_all.sh            # Run all preprocessing steps
│   ├── utils.py                  # Base DatasetProcessor class
│   ├── hotpotqa.py               # HotPotQA preprocessor
│   ├── nq.py                     # Natural Questions preprocessor
│   ├── msmarco.py                # MS MARCO preprocessor
│   ├── govreport.py              # GovReport preprocessor
│   ├── summscreen.py             # SummScreen preprocessor
│   └── qmsum.py                  # QMSum preprocessor
├── experiments/
│   ├── train.py                  # Fine-tuning script
│   ├── evaluate.py               # Retrieval and evaluation script
│   ├── scripts/                  # Shell scripts for paper experiments
│   └── configs/                  # JSON argument configs
└── requirements.txt
```
