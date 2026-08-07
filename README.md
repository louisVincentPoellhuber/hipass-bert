# HiPass-BERT

Official implementation of **VAULT** and **HiPass-BERT** — a diagnostic benchmark and a
hierarchical encoding architecture for long-context information retrieval (LCIR).

VAULT tests whether LCIR benchmarks actually measure long-context ability. They largely do
not: re-expanding passages into their source documents produces passage tasks with longer
text around them, which flat models solve through lexical and positional shortcuts.
HiPass-BERT is a hierarchical bi-encoder built to resist those shortcuts.

---

## Paper

**Encodage hiérarchique pour surmonter les raccourcis en recherche d'information à long contexte**
Louis-Vincent Poellhuber — M.Sc. thesis, Université de Montréal.
*Permanent link on Papyrus forthcoming.*

---

## What this work shows

The comparison throughout is against vanilla BERT (512 tokens, truncation) as the
representative direct-attention baseline. The method is a differential diagnostic: if a
task genuinely requires long context, the long-context architecture should win. If BERT
wins, the task is solvable locally.

### 1. The split is clean, and it is the finding

NDCG@100, each model trained and evaluated per dataset:

| Task family | Dataset | BERT | HiPass-BERT |
|---|---|---:|---:|
| **Passage-to-document** | MS MARCO Documents | **0.388** | 0.361 |
| | Natural Questions | **0.761** | 0.715 |
| | HotPotQA | **0.503** | 0.411 |
| **Summarization-as-retrieval** | GovReport | 0.903 | **0.916** |
| | SummScreen | 0.469 | **0.613** |
| | QMSum | 0.189 | **0.283** |

BERT wins every passage-to-document task. HiPass-BERT wins every summarization task.
Nothing crosses over.

Two shortcut types explain BERT's wins. A **lexical shortcut** — high query-document
overlap, confirmed by overlap-distribution analysis on all three P2D sets. And, on the
Wikipedia-derived sets, a **positional shortcut** — articles open with a lead paragraph
summarising the whole document, so answers sit at a predictable position. MS MARCO shows
only the lexical shortcut, since web documents lack that systematic structure.

P2D documents are also short in practice: median 250 tokens on HotPotQA, 678 on MS MARCO,
1,534 on Natural Questions, against 6,900–12,000 for the summarization sets. Much of the
corpus fits in BERT's window regardless.

### 2. A controlled intervention reverses the ranking

The NoSum test strips the Wikipedia lead summary from documents at evaluation time, with
models trained on the original data. NDCG@100:

| | BERT | HiPass-BERT |
|---|---:|---:|
| Natural Questions, unmodified | 0.761 | 0.715 |
| Natural Questions, summary stripped | 0.424 *(−33.7)* | **0.522** *(−19.3)* |
| HotPotQA, unmodified | 0.503 | 0.411 |
| HotPotQA, summary stripped | 0.143 *(−36.0)* | **0.173** *(−23.8)* |

Removing one structural regularity flips the ordering on both datasets. BERT was leaning
on the lead summary; the hierarchical encoder was not.

Retraining both models without summaries returns them to near-parity (NQ 0.622 vs 0.627).
BERT adapts once the bias is identified and removed from training data — but that requires
knowing the bias is there. Architectural robustness does not.

### 3. Corroborated on an independent benchmark

Evaluated zero-shot on BRIGHT (reasoning-intensive retrieval, low query-document lexical
overlap) with NQ-trained weights, HiPass-BERT wins in all 9 evaluated domains — gains from
+2.9% (Biology) to +200% (Psychology), largest on domains whose documents are explanatory
prose rather than formulas or code. Recall improves alongside NDCG, so this is better
identification rather than reordering alone. Absolute scores are low throughout, consistent
with BRIGHT demanding abstraction beyond lexical or semantic matching.

### Architecture

HiPass-BERT is a two-level hierarchical bi-encoder. An intra-block encoder reads small
token blocks; an inter-block encoder aggregates the block CLS tokens plus a global DOC
token into the final representation, which never attends to raw tokens directly
("indirect attention"). At 160 blocks × 64 tokens this gives a 10,240-token context — 20×
BERT — at O(bn²).

**NCLS** (Neighboring CLS) is an exploratory mechanism giving each block the CLS tokens of
its *w* neighbours, restoring local continuity broken by small fixed blocks. Ablation on
QMSum: the hierarchy alone (w=0) delivers +40.2% relative over BERT; NCLS adds +6.8% at
w=1 and +10.6% at w=3. On Natural Questions — a passage-level task — neither helps,
confirming the contribution is specific to long-context capability.

Both encoders are initialized from `bert-base-uncased`. Fine-tuning only, no pretraining.

### Limitations

Single runs, no significance testing — large gaps are treated as conclusive and small ones
as tendencies. No pretraining: both encoders inherit BERT weights that expect ~512-token
inputs, which likely flattens the block-size ablation. Single-dataset training (joint
training was unstable). English only. P2D documents remain short. Summarization queries are
constructed, not natural. Attention collapse — divergence on long inputs at small batch
sizes — was a recurring obstacle; batch size ≥ ~6 was needed.

**The claim is about evaluation design, not a state-of-the-art retriever.** Benchmarks and
architectures have to advance together: without robust benchmarks you cannot see shortcut
reliance, and without a hierarchical bias you cannot resist it.

---

## Installation

```bash
pip install -r requirements.txt
```

## Environment variables

Create a `.env` file at the project root (see `.env.example`):

```env
# Root directory for all datasets and model checkpoints
STORAGE_DIR=/path/to/storage

# Optional — experiment tracking. Required only if --report_to comet_ml is used.
COMET_API_KEY=
```

`STORAGE_DIR` is the root path for checkpoints and datasets. Datasets are expected at
`$STORAGE_DIR/datasets/` and models at `$STORAGE_DIR/models/`.

---

## Data preprocessing

Preprocessing scripts live in `vault/`. To download and prepare all six VAULT datasets:

```bash
bash vault/process_all.sh
```

This extracts the Wikipedia dump (the shared corpus for HotPotQA and Natural Questions),
then processes each dataset into the standard format. Individual processors can be run on
their own:

```bash
python vault/hotpotqa.py
python vault/nq.py
python vault/msmarco.py
python vault/govreport.py
python vault/summscreen.py
python vault/qmsum.py
```

Everything is normalized to:

- **Corpus** — JSONL or SQLite (`.db`) with `_id`, `title`, `text`
- **Queries** — JSONL with `_id`, `text`
- **Qrels** — TSV with `query_id`, `doc_id`, `relevance`

> **Dataset licences.** The Apache-2.0 licence below covers this code only. Each dataset
> retains its own terms — HotPotQA and Natural Questions are CC BY-SA, and MS MARCO,
> GovReport, SummScreen and QMSum each carry their own conditions, some non-commercial.
> Check them before use.

---

## Model initialization

Before fine-tuning HiPass-BERT for the first time, initialize its weights from a pretrained
BERT checkpoint. This copies BERT's transformer layers into both encoder branches.

```bash
python hipassbert/init_hipassbert.py \
    --base_model bert-base-uncased \
    --base_model_postfix true
```

The initialized model is written to `$STORAGE_DIR/models/vault/pretrained/<model_name>`.

| Argument | Default | Description |
|---|---|---|
| `--base_model` | `bert-base-uncased` | HuggingFace model ID or local path to copy weights from. |
| `--base_model_postfix` | `"true"` | Suffix for the output directory. `"true"` auto-increments; a string is used literally. |
| `--overwrite_output_dir` | `False` | Re-initialize even if the output path exists. |

---

## Training

Fine-tune a retrieval model with contrastive learning and in-batch negatives.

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

Multi-GPU with `torchrun`:

```bash
torchrun --nproc_per_node=4 experiments/train.py --model_type hipassbert ...
```

Arguments can also be supplied through a JSON config:

```bash
python experiments/train.py experiments/configs/hipassbert.json
```

### Model types

| `--model_type` | Description |
|---|---|
| `hipassbert` | HiPass-BERT hierarchical encoder |
| `bert` | Flat BERT dense retriever (baseline) |

### Key arguments

The library defaults below are BERT-compatible, **not** the paper configuration. See
*Reproducing the paper* for the per-dataset settings actually used.

| Argument | Default | Description |
|---|---|---|
| `--model_type` | `hipassbert` | Model architecture. |
| `--model_name_or_path` | — | Initialized or previously fine-tuned checkpoint. |
| `--max_query_length` | `512` | Max tokens for queries. |
| `--max_corpus_length` | `512` | Max tokens per block. |
| `--max_corpus_sent_num` | `8` | Max blocks per document. |
| `--ncls_window_size` | `1` | Neighboring-CLS window for inter-block attention. |
| `--loss_function` | `contrastive` | Training objective. |
| `--normalize` | `False` | L2-normalize embeddings before scoring. |
| `--streaming` | `False` | SQLite-backed streaming corpus (`.db`), avoids loading the full corpus into memory. |
| `--nosummary_fct` | `None` | Strip the leading summary before encoding: `"wikipedia"` or `"abstract"`. Used for the NoSum experiment. |
| `--output_doc_embedding` | `True` | Output the hierarchical DOC token embedding. |
| `--output_passage_embeddings` | `False` | Also output per-block embeddings (non-contextualized). |
| `--output_ctx_passage_embeddings` | `False` | Also output contextualized per-block embeddings. |
| `--corpus_chunk_size` | `None` | Index the corpus in chunks; reduces peak memory. |

---

## Evaluation

FAISS dense retrieval over any VAULT dataset.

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

Distributed:

```bash
torchrun --nproc_per_node=4 experiments/evaluate.py --model_type hipassbert ...
```

Results are written to `$output_dir/<run_name>_metrics.txt` and cover **NDCG@k**, **MAP**,
**Recall@k**, **Precision@k** and **MRR**.

### VAULT datasets (`--task`)

| Task | Family | Description |
|---|---|---|
| `msmarco` | passage-to-document | MS MARCO document retrieval |
| `nq` | passage-to-document | Natural Questions over Wikipedia |
| `hotpotqa` | passage-to-document | Multi-hop QA over Wikipedia |
| `gov-report` | summarization | Government report retrieval |
| `summscreen` | summarization | TV screenplay summarization retrieval |
| `qmsum` | summarization | Meeting summarization retrieval |

`trec-covid` is also accepted by `evaluate.py` as an additional BEIR-style baseline. It is
not part of VAULT.

For the Wikipedia-backed sets (`hotpotqa`, `nq`), set `--streaming True` and point
`--corpus_file` at `$STORAGE_DIR/datasets/vault/wikipedia/corpus.db`.

---

## Reproducing the paper

Scripts are in `experiments/scripts/`, configs in `experiments/configs/`.

| Script | Experiment |
|---|---|
| `5.1.bert.sh`, `5.1.hipassbert.sh` | **VAULT** — train and evaluate both models on all six datasets. Produces the task-family split. |
| `5.2.bert_nosum.sh`, `5.2.hipassbert_nosum.sh` | **NoSum** — strip Wikipedia lead summaries; shortcut-robustness test on NQ and HotPotQA. |
| `5.3.evaluate_bright.sh` | **BRIGHT** — zero-shot evaluation of the NQ-trained models across 9 domains. |
| `5.4.ablation.sh` | **Ablations** — block size/count, and NCLS window size *w*. |

Block count is set per dataset, since documents differ in length. The values used:

| Dataset | `--max_corpus_sent_num` | `--per_device_train_batch_size` |
|---|---:|---:|
| `nq` | 160 | 6 |
| `hotpotqa` | 100 | 10 |
| `msmarco` | 100 | 6 |
| `gov-report` | 70 | 8 |
| `qmsum` | 70 | 8 |
| `summscreen` | 60 (train) / 70 (eval) | 8 |

Block length is 64 tokens throughout, with `--ncls_window_size 1`, `--learning_rate 1e-4`,
6 epochs, FP32, on 4× NVIDIA L40S. QMSum has no training split and is evaluated with a
model trained on another dataset.

---

## Project structure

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
├── vault/                        # Dataset preprocessing
│   ├── process_all.sh            # Run all preprocessing steps
│   ├── utils.py                  # Base DatasetProcessor class
│   ├── hotpotqa.py               # HotPotQA preprocessor
│   ├── nq.py                     # Natural Questions preprocessor
│   ├── msmarco.py                # MS MARCO preprocessor
│   ├── govreport.py              # GovReport preprocessor
│   ├── summscreen.py             # SummScreen preprocessor
│   └── qmsum.py                  # QMSum preprocessor
├── experiments/
│   ├── train.py                  # Fine-tuning
│   ├── evaluate.py               # Retrieval and evaluation
│   ├── lexical_overlap.py        # Query-document overlap analysis
│   ├── figures.py                # Figure generation
│   ├── scripts/                  # Paper experiment scripts
│   └── configs/                  # JSON argument configs
└── requirements.txt
```

---

## Citation

```bibtex
@mastersthesis{poellhuber_hipassbert,
  title  = {Encodage hi\'erarchique pour surmonter les raccourcis en recherche
            d'information \`a long contexte},
  author = {Poellhuber, Louis-Vincent},
  school = {Universit\'e de Montr\'eal},
  year   = {2026}
}
```

## License

Apache License 2.0 — see [LICENSE](LICENSE). Dataset licences are separate; see
*Data preprocessing* above.
