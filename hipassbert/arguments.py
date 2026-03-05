from dataclasses import dataclass, field
from typing import Optional
import os

@dataclass
class DataTrainingArguments:
    exp_name: Optional[str] = field(default="test-doc")
    task: Optional[str] = field(default="msmarco-doc")
    tokenizer_name: Optional[str] = field(default="bert-base-uncased")
    query_file: Optional[str] = field(default=f"{os.getenv("STORAGE_DIR")}/datasets/msmarco-doc/queries.jsonl")
    corpus_file: Optional[str] = field(default=f"{os.getenv("STORAGE_DIR")}/datasets/msmarco-doc/corpus.jsonl")
    qrels_file: Optional[str] = field(default=f"{os.getenv("STORAGE_DIR")}/datasets/msmarco-doc/qrels/train.tsv")
    max_query_length: Optional[int] = field(default=512)
    max_corpus_length: Optional[int] = field(default=512)
    max_corpus_sent_num: Optional[int] = field(default=8)
    encoder_mlm_probability: Optional[float] = field(default=0.3)
    decoder_mlm_probability: Optional[float] = field(default=0.5)
    normalize: Optional[bool] = field(default=False)
    loss_function: Optional[str] = field(default="contrastive")
    min_corpus_len: Optional[int] = field(default=0)
    base_model: Optional[str] = field(default="bert-base-uncased")
    base_model_postfix: Optional[str] = field(default="true")
    streaming: Optional[bool] = field(default=False)
    nosummary_fct: Optional[str] = field(default=None)  # "wikipedia" or "abstract"
    corpus_chunk_size: Optional[int] = field(default=None)

@dataclass
class ModelArguments:
    model_type: Optional[str] = field(default="hipassbert")
    model_name_or_path: Optional[str] = field(default=f"{os.getenv("STORAGE_DIR")}/models/hipassbert/pretrained/bert-base-uncased")
    ctx_model_name_or_path: Optional[str] = field(default=None)
    q_model_name_or_path: Optional[str] = field(default=None)
    segments: Optional[bool] = field(default=False)
    doc_token_init: Optional[str] = field(default="default") # default, zero, cls
    output_attentions: Optional[bool] = field(default=False)
    output_doc_embedding: Optional[bool] = field(default=True)  # HiPass-BERT: output DOC token
    output_ctx_passage_embeddings: Optional[bool] = field(default=False)  # HiPass-BERT: contextualized passages (after inter-block)
    output_passage_embeddings: Optional[bool] = field(default=False)  # HiPass-BERT: non-contextualized passages (after intra-block)
    multi_loss_aggregation: Optional[str] = field(default="average")
    ncls_window_size: Optional[int] = field(default=1)  # For HiPassBert: number of neighboring CLS tokens
