from dataclasses import dataclass

import torch
import nltk
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from ..modeling_utils import tensorize_batch
from .text_utils import detect_summary

nltk.download('punkt')


@dataclass
class DataCollatorForFineTuningBert:
    tokenizer: PreTrainedTokenizerBase
    max_query_length: int
    max_corpus_length: int
    align_right: bool = False
    nosummary_fct: str = None  # "wikipedia" or "abstract"

    def __post_init__(self):
        if isinstance(self.tokenizer, str):
            self.tokenizer = AutoTokenizer.from_pretrained(self.tokenizer)
        elif isinstance(self.tokenizer, PreTrainedTokenizerBase):
            pass
        else:
            raise TypeError

    def __call__(self, examples):
        queries = [e[0] for e in examples]
        corpus = [e[1] for e in examples]
        tokenized_queries = self.tokenizer(
                queries,
                padding=True,
                truncation=True,
                max_length=self.max_query_length,
                return_tensors="pt",
            )

        if self.nosummary_fct:
            corpus = [detect_summary(text, self.nosummary_fct)[0] for text in corpus]

        tokenized_corpus = self.tokenizer(
                corpus,
                padding=True,
                truncation=True,
                max_length=self.max_corpus_length,
                return_tensors="pt",
            )
        batch = {
            "query_input_ids": tokenized_queries["input_ids"],  # [B,N,L]
            "query_attention_mask": tokenized_queries["attention_mask"],  # [B,N,L]
            "corpus_input_ids": tokenized_corpus["input_ids"],  # [B,N,L]
            "corpus_attention_mask": tokenized_corpus["attention_mask"],  # [B,N,L]
        }

        return batch


@dataclass
class DataCollatorForEvaluatingBert:
    tokenizer: PreTrainedTokenizerBase
    max_query_length: int
    max_corpus_length: int
    max_corpus_sent_num: int = 8
    output_passage_embeddings: bool = False
    nosummary_fct: str = None  # "wikipedia" or "abstract"

    def __post_init__(self):
        if isinstance(self.tokenizer, str):
            self.tokenizer = AutoTokenizer.from_pretrained(self.tokenizer)
        elif isinstance(self.tokenizer, PreTrainedTokenizerBase):
            pass
        else:
            raise TypeError

    def tokenize(self, string):
        sentences = nltk.sent_tokenize(string)
        if not sentences:
            sentences = ["."]
        results = self.tokenizer(sentences, add_special_tokens=False, truncation=False, return_attention_mask=False,
                                 return_token_type_ids=False, verbose=False)

        # start_separator=False, text_separator=True, end_separator=False
        num_special_tokens = 2  # 1 CLS + 1 SEP (text_separator)
        block_len = self.max_corpus_length - num_special_tokens - (self.max_corpus_sent_num - 1)
        cls_token_id = self.tokenizer.cls_token_id
        sep_token_id = self.tokenizer.sep_token_id

        input_ids_blocks = []
        attention_mask_blocks = []
        curr_block = []

        for input_ids_sent in results['input_ids']:
            if len(curr_block) + len(input_ids_sent) >= block_len and curr_block:
                # start_separator=False, text_separator=True
                block_input_ids = [cls_token_id] + curr_block[:block_len] + [sep_token_id]
                block_input_ids = torch.tensor(block_input_ids)

                input_ids_blocks.append(block_input_ids)
                attention_mask_blocks.append(torch.tensor([1] * len(block_input_ids)))

                curr_block = []
                if len(input_ids_blocks) >= self.max_corpus_sent_num:
                    break
            curr_block.extend(input_ids_sent)

        if len(curr_block) > 0:
            # start_separator=False, text_separator=True
            block_input_ids = [cls_token_id] + curr_block[:block_len] + [sep_token_id]
            block_input_ids = torch.tensor(block_input_ids)

            input_ids_blocks.append(block_input_ids)
            attention_mask_blocks.append(torch.tensor([1] * len(block_input_ids)))

        input_ids_blocks = tensorize_batch(input_ids_blocks, self.tokenizer.pad_token_id)
        attention_mask_blocks = tensorize_batch(attention_mask_blocks, 0)

        return {
            "input_ids_blocks": input_ids_blocks,
            "attention_mask_blocks": attention_mask_blocks,
        }

    def __call__(self, examples):
        if self.output_passage_embeddings:
            input_ids_batch = []
            attention_mask_batch = []
            for example in examples:

                if self.nosummary_fct:
                    example, _ = detect_summary(example, self.nosummary_fct)

                results = self.tokenize(example)
                input_ids_batch.append(results['input_ids_blocks'])
                attention_mask_batch.append(results['attention_mask_blocks'])

            input_ids_batch = tensorize_batch(input_ids_batch, self.tokenizer.pad_token_id)  # [B,N,L]
            attention_mask_batch = tensorize_batch(attention_mask_batch, 0)  # [B,N,L]

            nb_examples, nb_blocks, hidden_size = input_ids_batch.size()
            input_ids_batch = input_ids_batch.view(nb_examples * nb_blocks, hidden_size)
            attention_mask_batch = attention_mask_batch.view(nb_examples * nb_blocks, hidden_size)
            index = torch.arange(nb_blocks).repeat(nb_examples).tolist()

            # end_separator = False, so no need to add final sep tokens

            batch = {
                "input_ids": input_ids_batch,
                "attention_mask": attention_mask_batch,
                "index": index
            }
        else:
            if self.nosummary_fct:
                examples = [detect_summary(text, self.nosummary_fct)[0] for text in examples]

            tokenized_examples = self.tokenizer(
                    examples,
                    padding=True,
                    truncation=True,
                    max_length=self.max_query_length,
                    return_tensors="pt",
                )

            batch = {
                "input_ids": tokenized_examples["input_ids"],
                "attention_mask": tokenized_examples["attention_mask"]
            }

        return batch


@dataclass
class DataCollatorForFineTuningHiPassBert:
    tokenizer: PreTrainedTokenizerBase
    max_query_length: int
    max_corpus_length: int
    max_corpus_sent_num: int
    ncls_window_size: int = 1
    align_right: bool = False
    nosummary_fct: str = None  # "wikipedia" or "abstract"

    def __post_init__(self):
        if isinstance(self.tokenizer, str):
            self.tokenizer = AutoTokenizer.from_pretrained(self.tokenizer)
        elif isinstance(self.tokenizer, PreTrainedTokenizerBase):
            pass
        else:
            raise TypeError

    def tokenize(self, string):
        sentences = nltk.sent_tokenize(string)
        if not sentences:
            sentences = ["."]
        results = self.tokenizer(sentences, add_special_tokens=False, truncation=False, return_attention_mask=False,
                                 return_token_type_ids=False, verbose=False)

        # Account for CLS + SEP + space for NCLS tokens
        # Formula: block_len = max_corpus_length - num_special_tokens - 2*ncls_window_size
        num_special_tokens = 2  # 1 CLS + 1 SEP
        block_len = self.max_corpus_length - num_special_tokens - 2 * self.ncls_window_size
        cls_token_id = self.tokenizer.cls_token_id
        sep_token_id = self.tokenizer.sep_token_id

        input_ids_blocks = []
        attention_mask_blocks = []
        curr_block = []

        for input_ids_sent in results['input_ids']:
            if len(curr_block) + len(input_ids_sent) >= block_len and curr_block:
                # Build block: [CLS] + tokens + [SEP]
                # NCLS tokens will be added later by the embeddings layer
                block_input_ids = [cls_token_id] + curr_block[:block_len] + [sep_token_id]
                block_input_ids = torch.tensor(block_input_ids)

                input_ids_blocks.append(block_input_ids)
                attention_mask_blocks.append(torch.tensor([1] * len(block_input_ids)))

                curr_block = []
                if len(input_ids_blocks) >= self.max_corpus_sent_num:
                    break
            curr_block.extend(input_ids_sent)

        if len(curr_block) > 0:
            block_input_ids = [cls_token_id] + curr_block[:block_len] + [sep_token_id]
            block_input_ids = torch.tensor(block_input_ids)

            input_ids_blocks.append(block_input_ids)
            attention_mask_blocks.append(torch.tensor([1] * len(block_input_ids)))

        # Ensure at least one block exists (can happen if all sentences tokenize to empty lists)
        if len(input_ids_blocks) == 0:
            block_input_ids = torch.tensor([cls_token_id, sep_token_id])
            input_ids_blocks.append(block_input_ids)
            attention_mask_blocks.append(torch.tensor([1, 1]))

        input_ids_blocks = tensorize_batch(input_ids_blocks, self.tokenizer.pad_token_id, align_right=self.align_right)
        attention_mask_blocks = tensorize_batch(attention_mask_blocks, 0, align_right=self.align_right)

        return {
            "input_ids_blocks": input_ids_blocks,
            "attention_mask_blocks": attention_mask_blocks,
        }

    def __call__(self, examples):
        query_input_ids_batch = []
        query_attention_mask_batch = []
        corpus_input_ids_batch = []
        corpus_attention_mask_batch = []

        for e in examples:
            query_str, corpus_str = e

            if self.nosummary_fct:
                corpus_str, _ = detect_summary(corpus_str, self.nosummary_fct)

            query_results = self.tokenize(query_str)
            query_input_ids_batch.append(query_results['input_ids_blocks'])
            query_attention_mask_batch.append(query_results['attention_mask_blocks'])

            corpus_results = self.tokenize(corpus_str)
            corpus_input_ids_batch.append(corpus_results['input_ids_blocks'])
            corpus_attention_mask_batch.append(corpus_results['attention_mask_blocks'])

        query_input_ids_batch = tensorize_batch(query_input_ids_batch, self.tokenizer.pad_token_id, align_right=self.align_right)
        query_attention_mask_batch = tensorize_batch(query_attention_mask_batch, 0, align_right=self.align_right)
        corpus_input_ids_batch = tensorize_batch(corpus_input_ids_batch, self.tokenizer.pad_token_id, align_right=self.align_right)
        corpus_attention_mask_batch = tensorize_batch(corpus_attention_mask_batch, 0, align_right=self.align_right)

        batch = {
            "query_input_ids": query_input_ids_batch,
            "query_attention_mask": query_attention_mask_batch,
            "corpus_input_ids": corpus_input_ids_batch,
            "corpus_attention_mask": corpus_attention_mask_batch,
        }

        return batch


@dataclass
class DataCollatorForEvaluatingHiPassBert:
    tokenizer: PreTrainedTokenizerBase
    max_query_length: int
    max_corpus_length: int
    max_corpus_sent_num: int
    ncls_window_size: int = 1
    align_right: bool = False
    nosummary_fct: str = None  # "wikipedia" or "abstract"

    def __post_init__(self):
        if isinstance(self.tokenizer, str):
            self.tokenizer = AutoTokenizer.from_pretrained(self.tokenizer)
        elif isinstance(self.tokenizer, PreTrainedTokenizerBase):
            pass
        else:
            raise TypeError

    def tokenize(self, string):
        sentences = nltk.sent_tokenize(string)
        if not sentences:
            sentences = ["."]
        results = self.tokenizer(sentences, add_special_tokens=False, truncation=False, return_attention_mask=False,
                                 return_token_type_ids=False, verbose=False)

        # Account for CLS + SEP + space for NCLS tokens
        num_special_tokens = 2  # 1 CLS + 1 SEP
        block_len = self.max_corpus_length - num_special_tokens - 2 * self.ncls_window_size
        cls_token_id = self.tokenizer.cls_token_id
        sep_token_id = self.tokenizer.sep_token_id

        input_ids_blocks = []
        attention_mask_blocks = []
        curr_block = []

        for input_ids_sent in results['input_ids']:
            if len(curr_block) + len(input_ids_sent) >= block_len and curr_block:
                block_input_ids = [cls_token_id] + curr_block[:block_len] + [sep_token_id]
                block_input_ids = torch.tensor(block_input_ids)

                input_ids_blocks.append(block_input_ids)
                attention_mask_blocks.append(torch.tensor([1] * len(block_input_ids)))

                curr_block = []
                if len(input_ids_blocks) >= self.max_corpus_sent_num:
                    break
            curr_block.extend(input_ids_sent)

        if len(curr_block) > 0:
            block_input_ids = [cls_token_id] + curr_block[:block_len] + [sep_token_id]
            block_input_ids = torch.tensor(block_input_ids)

            input_ids_blocks.append(block_input_ids)
            attention_mask_blocks.append(torch.tensor([1] * len(block_input_ids)))

        # Ensure at least one block exists (can happen if all sentences tokenize to empty lists)
        if len(input_ids_blocks) == 0:
            block_input_ids = torch.tensor([cls_token_id, sep_token_id])
            input_ids_blocks.append(block_input_ids)
            attention_mask_blocks.append(torch.tensor([1, 1]))

        input_ids_blocks = tensorize_batch(input_ids_blocks, self.tokenizer.pad_token_id, align_right=self.align_right)
        attention_mask_blocks = tensorize_batch(attention_mask_blocks, 0, align_right=self.align_right)

        return {
            "input_ids_blocks": input_ids_blocks,
            "attention_mask_blocks": attention_mask_blocks,
        }

    def __call__(self, examples):
        input_ids_batch = []
        attention_mask_batch = []
        for example in examples:

            if self.nosummary_fct:
                example, _ = detect_summary(example, self.nosummary_fct)

            results = self.tokenize(example)
            input_ids_batch.append(results['input_ids_blocks'])
            attention_mask_batch.append(results['attention_mask_blocks'])

        input_ids_batch = tensorize_batch(input_ids_batch, self.tokenizer.pad_token_id, align_right=self.align_right)  # [B, N, L]
        attention_mask_batch = tensorize_batch(attention_mask_batch, 0, align_right=self.align_right)  # [B, N, L]

        batch = {
            "input_ids": input_ids_batch,  # [B, N, L]
            "attention_mask": attention_mask_batch,  # [B, N, L]
        }

        return batch
