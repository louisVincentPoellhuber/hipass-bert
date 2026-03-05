import os
import json

import torch
from ..modeling_utils import log_message
from .loaders import StreamingCorpus


class DatasetForFineTuning(torch.utils.data.Dataset):
    def __init__(self, args):

        def load_jsonl(file_path):
            d = {}
            with open(file_path, encoding="utf-8") as df:
                for line in df:
                    query = json.loads(line)
                    d[query['_id']] = query
            return d

        self.streaming = args.streaming
        self.id2query = load_jsonl(args.query_file)
        if self.streaming:
            self.streaming_corpus = StreamingCorpus(args.corpus_file)
        else:
            self.id2corpus = load_jsonl(args.corpus_file)
        self.dataset = open(args.qrels_file, encoding="utf-8").readlines()[1:]
        original_dataset_len = len(self.dataset)
        if args.min_corpus_len > 0:
            if self.streaming:
                raise Exception("Cannot filter corpus with streaming corpus.")
            self.dataset = [line for line in self.dataset if len(self.id2corpus[line.split('\t')[1]].get("text", " ").split(" ")) + len(self.id2corpus[line.split('\t')[1]].get("title", " ").split(" ")) >= args.min_corpus_len]
            log_message(f"Filtered corpus with min length {args.min_corpus_len}, {len(self.dataset)} samples left, {original_dataset_len} originally")

    def __getitem__(self, item):
        query_id, corpus_id, score = self.dataset[item].split('\t')
        if self.streaming:
            item = self.streaming_corpus.__getitem__(corpus_id)
            if item is not None:
                corpus_title_str = item.get("title", "")
                corpus_text_str = item.get("text", "")
                query_str = self.id2query[query_id].get("text", "")
                corpus_str = corpus_title_str + ' ' + corpus_text_str if len(corpus_title_str) > 0 else corpus_text_str
                return [query_str, corpus_str]
            else:
                return ["", ""]
        else:
            if corpus_id in self.id2corpus:
                query_str = self.id2query[query_id].get("text", "")
                corpus_title_str = self.id2corpus[corpus_id].get("title", "")
                corpus_text_str = self.id2corpus[corpus_id].get("text", "")
                corpus_str = corpus_title_str + ' ' + corpus_text_str if len(corpus_title_str) > 0 else corpus_text_str
                return [query_str, corpus_str]
            else:
                return ["", ""]

    def __len__(self):
        return len(self.dataset)
