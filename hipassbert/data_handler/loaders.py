import os
import csv
import logging
import sqlite3

import dotenv
dotenv.load_dotenv()

from beir.datasets.data_loader import GenericDataLoader

logger = logging.getLogger(__name__)


class StreamingCorpus():
    def __init__(self, file_path, id_file=None):
        self.connection = sqlite3.connect(file_path)
        self.connection.execute("PRAGMA journal_mode=WAL;")         # better concurrency & fewer locks
        self.connection.execute("PRAGMA synchronous=NORMAL;")       # faster writes (safe enough)
        self.connection.execute("PRAGMA temp_store=MEMORY;")        # temp tables in RAM
        self.connection.execute("PRAGMA mmap_size=30000000000;")
        self.connection.row_factory = sqlite3.Row  # to access columns by name
        self.cursor = self.connection.cursor()

        self.cursor.execute("SELECT id FROM articles")
        if id_file != None:
            id_filter = set()
            with open(id_file, "r") as f:
                for line in f.readlines():
                    id = int(line.strip())
                    id_filter.add(id)

            ids = [row[0] for row in self.cursor.fetchall() if row[0] in id_filter]
        else:
            ids = [row[0] for row in self.cursor.fetchall()]

        self.ids = ids

    def __getitem__(self, page_id):
        self.cursor.execute("SELECT id, title, text FROM articles WHERE id = ?", (page_id,))
        row = self.cursor.fetchone()

        if row:
            return {
                "title": row["title"],
                "text": row["text"]
                }
        else:
            return None, None

    def __len__(self):
        return len(self.ids)

    def keys(self):
        return self.ids

    def __iter__(self):
        self.cursor.execute("SELECT id, title, text FROM articles")
        for row in self.cursor:
            yield row["id"], {"title": row["title"], "text": row["text"]}


class StreamedDataLoader(GenericDataLoader):
    def __init__(
            self,
            data_folder=None,
            prefix=None,
            corpus_file="corpus.jsonl",
            id_file=None,
            query_file="queries.jsonl",
            qrels_folder="qrels",
            qrels_file=""):
        super().__init__(data_folder, prefix, corpus_file, query_file, qrels_folder, qrels_file)
        self.id_file = id_file

    def _load_qrels(self):
        reader = csv.reader(
            open(self.qrels_file, encoding="utf-8"),
            delimiter="\t",
            quoting=csv.QUOTE_MINIMAL,
        )

        for id, row in enumerate(reader):
            query_id, corpus_id, score = row[0], row[1], int(row[2])

            if query_id not in self.qrels:
                self.qrels[query_id] = {corpus_id: score}
            else:
                self.qrels[query_id][corpus_id] = score

    def load(self, split="test") -> tuple[dict[str, dict[str, str]], dict[str, str], dict[str, dict[str, int]]]:
        self.check(fIn=self.corpus_file, ext="db")
        self.check(fIn=self.query_file, ext="jsonl")
        self.check(fIn=self.qrels_file, ext="tsv")
        if self.id_file != None:
            self.check(fIn=self.id_file, ext="csv")

        if not len(self.corpus):
            logger.info("Loading Corpus...")
            self._load_corpus()
            logger.info("Loaded %d Documents.", len(self.corpus))

        if not len(self.queries):
            logger.info("Loading Queries...")
            self._load_queries()

        if os.path.exists(self.qrels_file):
            self._load_qrels()
            self.queries = {qid: self.queries[qid] for qid in self.qrels}
            logger.info("Loaded %d %s Queries.", len(self.queries), split.upper())
            logger.info("Query Example: %s", list(self.queries.values())[0])

        return self.corpus, self.queries, self.qrels

    def load_corpus(self) -> dict[str, dict[str, str]]:
        self.check(fIn=self.corpus_file, ext="jsonl")

        if not len(self.corpus):
            logger.info("Loading Corpus...")
            self._load_corpus()
            logger.info("Loaded %d Documents.", len(self.corpus))

        return self.corpus

    def _load_corpus(self):
        self.corpus = StreamingCorpus(self.corpus_file, self.id_file)


class VaultDataLoader(GenericDataLoader):
    def __init__(
        self,
        dataset_name: str = None,
        data_folder: str = None,
        corpus_file: str = "corpus.jsonl",
        query_file: str = "queries.jsonl",
        qrels_folder: str = "qrels",
        qrels_file: str = None,
    ):
        self.corpus = {}
        self.queries = {}
        self.qrels = {}

        self.datasets = [
            "wikir",
            "hotpotqa",
            "nq",
            "doris-mae",
            "trec-covid",
            "wikipedia",
            "msmarco",
            "niah",
            "bright",
            "vault",
            "summscreen",
            "qmsum",
            "govreport"
        ]

        storage_dir = os.getenv("STORAGE_DIR")
        if storage_dir is None:
            raise ValueError("Please set the STORAGE_DIR environment variable.")
        data_folder = os.path.join(storage_dir, "datasets", "vault")

        if dataset_name:
            if dataset_name.split("_")[0] not in self.datasets:
                raise ValueError(f"Dataset {dataset_name} does not exist in VAULT. Please select a dataset from: wikir, hotpotqa, nq, scidocs, doris-mae, nfcorpus, cord19, bioasq.")

            dataset_path = os.path.join(data_folder, dataset_name)

            # NQ and HotPotQA rely on a common Wikipedia corpus, instead of having separate corpuses.
            if dataset_name == "nq" or dataset_name == "hotpotqa":
                corpus_path = os.path.join(data_folder, "wikipedia")
                self.id_file = os.path.join(dataset_path, "corpus_ids.csv")
            else:
                corpus_path = dataset_path
                self.id_file = None

            # Figure out if the corpus file's extension is JSON or DB
            for file in os.listdir(corpus_path):
                if file.endswith(("corpus.jsonl", "corpus.db")):
                    self.corpus_file = os.path.join(corpus_path, file)
            if corpus_file == None:
                raise ValueError(f"No corpus file found. Please run preprocessing scripts.")

            self.query_file = os.path.join(dataset_path, query_file)
            self.qrels_folder = os.path.join(dataset_path, qrels_folder)
        else:
            self.corpus_file = corpus_file
            self.query_file = query_file
            self.qrels_folder = None

        self.streamed = self.corpus_file.endswith("corpus.db")
        self.qrels_file = qrels_file

    def load(self, split="test") -> tuple[dict[str, dict[str, str]], dict[str, str], dict[str, dict[str, int]]]:
        if self.qrels_file is None:
            self.qrels_file = os.path.join(self.qrels_folder, split + ".tsv")

        if self.streamed:
            self.dataloader = StreamedDataLoader(
                corpus_file=self.corpus_file,
                query_file=self.query_file,
                qrels_file=self.qrels_file,
                id_file=self.id_file
            )
            return self.dataloader.load(split)
        else:
            self.dataloader = GenericDataLoader(
                corpus_file=self.corpus_file,
                query_file=self.query_file,
                qrels_file=self.qrels_file
            )

            return self.dataloader.load_custom()
