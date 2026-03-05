from utils import *
from datasets import load_dataset

class QMSumProcessor(DatasetProcessor):
    def __init__(self, datapath, overwrite, suffix=""):
        super().__init__(datapath, "qmsum"+suffix,  overwrite)
        self.subsets = ["test"]
     
    def download(self):
        pass


    def process_corpus(self):
        corpus_path = os.path.join(self.dataset_dir, "corpus.jsonl")

        if self.overwrite or not os.path.exists(corpus_path):
            corpus = load_dataset(path="dwzhu/LongEmbed", name="qmsum", split="corpus")

            for doc in corpus:
                docid = doc["doc_id"]
                text = doc["text"]

                doc_obj = {
                    "_id": docid,
                    "text": text,
                    "title": ""
                }

                with open(corpus_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(doc_obj) + "\n")
        else:
            log_message(f"Corpus already exists at {corpus_path}. Skipping corpus processing.", print_message=True)

                                        
    def process_queries(self):
        queries_path = os.path.join(self.dataset_dir, "queries.jsonl")

        if self.overwrite or not os.path.exists(queries_path):
            queries = load_dataset(path="dwzhu/LongEmbed", name="qmsum", split="queries")

            for query in queries:
                qid = query["qid"]
                text = query["text"]

                doc_obj = {
                    "_id": qid,
                    "text": text
                }

                with open(queries_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(doc_obj) + "\n")

        else:
            log_message(f"Queries already exist at {queries_path}. Skipping query processing.", print_message=True)

    def process_qrels(self):
        qrel_path = os.path.join(self.qrel_dir, "test.tsv")

        if self.overwrite or not os.path.exists(qrel_path): 
            with open (qrel_path, "w", encoding="utf-8") as qrel_file:
                qrels = load_dataset(path="dwzhu/LongEmbed", name="qmsum", split="qrels")           
                for qrel in qrels:
                    qid = qrel["qid"]
                    docid = qrel["doc_id"]
                    qrel_file.write(f"{qid}\t{docid}\t1\n")
        else:
            log_message(f"Qrels already exist at {self.qrel_dir}. Skipping qrel processing.", print_message=True)


if __name__ == "__main__":
    args = parse_arguments()
    log_message("Processing QMSum...", print_message=True)
    processor = QMSumProcessor(args.datapath, args.overwrite)
    
    processor.process()

