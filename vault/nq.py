from utils import *
from wikipedia import *
import nltk

class NQProcessor(DatasetProcessor):
    def __init__(self, datapath, overwrite, suffix=""):
        super().__init__(datapath, "nq"+suffix, overwrite)
        self.wikipedia_processor = WikipediaProcessor(datapath, overwrite)
        self.download_dir = self.wikipedia_processor.download_dir
        self.wikipedia_dir = self.wikipedia_processor.dataset_dir
        self.subsets = ["train", "dev"]
        self.norm_subset_name = {
                "train": "train",
                "dev": "test"
            }
        log_message("The NQ uses 'train' and 'dev' split. These will be renamed to 'train' and 'test' respectively for consistency.", print_message=True)
     
    def download(self):
        ir_datasets.load("natural-questions")

    
    def _create_id_mappings(self):
        id_mappings_path = os.path.join(self.dataset_dir, "id_mappings.json")

        if os.path.exists(id_mappings_path) and not self.overwrite:
            with open(id_mappings_path, "r", encoding="utf-8") as f:
                id_mappings = json.load(f)
        else:
            id_mappings = {}
            missing_docs = []
            title_to_id = {}

            wikipedia_db_path = os.path.join(self.wikipedia_dir, "corpus.db")
            connection = sqlite3.connect(wikipedia_db_path)
            cursor = connection.cursor()

            # cursor.execute("SELECT id, title FROM articles")
            
            for article_id, title in tqdm(cursor.execute("SELECT id, title FROM articles"), desc="Collecting all ID-Title pairs from Wikipedia database."):
                title_to_id[title] = article_id

            dataset = ir_datasets.load(f"natural-questions")
            for doc in tqdm(dataset.docs_iter(), desc="Creating ID mappings for NQ documents."):
                if doc.document_title in title_to_id:
                    nq_docid = doc.doc_id.split("-")[0]
                    if nq_docid not in id_mappings:
                        id_mappings[nq_docid] = title_to_id[doc.document_title]
                else:
                    missing_docs.append(doc.doc_id.split("-")[0])

            missing_docs = list(set(missing_docs))
            with open(os.path.join(self.dataset_dir, "missing_docs.txt"), "w", encoding="utf-8") as f:
                for doc_id in missing_docs:
                    f.write(f"{doc_id}\n")
            with open(id_mappings_path, "w", encoding="utf-8") as f:
                json.dump(id_mappings, f, indent=4)
            
        self.id_mappings = id_mappings

    def process_corpus(self):
        # Check if Wikipedia files are there
        if len(os.listdir(self.download_dir))>1:
            self.wikipedia_processor.process_corpus()
        else:
            raise Exception(f"No extracted Wikipedia folders found at {self.download_dir}. Please run 'process_wikipedia.sh' first.")
            
        self._create_id_mappings()

        corpus_id_file = os.path.join(self.dataset_dir, "corpus_ids.csv")
        if not os.path.exists(corpus_id_file) or self.overwrite:
            dataset = ir_datasets.load("natural-questions")
            wiki_ids = set()
            with open(corpus_id_file, "w") as ids_out:
                for doc in tqdm(dataset.docs_iter()):
                    nq_id = doc.doc_id.split("-")[0]
                    if nq_id in self.id_mappings:
                        wiki_id = self.id_mappings[nq_id]
                        if wiki_id not in wiki_ids:
                            ids_out.write(str(wiki_id)+"\n")
                            wiki_ids.add(wiki_id)
        else:
            log_message(f"Corpus ID file already exists, skipping. ")


    def process_queries(self):
        queries_path = os.path.join(self.dataset_dir, "queries.jsonl")

        if self.overwrite or not os.path.exists(queries_path):
            log_message(f"Processing queries into {queries_path}.", print_message=True)
            with open(queries_path, "a", encoding="utf-8") as f:
                for subset in self.subsets:
                    dataset = ir_datasets.load(f"natural-questions/{subset}")
                    for query in dataset.queries_iter():
                        obj = {
                            "_id": query.query_id,
                            "text": query.text
                        }
                        f.write(json.dumps(obj) + "\n")
        else:
            log_message(f"Queries already exist at {queries_path}. Skipping query processing.", print_message=True)

    def process_qrels(self):
        log_message(f"Processing qrels into {self.qrel_dir}.", print_message=True)

        db_path = os.path.join(self.wikipedia_dir, "corpus.db")
        connection = sqlite3.connect(db_path)
        cursor = connection.cursor()

        for subset in self.subsets:
            dataset = ir_datasets.load(f"natural-questions/{subset}")
            subset = self.norm_subset_name[subset]
            qrel_path = os.path.join(self.qrel_dir, f"{subset}.tsv")

            if self.overwrite or not os.path.exists(qrel_path):
                with open(qrel_path, "w", encoding="utf-8") as f:
                    for qrel in dataset.qrels_iter():
                        nq_docid = qrel.doc_id.split("-")[0]
                        if nq_docid in self.id_mappings:
                            doc_id = self.id_mappings[nq_docid]
                            cursor.execute("SELECT id, title, text, url FROM articles WHERE id = ?", (doc_id,))
                            if cursor.fetchone() is not None:
                                f.write(f"{qrel.query_id}\t{doc_id}\t{qrel.relevance}\n")
            else:
                log_message(f"Qrels for {subset} already exist at {qrel_path}. Skipping qrel processing.", print_message=True)
        
        connection.close()



if __name__ == "__main__":
    args = parse_arguments()
    processor = NQProcessor(args.datapath, args.overwrite)
    
    processor.download()
    processor.process_corpus()
    processor.process_queries()
    processor.process_qrels()
