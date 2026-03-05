from utils import *
from datasets import load_dataset

class SummScreenProcessor(DatasetProcessor):
    def __init__(self, datapath, overwrite):
        super().__init__(datapath, "summscreen",  overwrite)

    def download(self):
        download_url="https://drive.usercontent.google.com/download?id=1tFpt32USOO2i1FWhtFTsyYyFzuRm2k36&export=download&authuser=0&confirm=t"
        output_path=self.download_dir + "/summscreen.zip"
        
        with requests.get(download_url, stream=True, timeout=60) as r:
            r.raise_for_status()
            with open(output_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=32768):
                    if chunk:
                        f.write(chunk)

    def process(self):
        zip_path = self.download_dir + "/summscreen.zip"

        corpus_path = os.path.join(self.dataset_dir, "corpus.jsonl")
        queries_path = os.path.join(self.dataset_dir, "queries.jsonl")
        qrel_path = os.path.join(self.qrel_dir, "temp.tsv")
        docid = 0
        qid = 0

        with open(qrel_path, "w", encoding="utf-8") as qrel_file, \
                open(corpus_path, "a", encoding="utf-8") as corpus_file, \
                open(queries_path, "a", encoding="utf-8") as queries_file, \
                zipfile.ZipFile(zip_path, 'r') as zip_ref:
            
            for file_name in tqdm(zip_ref.namelist()):
                # Check if it's a JSON file in the fd or tms directories
                if file_name.endswith('.json') and ('SummScreen_raw/fd/' in file_name or 'SummScreen_raw/tms/' in file_name):
                    try:
                        # Read the JSON content
                        with zip_ref.open(file_name) as json_file:
                            content = json_file.read()
                            
                            # Skip empty files
                            if not content or len(content.strip()) == 0:
                                print(f"Skipping empty file: {file_name}")
                                continue
                            
                            data = json.loads(content)
                            
                            # Check if required keys exist
                            if "Transcript" not in data or "Recap" not in data:
                                print(f"Skipping file missing required keys: {file_name}")
                                continue
                            
                            compiled_transcript = "\n".join(data["Transcript"])
                            query = "\n".join(data["Recap"])
                            
                            doc_obj = {
                                "_id": f"doc{docid}",
                                "text": compiled_transcript,
                                "title": ""
                            }
                            corpus_file.write(json.dumps(doc_obj) + "\n")
                            docid += 1
                            
                            query_obj = {
                                "_id": f"q{qid}",
                                "text": query
                            }
                            queries_file.write(json.dumps(query_obj) + "\n")
                            qid += 1
                            
                            qrel_file.write(f"q{qid-1}\tdoc{docid-1}\t1\n")
                            
                    except json.JSONDecodeError as e:
                        print(f"JSON decode error in {file_name}: {e}")
                        print(f"First 100 chars of content: {content[:100]}")
                        continue
                    except Exception as e:
                        print(f"Error processing {file_name}: {e}")
                        continue

        print(f"Processed {docid} documents and {qid} queries")
        
        with open(qrel_path, "r", encoding="utf-8") as qrel_file_read:
            with open(os.path.join(self.qrel_dir, "test.tsv"), "w", encoding="utf-8") as qrel_test_write, \
            open(os.path.join(self.qrel_dir, "train.tsv"), "w", encoding="utf-8") as qrel_train_write:
                lines = qrel_file_read.readlines()
                split_index = int(0.25 * len(lines))
                qrel_test_write.writelines(lines[:split_index])
                qrel_train_write.writelines(lines[split_index:])


if __name__ == "__main__":
    args = parse_arguments()
    processor = SummScreenProcessor(args.datapath, args.overwrite)
    
    processor.download()
    processor.process()

