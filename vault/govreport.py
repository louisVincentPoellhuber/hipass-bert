from utils import *
from datasets import load_dataset

class GovReportProcessor(DatasetProcessor):
    def __init__(self, datapath, overwrite):
        super().__init__(datapath, "gov-report",  overwrite)

    def download(self):
        output_path=self.download_dir + "/gov-report.tar.gz"

        if not os.path.exists(output_path) or self.overwrite:
            download_url="https://drive.usercontent.google.com/download?id=1ik8uUVeIU-ky63vlnvxtfN2ZN-TUeov2&export=download&authuser=0&confirm=t"
            
            with requests.get(download_url, stream=True, timeout=60) as r:
                r.raise_for_status()
                with open(output_path, "wb") as f:
                    for chunk in r.iter_content(chunk_size=32768):
                        if chunk:
                            f.write(chunk)
        else:
            log_message(f"Dataset already downloaded at {output_path}. Skipping download.", print_message=True)

    def compile_reports(self, reports):
        all_text = []
        def process_section(section):
            # Add section title if it exists and is not empty
            if section.get("section_title"):
                all_text.append(section["section_title"])
            
            # Add all paragraphs
            if section.get("paragraphs"):
                for paragraph in section["paragraphs"]:
                    if paragraph:  # Skip empty paragraphs
                        all_text.append(paragraph)
            
            # Recursively process subsections
            if section.get("subsections"):
                for subsection in section["subsections"]:
                    process_section(subsection)
        
        # Process each report section
        if isinstance(reports, list):
            for report in reports:
                process_section(report)
        else:
            process_section(reports)
        
        return "\n".join(all_text)

    def compile_highlight(self, highlight):
        all_text = []
        for section in highlight:
            title = section["section_title"]
            all_text.append(title)
            text = "\n".join(section["paragraphs"])
            all_text.append(text)
        return "\n".join(all_text)

    def process(self):
        tar_path = self.download_dir + "/gov-report.tar.gz"

        corpus_path = os.path.join(self.dataset_dir, "corpus.jsonl")
        queries_path = os.path.join(self.dataset_dir, "queries.jsonl")
        qrel_path = os.path.join(self.qrel_dir, "temp.tsv")

        if not os.path.exists(corpus_path) or self.overwrite:

            train_ids = set()
            test_ids = set()

            qid = 0

            with tarfile.open(tar_path, 'r:gz') as tar, \
                    open(corpus_path, "a", encoding="utf-8") as corpus_file, \
                    open(queries_path, "a", encoding="utf-8") as queries_file, \
                    open(qrel_path, "w", encoding="utf-8") as qrel_file:
                
                for member in tqdm(tar.getmembers()):
                    if not member.isfile():
                        continue
                    
                    # Process JSON files
                    if member.name.endswith('.json') and ('gov-report/crs/' in member.name or 'gov-report/gao/' in member.name):
                        try:
                            f = tar.extractfile(member)
                            if f:
                                content = f.read()
                                data = json.loads(content)
                                if "reports" in data:
                                    reports = data["reports"]
                                elif "report" in data:
                                    reports = data["report"]
                                else:
                                    print(f"Skipping file with no reports: {member.name}")
                                    continue
                                document = self.compile_reports(reports)
                                docid = data["id"]

                                if "summary" in data:
                                    query = data["summary"]
                                    query = "\n".join(query)
                                elif "highlight" in data:
                                    query = self.compile_highlight(data["highlight"])
                                else:
                                    print(f"Skipping file with no summary/highlight: {member.name}")
                                    continue

                                doc_obj = {
                                    "_id": docid,
                                    "text": document,
                                    "title": ""
                                }
                                corpus_file.write(json.dumps(doc_obj) + "\n")
                                query_obj = {
                                    "_id": f"q{qid}",
                                    "text": query
                                }
                                queries_file.write(json.dumps(query_obj) + "\n")
                                qrel_file.write(f"q{qid}\t{docid}\t1\n")
                                qid += 1
                                
                        except Exception as e:
                            print(f"Error processing {member.name}: {e}")

                    # Process .ids files
                    elif member.name.endswith('.ids') and 'gov-report/split_ids/' in member.name:
                        try:
                            f = tar.extractfile(member)
                            if f:
                                content = f.read().decode('utf-8')
                                ids_list = content.splitlines()
                                
                                # Determine which split this belongs to
                                # Combine both crs and gao, and combine test with valid
                                if 'train.ids' in member.name:
                                    train_ids.update(ids_list)
                                elif 'test.ids' in member.name or 'valid.ids' in member.name:
                                    test_ids.update(ids_list)
                                    
                        except Exception as e:
                            print(f"Error processing {member.name}: {e}")

                train_id_path = os.path.join(self.download_dir, "train_ids.txt")
                with open(train_id_path, "w") as f:
                    for docid in sorted(train_ids):
                        f.write(f"{docid}\n")
                
                test_id_path = os.path.join(self.download_dir, "test_ids.txt")
                with open(test_id_path, "w") as f:
                    for docid in sorted(test_ids):
                        f.write(f"{docid}\n")
        else:
            log_message(f"Corpus and queries already exist at {self.dataset_dir}. Skipping processing.", print_message=True)

    def process_qrels(self):
        # Paths
        qrel_path = os.path.join(self.qrel_dir, "temp.tsv")
        train_qrel_path = os.path.join(self.qrel_dir, "train.tsv")
        test_qrel_path = os.path.join(self.qrel_dir, "test.tsv")

        train_ids_path = os.path.join(self.download_dir, "train_ids.txt")
        test_ids_path = os.path.join(self.download_dir, "test_ids.txt")

        # Read all the document IDs from the .ids files
        train_ids = set()
        test_ids = set()

        # Read train IDs
        with open(train_ids_path, 'r', encoding='utf-8') as f:
            train_ids = set(line.strip() for line in f if line.strip())

        # Read test IDs (already combined with valid)
        with open(test_ids_path, 'r', encoding='utf-8') as f:
            test_ids = set(line.strip() for line in f if line.strip())

        print(f"Train doc IDs: {len(train_ids)}")
        print(f"Test doc IDs (including valid): {len(test_ids)}")

        # Split the temp.tsv file based on document IDs
        with open(qrel_path, 'r', encoding='utf-8') as temp_file, \
            open(train_qrel_path, 'w', encoding='utf-8') as train_file, \
            open(test_qrel_path, 'w', encoding='utf-8') as test_file:
            
            for line in temp_file:
                parts = line.strip().split('\t')
                if len(parts) >= 3:
                    qid = parts[0]
                    docid = parts[1]
                    score = parts[2]
                    
                    # Split based on document ID
                    if docid in train_ids:
                        train_file.write(line)
                    elif docid in test_ids:
                        test_file.write(line)
                    else:
                        print(f"Warning: Document ID not found in any split: {docid}")

        print("QREL files split successfully")


if __name__ == "__main__":
    args = parse_arguments()
    processor = GovReportProcessor(args.datapath, args.overwrite)
    
    processor.download()
    processor.process()
    processor.process_qrels()

