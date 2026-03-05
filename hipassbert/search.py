from beir.retrieval.search.dense import FlatIPFaissSearch
import importlib.util
import json
import logging
import os
import csv
import numpy as np
from tqdm import tqdm

if importlib.util.find_spec("faiss") is not None:
    import faiss

from beir.retrieval.search.dense.faiss_index import FaissIndex
from beir.retrieval.search.dense.util import save_dict_to_tsv

logger = logging.getLogger(__name__)


def _load_tsv_to_dict(input_path, header=True):
    mappings = {}
    reader = csv.reader(open(input_path, encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_MINIMAL)
    if header:
        next(reader)
    for row in reader:
        if "-" in row[1]:
            mappings[row[0]] = row[1]
        else:
            mappings[row[0]] = int(row[1])
    return mappings


class BaseFlatIPFaissSearch(FlatIPFaissSearch):
    """
    Base class for FAISS-backed dense retrieval.

    Subclasses must implement _get_corpus_ids(corpus) to return a list of
    document IDs from the corpus object. This is the only difference between
    handling a dict-based corpus and a SQLite streaming corpus.
    """

    def __init__(self, model, batch_size=128, corpus_chunk_size=50000, use_gpu=False, **kwargs):
        # Store use_gpu before passing to parent to avoid StandardGpuResources error
        self.use_gpu = use_gpu
        super().__init__(model, batch_size, corpus_chunk_size, False, **kwargs)
        self.output_passage_embeddings = kwargs.get("output_passage_embeddings", False)
        self.indices = {}
        self.mappings = {}

    def _get_corpus_ids(self, corpus):
        raise NotImplementedError

    def _create_mapping_ids(self, corpus_ids):
        for idx in range(len(corpus_ids)):
            self.mapping[corpus_ids[idx]] = idx
            self.rev_mapping[idx] = corpus_ids[idx]

    def _add_mapping_ids(self, ids):
        for id in ids:
            new_idx = len(self.mapping)
            self.mapping[id] = new_idx
            self.rev_mapping[new_idx] = id

    def index(self, corpus, score_function=None, **kwargs):
        import torch.distributed as dist

        faiss_ids, corpus_embeddings = self._index(corpus, score_function, **kwargs)

        # Check if we're in distributed mode
        is_distributed = dist.is_available() and dist.is_initialized()
        rank = dist.get_rank() if is_distributed else 0

        # Only rank 0 builds the FAISS index
        if faiss_ids is None or corpus_embeddings is None:
            logger.info(f"Rank {rank}: Waiting for rank 0 to complete indexing...")
            if is_distributed:
                dist.barrier()
            return

        base_index = faiss.IndexFlatIP(self.dim_size)
        if self.use_gpu:
            logger.info("Moving Faiss Index from CPU to GPU...")
            logger.info(f"Number of GPUs available: {faiss.get_num_gpus()}")
            gpu_base_index = faiss.index_cpu_to_all_gpus(base_index)
            self.faiss_index = FaissIndex.build(faiss_ids, corpus_embeddings, gpu_base_index)
        else:
            self.faiss_index = FaissIndex.build(faiss_ids, corpus_embeddings, base_index)

        # Synchronize after building index
        if is_distributed:
            dist.barrier()

    def _index(self, corpus, score_function=None, **kwargs):
        import torch
        import torch.distributed as dist

        # Check if we're in distributed mode
        is_distributed = dist.is_available() and dist.is_initialized()

        if is_distributed:
            rank = dist.get_rank()
            world_size = dist.get_world_size()
            logger.info(f"Rank {rank}/{world_size}: Starting distributed encoding")
        else:
            rank = 0
            world_size = 1
            logger.info("Running in single-process mode")

        corpus_ids = self._get_corpus_ids(corpus)

        final_corpus_ids = []
        if not self.output_passage_embeddings:
            # Create mapping on all ranks (consistent across all ranks)
            self._create_mapping_ids(corpus_ids)
            final_corpus_ids = corpus_ids

        normalize_embeddings = True if score_function == "cos_sim" else False

        # Split corpus_ids across ranks with load balancing
        # Rank 0 is ~2x slower due to GPU memory contention, so give it fewer docs
        if world_size > 1 and rank is not None:
            total_docs = len(corpus_ids)

            # Rank 0 gets 1/7 (14.3%), others get 2/7 each (28.6%)
            # This compensates for rank 0 being 2x slower
            if rank == 0:
                start_idx = 0
                end_idx = int(total_docs / 7)
            elif rank == 1:
                start_idx = int(total_docs / 7)
                end_idx = int(total_docs * 3 / 7)
            elif rank == 2:
                start_idx = int(total_docs * 3 / 7)
                end_idx = int(total_docs * 5 / 7)
            else:  # rank >= 3
                start_idx = int(total_docs * 5 / 7)
                end_idx = total_docs

            my_corpus_ids = corpus_ids[start_idx:end_idx]

            if rank == 0:
                logger.info(f"Encoding Corpus in batches across {world_size} GPU(s)... Warning: This might take a while!")
                logger.info(f"Load balancing enabled: Rank 0 gets {len(my_corpus_ids)} docs ({100*len(my_corpus_ids)/total_docs:.1f}%), other ranks ~{100*2/7:.1f}% each")
                logger.info(f"Total corpus size: {total_docs}, this rank will process: {len(my_corpus_ids)}")
        else:
            # Single GPU or no rank info - use even split
            corpus_ids_per_rank = np.array_split(corpus_ids, world_size)
            my_corpus_ids = corpus_ids_per_rank[rank].tolist()

            if rank == 0:
                logger.info(f"Encoding Corpus in batches across {world_size} GPU(s)... Warning: This might take a while!")
                logger.info(f"Total corpus size: {len(corpus_ids)}, this rank will process: {len(my_corpus_ids)}")

        # Each rank processes its own subset
        my_corpus_embeddings = []
        my_final_corpus_ids = []

        # Process in chunks
        itr = range(0, len(my_corpus_ids), self.corpus_chunk_size)
        for batch_num, batch_start in enumerate(itr):
            batch_end = min(batch_start + self.corpus_chunk_size, len(my_corpus_ids))
            batch_ids = my_corpus_ids[batch_start:batch_end]
            batch = [{"_id": corpus_id, "text": corpus[corpus_id]["text"], "title": corpus[corpus_id]["title"]}
                     for corpus_id in batch_ids]

            logger.info(f"Rank {rank}: Encoding batch {batch_num + 1}/{len(itr)}. Normalize: {normalize_embeddings}...")

            if self.output_passage_embeddings:
                sub_corpus_embeddings, sub_corpus_index = self.model.encode_corpus(
                    batch,
                    batch_size=self.batch_size,
                    show_progress_bar=False,
                    normalize_embeddings=normalize_embeddings,
                )
                if rank == 0:
                    self._add_mapping_ids(sub_corpus_index)
                my_final_corpus_ids.extend(sub_corpus_index)
            else:
                sub_corpus_embeddings = self.model.encode_corpus(
                    batch,
                    batch_size=self.batch_size,
                    show_progress_bar=False,
                    normalize_embeddings=normalize_embeddings,
                )

            my_corpus_embeddings.append(sub_corpus_embeddings)

        # Stack local embeddings
        if my_corpus_embeddings:
            my_corpus_embeddings = np.vstack(my_corpus_embeddings)
        else:
            my_corpus_embeddings = np.array([]).reshape(0, self.dim_size if hasattr(self, 'dim_size') else 0)

        logger.info(f"Rank {rank}: Finished encoding. Shape: {my_corpus_embeddings.shape}")

        # Gather embeddings from all ranks to rank 0
        if is_distributed:
            if self.output_passage_embeddings:
                gathered_ids = [None for _ in range(world_size)]
                dist.all_gather_object(gathered_ids, my_final_corpus_ids)
                if rank == 0:
                    final_corpus_ids = []
                    for ids in gathered_ids:
                        final_corpus_ids.extend(ids)

            if isinstance(my_corpus_embeddings, torch.Tensor):
                my_corpus_embeddings = my_corpus_embeddings.cpu().numpy()

            gathered_embeddings = [None for _ in range(world_size)]
            dist.all_gather_object(gathered_embeddings, my_corpus_embeddings)

            if rank == 0:
                corpus_embeddings = np.vstack(gathered_embeddings)
                logger.info(f"Rank 0: Gathered embeddings from all ranks. Total shape: {corpus_embeddings.shape}")

                expected_total = sum(emb.shape[0] for emb in gathered_embeddings)
                actual_total = corpus_embeddings.shape[0]
                logger.info(f"Rank 0: Expected {expected_total} embeddings, got {actual_total}")
                if expected_total != actual_total:
                    logger.error(f"Rank 0: MISMATCH! Lost {expected_total - actual_total} embeddings during gather!")
            else:
                corpus_embeddings = None

            dist.barrier()
        else:
            corpus_embeddings = my_corpus_embeddings
            if self.output_passage_embeddings:
                final_corpus_ids = my_final_corpus_ids

        # Only rank 0 continues with indexing preparation
        if is_distributed and rank != 0:
            return None, None

        logger.info("Indexing Passages into Faiss...")

        faiss_ids = [self.mapping.get(corpus_id) for corpus_id in final_corpus_ids]
        self.dim_size = corpus_embeddings.shape[1]

        return faiss_ids, corpus_embeddings

    def search(self, corpus, queries, top_k, score_function=str, **kwargs):
        assert score_function in self.score_functions
        normalize_embeddings = True if score_function == "cos_sim" else False

        if not self.faiss_index:
            self.index(corpus, score_function)

        query_ids = list(queries.keys())
        queries = [queries[qid] for qid in queries]
        logger.info(f"Computing Query Embeddings. Normalize: {normalize_embeddings}...")
        query_embeddings = self.model.encode_queries(
            queries,
            show_progress_bar=True,
            batch_size=self.batch_size,
            normalize_embeddings=normalize_embeddings,
            **kwargs
        )

        if self.output_passage_embeddings:
            top_k = top_k * self.model.data_collator.max_corpus_sent_num
        faiss_scores, faiss_doc_ids = self.faiss_index.search(query_embeddings, top_k, **kwargs)

        unfiltered_results = {}
        for idx in range(len(query_ids)):
            scores = [float(score) for score in faiss_scores[idx]]
            if len(self.rev_mapping) != 0:
                doc_ids = [self.rev_mapping[doc_id] for doc_id in faiss_doc_ids[idx]]
            else:
                doc_ids = [str(doc_id) for doc_id in faiss_doc_ids[idx]]

            query_id = query_ids[idx]
            self.results[query_id] = dict(zip(doc_ids, scores))

            if self.output_passage_embeddings:
                unfiltered_results[query_id] = self.results[query_id]
                filtered_results = {}
                seen_fulldocs = set()

                for doc_id, score in self.results[query_id].items():
                    if '-' in doc_id:
                        fulldoc_id = doc_id.rsplit('-', 1)[0]
                    else:
                        fulldoc_id = doc_id

                    if fulldoc_id not in seen_fulldocs:
                        seen_fulldocs.add(fulldoc_id)
                        filtered_results[fulldoc_id] = score

                self.results[query_id] = filtered_results

        if kwargs.get("return_unfiltered_results", False):
            return self.results, unfiltered_results

        return self.results

    def _index_multi(self, corpus, score_function=None, **kwargs):
        """
        Private helper for distributed multi-output encoding.
        Each rank processes a subset of corpus, then gathers to rank 0.

        Returns:
            outputs_dict: Dict[output_type, Dict["ids", "embeddings"]] or None (for non-rank-0)
        """
        import torch
        import torch.distributed as dist

        is_distributed = dist.is_available() and dist.is_initialized()

        if is_distributed:
            rank = dist.get_rank()
            world_size = dist.get_world_size()
            logger.info(f"Rank {rank}/{world_size}: Starting distributed multi-output encoding")
        else:
            rank = 0
            world_size = 1
            logger.info("Running multi-output encoding in single-process mode")

        corpus_ids = self._get_corpus_ids(corpus)
        normalize_embeddings = True if score_function == "cos_sim" else False

        # Split corpus_ids across ranks with load balancing
        if world_size > 1 and rank is not None:
            total_docs = len(corpus_ids)

            if rank == 0:
                start_idx = 0
                end_idx = int(total_docs / 7)
            elif rank == 1:
                start_idx = int(total_docs / 7)
                end_idx = int(total_docs * 3 / 7)
            elif rank == 2:
                start_idx = int(total_docs * 3 / 7)
                end_idx = int(total_docs * 5 / 7)
            else:  # rank >= 3
                start_idx = int(total_docs * 5 / 7)
                end_idx = total_docs

            my_corpus_ids = corpus_ids[start_idx:end_idx]

            if rank == 0:
                logger.info(f"Encoding Multi-Output Corpus across {world_size} GPU(s)... Warning: This might take a while!")
                logger.info(f"Load balancing enabled: Rank 0 gets {len(my_corpus_ids)} docs ({100*len(my_corpus_ids)/total_docs:.1f}%), other ranks ~{100*2/7:.1f}% each")
                logger.info(f"Total corpus size: {total_docs}, this rank will process: {len(my_corpus_ids)}")
        else:
            corpus_ids_per_rank = np.array_split(corpus_ids, world_size)
            my_corpus_ids = corpus_ids_per_rank[rank].tolist()

            if rank == 0:
                logger.info(f"Encoding Multi-Output Corpus across {world_size} GPU(s)... Warning: This might take a while!")
                logger.info(f"Total corpus size: {len(corpus_ids)}, this rank will process: {len(my_corpus_ids)}")

        my_outputs = {
            "doc": {"embeddings": [], "ids": []},
            "ctx_passages": {"embeddings": [], "ids": []},
            "passages": {"embeddings": [], "ids": []}
        }

        itr = range(0, len(my_corpus_ids), self.corpus_chunk_size)
        for batch_num, batch_start in enumerate(itr):
            batch_end = min(batch_start + self.corpus_chunk_size, len(my_corpus_ids))
            batch_ids = my_corpus_ids[batch_start:batch_end]
            batch = [{"_id": corpus_id, "text": corpus[corpus_id]["text"], "title": corpus[corpus_id]["title"]}
                     for corpus_id in batch_ids]

            logger.info(f"Rank {rank}: Encoding multi-output batch {batch_num + 1}/{len(itr)}. Normalize: {normalize_embeddings}...")

            chunk_outputs = self.model.encode_corpus_multi(
                batch,
                batch_size=self.batch_size,
                show_progress_bar=False,
                normalize_embeddings=normalize_embeddings
            )

            for output_type in ["doc", "ctx_passages", "passages"]:
                if chunk_outputs[output_type] is not None:
                    my_outputs[output_type]["embeddings"].append(chunk_outputs[output_type]["embeddings"])
                    my_outputs[output_type]["ids"].extend(chunk_outputs[output_type]["ids"])

        for output_type in ["doc", "ctx_passages", "passages"]:
            if my_outputs[output_type]["embeddings"]:
                my_outputs[output_type]["embeddings"] = np.vstack(my_outputs[output_type]["embeddings"])
                logger.info(f"Rank {rank}: Finished encoding {output_type}. Shape: {my_outputs[output_type]['embeddings'].shape}")
            else:
                my_outputs[output_type] = None

        if is_distributed:
            gathered_outputs = {}

            for output_type in ["doc", "ctx_passages", "passages"]:
                gathered_data = [None for _ in range(world_size)]
                dist.all_gather_object(gathered_data, my_outputs[output_type])

                if rank == 0:
                    if any(d is not None for d in gathered_data):
                        combined_embeddings = []
                        combined_ids = []

                        for data in gathered_data:
                            if data is not None:
                                combined_embeddings.append(data["embeddings"])
                                combined_ids.extend(data["ids"])

                        gathered_outputs[output_type] = {
                            "embeddings": np.vstack(combined_embeddings),
                            "ids": combined_ids
                        }
                        logger.info(f"Rank 0: Gathered {output_type} embeddings from all ranks. Total shape: {gathered_outputs[output_type]['embeddings'].shape}")
                    else:
                        gathered_outputs[output_type] = None

            dist.barrier()

            if rank != 0:
                return None
            else:
                return gathered_outputs
        else:
            return my_outputs

    def index_multi(self, corpus, score_function=None, overwrite=False, **kwargs):
        """
        Index corpus with multiple output types (HiPass-BERT only).
        Creates separate FAISS index for each enabled output.
        """
        import torch.distributed as dist

        if not overwrite and hasattr(self, 'indices') and self.indices:
            logger.info("Indices already exist. Use overwrite=True to rebuild.")
            return

        logger.info("Indexing corpus with multiple output types...")

        outputs = self._index_multi(corpus, score_function, **kwargs)

        is_distributed = dist.is_available() and dist.is_initialized()
        rank = dist.get_rank() if is_distributed else 0

        if outputs is None:
            logger.info(f"Rank {rank}: Waiting for rank 0 to complete indexing...")
            if is_distributed:
                dist.barrier()
            return

        logger.info("Building FAISS indices for each output type...")

        for output_type, data in outputs.items():
            if data is not None:
                embeddings = data["embeddings"]
                ids = data["ids"]

                self.mappings[output_type] = {i: doc_id for i, doc_id in enumerate(ids)}

                faiss_ids = np.array(range(len(ids)))
                self.dim_size = embeddings.shape[1]
                base_index = faiss.IndexFlatIP(self.dim_size)

                if self.use_gpu:
                    logger.info(f"Moving {output_type} index from CPU to GPU...")
                    gpu_index = faiss.index_cpu_to_all_gpus(base_index)
                    self.indices[output_type] = FaissIndex.build(faiss_ids, embeddings, gpu_index)
                else:
                    self.indices[output_type] = FaissIndex.build(faiss_ids, embeddings, base_index)

                logger.info(f"Indexed {len(ids)} {output_type} embeddings")

        self._build_parent_mappings()

        if is_distributed:
            dist.barrier()

    def _build_parent_mappings(self):
        """Build mapping from document IDs to their passage IDs."""
        self.doc_to_passages = {}
        self.passage_to_doc = {}

        for output_type in ["ctx_passages", "passages"]:
            if output_type in self.mappings:
                for passage_id in self.mappings[output_type].values():
                    if '-' in passage_id:
                        parent_id = passage_id.rsplit('-', 1)[0]

                        if parent_id not in self.doc_to_passages:
                            self.doc_to_passages[parent_id] = []
                        self.doc_to_passages[parent_id].append(passage_id)
                        self.passage_to_doc[passage_id] = parent_id

    def save_multi(self, output_dir, prefix, ext="flat"):
        for output_type in self.mappings:
            mapping = self.mappings[output_type]
            mapping_tsv_keys = ["beir_id", "faiss_id"]
            save_mappings_path = os.path.join(output_dir, f"{prefix}.{output_type}.{ext}.tsv")
            logger.info(f"Saving Faiss ID-mappings to path: {save_mappings_path}")
            save_dict_to_tsv(mapping, save_mappings_path, keys=mapping_tsv_keys)

            faiss_index = self.indices[output_type]
            save_faiss_path = os.path.join(output_dir, f"{prefix}.{output_type}.{ext}.faiss")
            logger.info(f"Saving Faiss Index to path: {save_faiss_path}")
            faiss_index.save(save_faiss_path)
            logger.info(f"Index size: {os.path.getsize(save_faiss_path) * 0.000001:.2f}MB")

        parent_mappings_path = os.path.join(output_dir, f"{prefix}.parent_mappings.json")
        logger.info(f"Saving parent mappings to path: {parent_mappings_path}")
        parent_mappings = {
            'doc_to_passages': self.doc_to_passages,
            'passage_to_doc': self.passage_to_doc
        }
        with open(parent_mappings_path, 'w') as f:
            json.dump(parent_mappings, f, indent=2)

    def _load_multi(self, input_dir, prefix, output_type, ext="flat"):
        input_mappings_path = os.path.join(input_dir, f"{prefix}.{output_type}.{ext}.tsv")
        if os.path.exists(input_mappings_path):
            logger.info(f"Loading Faiss ID-mappings from path: {input_mappings_path}")
            self.mappings[output_type] = _load_tsv_to_dict(input_mappings_path, header=True)
            rev_mapping = {v: k for k, v in self.mappings[output_type].items()}
            passage_ids = sorted(list(rev_mapping.values()))

            input_faiss_path = os.path.join(input_dir, f"{prefix}.{output_type}.{ext}.faiss")
            logger.info(f"Loading Faiss Index from path: {input_faiss_path}")

            return input_faiss_path, passage_ids
        return None, None

    def load_multi(self, input_dir, prefix="my-index", ext="flat"):
        for output_type in ["doc", "ctx_passages", "passages"]:
            input_faiss_path, passage_ids = self._load_multi(input_dir, prefix, output_type, ext)
            if input_faiss_path is not None:
                base_index = faiss.read_index(input_faiss_path)
                if self.use_gpu:
                    logger.info(f"Moving {output_type} Faiss Index from CPU to GPU...")
                    gpu_base_index = faiss.index_cpu_to_gpu(self.single_gpu, 0, base_index)
                    self.indices[output_type] = FaissIndex(gpu_base_index, passage_ids)
                else:
                    self.indices[output_type] = FaissIndex(base_index, passage_ids)

        parent_mappings_path = os.path.join(input_dir, f"{prefix}.parent_mappings.json")
        logger.info(f"Loading parent mappings from path: {parent_mappings_path}")
        with open(parent_mappings_path, 'r') as f:
            parent_mappings = json.load(f)
        self.doc_to_passages = parent_mappings.get('doc_to_passages', {})
        self.passage_to_doc = parent_mappings.get('passage_to_doc', {})


class CustomFlatIPFaissSearch(BaseFlatIPFaissSearch):
    """FAISS search for dict-based corpora (standard JSONL corpus)."""

    def _get_corpus_ids(self, corpus):
        return list(corpus.keys())


class StreamedFlatIPFaissSearch(BaseFlatIPFaissSearch):
    """FAISS search for SQLite-backed streaming corpora (StreamingCorpus)."""

    def _get_corpus_ids(self, corpus):
        return corpus.ids
