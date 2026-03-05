import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import os
import random
import json
import importlib.util
import sys
import datetime
if importlib.util.find_spec("faiss") is not None:
    import faiss
import dotenv
dotenv.load_dotenv()
from tqdm import tqdm
import torch
import torch.distributed as dist

from hipassbert.arguments import DataTrainingArguments, ModelArguments
from hipassbert.data_handler import DataCollatorForEvaluatingBert, DataCollatorForEvaluatingHiPassBert, VaultDataLoader
from hipassbert.modeling_retriever import HiPassBertRetriever,BertRetriever,SiameseRetriever
from hipassbert.modeling_hipassbert import HiPassBert
from hipassbert.modeling_utils import *


from beir.retrieval.evaluation import EvaluateRetrieval
from beir.retrieval.search.dense import FlatIPFaissSearch
from hipassbert.search import StreamedFlatIPFaissSearch, CustomFlatIPFaissSearch
from transformers import AutoTokenizer, HfArgumentParser,TrainingArguments,BertModel,DPRContextEncoder, DPRQuestionEncoder

STORAGE_DIR = os.getenv("STORAGE_DIR")


def setup_distributed():
    """Initialize distributed training if running with torchrun."""
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        # Running with torchrun
        rank = int(os.environ["RANK"])
        world_size = int(os.environ['WORLD_SIZE'])
        if 'LOCAL_RANK' in os.environ:
            local_rank = int(os.environ['LOCAL_RANK'])
        else:
            local_rank = rank % torch.cuda.device_count()

        # Initialize the process group only if not already initialized
        if not dist.is_initialized():
            # Set timeout to 10 hours (36000s) to accommodate rank 0's slower encoding
            timeout_seconds = 36000
            dist.init_process_group(
                backend='nccl',
                timeout=datetime.timedelta(seconds=timeout_seconds)
            )
            log_message(f"Initialized distributed evaluation: Rank {rank}/{world_size}, Local Rank {local_rank}, Timeout: {timeout_seconds}s ({timeout_seconds/3600:.1f}h)")
        else:
            log_message(f"Distributed already initialized: Rank {rank}/{world_size}, Local Rank {local_rank}")

        # Set the device for this process
        torch.cuda.set_device(local_rank)

        # Log GPU info for debugging
        log_message(f"Rank {rank}: CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'not set')}")
        log_message(f"Rank {rank}: torch.cuda.device_count()={torch.cuda.device_count()}")
        log_message(f"Rank {rank}: torch.cuda.current_device()={torch.cuda.current_device()}")

        return rank, world_size, local_rank
    else:
        # Not running distributed
        log_message("Running in single-process mode")
        return 0, 1, 0


def cleanup_distributed():
    """Clean up distributed training."""
    if dist.is_initialized():
        dist.destroy_process_group()

def get_data_collator(model_args, data_args):
    tokenizer=AutoTokenizer.from_pretrained(data_args.tokenizer_name)
    if model_args.model_type=="hierarchical":
        pass  # Reserved for forks
    elif model_args.model_type=="hipassbert":
        data_collator=DataCollatorForEvaluatingHiPassBert(
                tokenizer,
                data_args.max_query_length,
                data_args.max_corpus_length,
                data_args.max_corpus_sent_num,
                ncls_window_size=model_args.ncls_window_size,
                nosummary_fct=data_args.nosummary_fct
            )
    elif (model_args.model_type=="bert") or (model_args.model_type=="dpr"):
        data_collator=DataCollatorForEvaluatingBert(
                tokenizer,
                data_args.max_query_length,
                data_args.max_corpus_length,
                data_args.max_corpus_sent_num,
                model_args.output_passage_embeddings,
                nosummary_fct=data_args.nosummary_fct
            )
            
    # elif model_args.model_type=="YOUR_MODEL"  # You can implement your data collator here. 
        
    return data_collator
        

def get_model(model_args, data_args, device=None):
    data_collator = get_data_collator(model_args, data_args)

    log_message("Loading model.")

    # If device is provided, set it as default before loading
    if device is not None and torch.cuda.is_available():
        torch.cuda.set_device(device)
    if model_args.model_type=="hierarchical":
        pass  # Reserved for forks
    elif model_args.model_type=="hipassbert":
        encoder = HiPassBert.from_pretrained(
                model_args.model_name_or_path,
                ncls_window_size=model_args.ncls_window_size,
                doc_token_init=model_args.doc_token_init,
                output_attentions=model_args.output_attentions, 
                output_doc_embedding=model_args.output_doc_embedding, 
                output_ctx_passage_embeddings=model_args.output_ctx_passage_embeddings, 
                output_passage_embeddings=model_args.output_passage_embeddings
            )
        model = HiPassBertRetriever(
                model=encoder,
                normalize=data_args.normalize,
                data_collator=data_collator,
                loss_function=data_args.loss_function,
                output_ctx_passage_embeddings=model_args.output_ctx_passage_embeddings, 
                output_passage_embeddings=model_args.output_passage_embeddings
            )
    elif model_args.model_type=="bert":
        encoder = BertModel.from_pretrained(
                model_args.model_name_or_path
            )
        model = BertRetriever(
                model=encoder, 
                normalize=data_args.normalize,
                loss_function=data_args.loss_function, 
                data_collator=data_collator, 
                output_passage_embeddings=model_args.output_passage_embeddings
            )     
    elif model_args.model_type=="dpr":
        ctx_encoder = DPRContextEncoder.from_pretrained(model_args.ctx_model_name_or_path)
        q_encoder = DPRQuestionEncoder.from_pretrained(model_args.q_model_name_or_path)
        model = SiameseRetriever(ctx_encoder=ctx_encoder,
                                 q_encoder=q_encoder,
                                normalize=data_args.normalize,
                                loss_function=data_args.loss_function, 
                                data_collator=data_collator
                                )
    model.eval()

    return model


def get_dataloader(model, model_args, data_args, training_args):
    # inter_block_encoder is always True for hierarchical models
    if data_args.corpus_chunk_size is not None:
        corpus_chunk_size = data_args.corpus_chunk_size
    elif (model_args.model_type=="bert") or (model_args.model_type=="dpr"):
        corpus_chunk_size = 1000
    else:
        corpus_chunk_size = 50000

    dataloader = VaultDataLoader(data_args.task)
    corpus, queries, qrels = dataloader.load(split="test")

    # Enable GPU for FAISS when using distributed training
    use_gpu = torch.cuda.is_available()

    if dataloader.corpus_file.endswith("db"):
        faiss_search = StreamedFlatIPFaissSearch(model, batch_size=training_args.eval_batch_size, corpus_chunk_size=corpus_chunk_size, use_gpu=use_gpu, output_passage_embeddings=model_args.output_passage_embeddings)
    else:
        faiss_search = CustomFlatIPFaissSearch(model, batch_size=training_args.eval_batch_size, corpus_chunk_size=corpus_chunk_size, use_gpu=use_gpu, output_passage_embeddings=model_args.output_passage_embeddings)

    return faiss_search, corpus, queries, qrels


def index_corpus(corpus, faiss_search, training_args, model_args, rank=0):
    # Only rank 0 checks for existing index and saves
    if rank == 0:
        if training_args.overwrite_output_dir or not os.path.exists(os.path.join(training_args.output_dir, "default.flat.tsv")):
            log_message("Indexing.")
            faiss_search.index(corpus=corpus, score_function="dot")
            log_message("Saving.")
            faiss_search.save(training_args.output_dir, prefix="default")
        else:
            faiss_search.load(training_args.output_dir, prefix="default")
            log_message("Already indexed, loading.")
    else:
        # Non-zero ranks participate in distributed indexing
        faiss_search.index(corpus=corpus, score_function="dot")


def retrieve_and_eval(corpus, queries, qrels, faiss_search, training_args, model_args, rank=0):
    # Only rank 0 performs retrieval and evaluation
    if rank != 0:
        return

    # retriever = EvaluateRetrieval(faiss_search, score_function="dot")
    retriever = CustomEvaluateRetrieval(faiss_search, score_function="dot")

    log_message("Retrieving.")
    results = retriever.retrieve(corpus, queries)

    # Sanitize results and qrels
    results = {str(qid): {str(docid): float(score) for docid, score in docs.items()}
       for qid, docs in results.items()}
    qrels = {str(qid): {str(docid): int(rel) for docid, rel in docs.items()}
            for qid, docs in qrels.items()}

    log_message("Evaluating.")
    ndcg, _map, recall, precision, mrr = retriever.evaluate(qrels, results, retriever.k_values)


    metrics_path = os.path.join(training_args.output_dir, f"{training_args.run_name}_metrics.txt")
    with open(metrics_path, "w") as metrics_file:
        metrics_file.write("Retriever evaluation for k in: {}".format(retriever.k_values))
        metrics_file.write(f"\nNDCG: {ndcg}\nRecall: {recall}\nPrecision: {precision}\nMAP: {_map}\nMRR: {mrr}\n")

def main():
    # Initialize distributed training if available
    rank, world_size, local_rank = setup_distributed()

    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, TrainingArguments))
    if len(sys.argv) <=1 :
        # TODO: Remove configs maybe?
        config_path = os.path.join(os.getcwd(), os.path.join("configs", "hipassbert_summ.json"))
        model_args, data_args, training_args = parser.parse_json_file(json_file=config_path, allow_extra_keys=True)
    else:
        model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    model_args: ModelArguments
    data_args: DataTrainingArguments
    training_args: TrainingArguments

    print(model_args)
    print(data_args)
    print(training_args)

    # Only rank 0 creates output directory and writes logs
    if rank == 0:
        os.makedirs(training_args.output_dir, exist_ok=True)

        # TODO: Remove
        log_note_path = os.path.join(training_args.output_dir, "slurm_ids.txt")
        with open(log_note_path, "a") as log_file:
            slurm_id = os.environ["SLURM_JOB_ID"] if "SLURM_JOB_ID" in os.environ else "local"
            log_file.write(f"Evaluating Job Slurm ID: {slurm_id}; Computer: {os.uname()[1]}; Distributed: {world_size} GPUs\n")

        log_message(f"========================= Evaluating run {training_args.run_name} =========================\n| Model Type: {model_args.model_type}\n| Model: {model_args.model_name_or_path}\n| Task: {data_args.task}\n| Output dir: {training_args.output_dir}\n", print_message=True)

    # Set CUDA device BEFORE loading model to prevent GPU 0 allocation
    if torch.cuda.is_available() and dist.is_initialized():
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
        model = get_model(model_args, data_args, device=device)
    else:
        device = None
        model = get_model(model_args, data_args)

    # Move model to the correct GPU for this rank
    if torch.cuda.is_available() and dist.is_initialized():
        model = model.to(device)
        log_message(f"Rank {rank}: Model moved to {device}")

        # Clear any cached memory from GPU 0 if this is not rank 0
        if rank != 0:
            torch.cuda.empty_cache()
            log_message(f"Rank {rank}: Cleared CUDA cache")

    faiss_search, corpus, queries, qrels = get_dataloader(model, model_args, data_args, training_args)

    index_corpus(corpus, faiss_search, training_args, model_args, rank=rank)

    if rank == 0:
        log_message(f"========================= Results for: {training_args.run_name}.=========================")
    retrieve_and_eval(corpus, queries, qrels, faiss_search, training_args, model_args, rank=rank)

    # Clean up distributed
    cleanup_distributed()

    if rank == 0:
        log_message(f"Rank {rank}: Evaluation complete!")

if __name__ == "__main__":

    main()