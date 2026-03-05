from .modeling_utils import *
import torch
from torch import Tensor, nn
import torch.distributed as dist
import torch.nn.functional as F
from beir.retrieval.models.util import extract_corpus_sentences
from tqdm import trange
from .data_handler import DataCollatorForEvaluatingBert

def compute_multi_passage_loss(loss_fct, co_query_embeddings, co_corpus_embeddings, multi_loss_aggregation, weights=None):
    """
    Compute loss for multi-passage embeddings or dict of multiple output types.

    Args:
        loss_fct: Loss function (contrastive or cross-entropy)
        co_query_embeddings: Query embeddings [B, D]
        co_corpus_embeddings: Either tensor [B, N, D] or dict of tensors (HiPass-BERT only)
        multi_loss_aggregation: How to aggregate passage losses
        weights: Dict of weights for each output type (only used with dict input)
    """

    # Handle dict input (HiPass-BERT multi-output mode)
    if isinstance(co_corpus_embeddings, dict):
        losses = {}

        # Compute loss for each enabled output type
        for key, emb in co_corpus_embeddings.items():
            if emb is not None:
                if len(emb.size()) > 2:  # Multi-passage [B, N, D]
                    # Recursively call for multi-passage loss
                    losses[key] = compute_multi_passage_loss(loss_fct, co_query_embeddings, emb, multi_loss_aggregation, weights)
                else:  # Single embedding [B, D]
                    losses[key] = loss_fct(co_query_embeddings, emb)

        # Prioritize DOC token if enabled
        if "doc" in losses:
            return losses["doc"]
        else:
            # Weighted average (hardcoded equal weights)
            if weights is None:
                weights = {"ctx_passages": 1.0, "passages": 1.0}

            total_loss = sum(weights.get(k, 1.0) * v for k, v in losses.items())
            weight_sum = sum(weights.get(k, 1.0) for k in losses.keys())
            return total_loss / weight_sum if weight_sum > 0 else 0.0

    # Original tensor behavior (backwards compatible)
    else:
        total_loss = []
        num_passages = co_corpus_embeddings.size(1)

        for i in range(num_passages):
            passage_embeddings = co_corpus_embeddings[:, i, :]
            loss = loss_fct(co_query_embeddings, passage_embeddings)
            total_loss.append(loss)

        if multi_loss_aggregation=="average":
            final_loss = torch.mean(torch.stack(total_loss))
        elif multi_loss_aggregation=="min":
            final_loss = torch.min(torch.stack(total_loss))
        elif multi_loss_aggregation.startswith("top_"):
            k = int(multi_loss_aggregation.split("_")[1])
            top_k_losses, _ = torch.topk(torch.stack(total_loss), k, largest=False)
            final_loss = torch.mean(top_k_losses)
        elif multi_loss_aggregation.startswith("median"):
            stacked_losses = torch.stack(total_loss)
            median_loss = torch.median(stacked_losses)
            # Select losses below the median
            below_median_mask = stacked_losses < median_loss
            below_median_losses = stacked_losses[below_median_mask]

            # Handle edge case where no losses are below median (all equal)
            if below_median_losses.numel() > 0:
                final_loss = torch.mean(below_median_losses)
            else:
                final_loss = median_loss

        return final_loss


def compute_contrastive_loss(co_query_embeddings, co_corpus_embeddings, **kwargs):
        
    similarities_1 = torch.matmul(co_query_embeddings, co_corpus_embeddings.transpose(0, 1))
    similarities_2 = torch.matmul(co_query_embeddings, co_query_embeddings.transpose(0, 1))
    similarities_2.fill_diagonal_(float('-inf'))

    similarities=torch.cat([similarities_1,similarities_2],dim=1)
    labels=torch.arange(similarities.shape[0],dtype=torch.long,device=similarities.device)
    co_loss = F.cross_entropy(similarities, labels) * dist.get_world_size()
    return co_loss

def compute_cross_entropy_loss(co_query_embeddings, co_corpus_embeddings, **kwargs):
    similarities = torch.matmul(co_query_embeddings, co_corpus_embeddings.transpose(0, 1))
    labels=torch.arange(similarities.shape[0],dtype=torch.long,device=similarities.device)

    co_loss = F.cross_entropy(similarities, labels) * dist.get_world_size()
    return co_loss


LOSS_FUNCTIONS = {
    "contrastive": compute_contrastive_loss,
    "cross_entropy": compute_cross_entropy_loss,
}


class BertRetriever(nn.Module):
    def __init__(self,
                 model,
                 data_collator=DataCollatorForEvaluatingBert("bert-base-uncased", 512, 512, 8), 
                 normalize=False, 
                 loss_function="contrastive", 
                 **kwargs):
        super().__init__()
        self.encoder=model
        # self.batch_size=batch_size
        self.sep=" [SEP] "
        self.data_collator = data_collator
        self.normalize = normalize
        self.loss_fct = LOSS_FUNCTIONS[loss_function]
        # Renamed for consistency (backwards compatible)
        self.multi_loss_aggregation = kwargs.get("multi_loss_aggregation", "average")

    def save_pretrained(self, output_dir: str):
        self.encoder.save_pretrained(output_dir)

    def _gather_tensor(self, t: Tensor):
        all_tensors = [torch.empty_like(t) for _ in range(dist.get_world_size())]
        dist.all_gather(all_tensors, t)
        all_tensors[dist.get_rank()] = t
        return all_tensors

    def forward(self, query_input_ids, query_attention_mask, corpus_input_ids, corpus_attention_mask):
        query_embeddings=self.encoder(query_input_ids,query_attention_mask,return_dict=True).last_hidden_state[:, 0]
        corpus_embeddings=self.encoder(corpus_input_ids,corpus_attention_mask,return_dict=True).last_hidden_state[:, 0]
        co_query_embeddings = torch.cat(self._gather_tensor(query_embeddings.contiguous()))
        co_corpus_embeddings = torch.cat(self._gather_tensor(corpus_embeddings.contiguous()))
        co_loss = self.loss_fct(co_query_embeddings, co_corpus_embeddings)
        return (co_loss,)

    
    def encode_queries(self, queries, batch_size,**kwargs):
        query_embeddings = []
        verbose = kwargs.get("verbose", True)
        range_fct = trange if verbose else range
        with torch.no_grad():
            for start_idx in range_fct(0, len(queries), batch_size):
                sub_queries = queries[start_idx:start_idx + batch_size]
                query_outputs = self.tokenize(sub_queries)
                if isinstance(query_outputs, dict):
                    query_outputs = query_outputs["doc"]
                query_embeddings.append(query_outputs)

        co_query_embeddings = torch.cat(query_embeddings)

        # Normalize if requested (self.normalize takes priority over passed parameter)
        if kwargs.get("normalize_embeddings", self.normalize):
            co_query_embeddings = F.normalize(co_query_embeddings, p=2, dim=1)

        return co_query_embeddings.cpu()
    

    def encode_corpus(self, corpus, batch_size, **kwargs):
        corpus_embeddings = []
        corpus_index = []
        sentences = extract_corpus_sentences(corpus=corpus, sep=self.sep)

        verbose = kwargs.get("verbose", True)
        range_fct = trange if verbose else range
        with torch.no_grad():
            for start_idx in range_fct(0, len(sentences), batch_size):

                sub_sentences = sentences[start_idx : start_idx + batch_size]
                corpus_outputs = self.tokenize(sub_sentences)
                if isinstance(corpus_outputs, dict):
                    corpus_outputs = corpus_outputs["doc"]
                corpus_embeddings.append(corpus_outputs)

        co_corpus_embeddings = torch.cat(corpus_embeddings)

        # Normalize if requested (self.normalize takes priority over passed parameter)
        if kwargs.get("normalize_embeddings", self.normalize):
            co_corpus_embeddings = F.normalize(co_corpus_embeddings, p=2, dim=1)

        return co_corpus_embeddings.cpu()
    
    
    def tokenize(self, sub_input):
        ctx_input = self.data_collator(sub_input)
        ctx_input_ids = ctx_input["input_ids"].to(self.encoder.device)
        ctx_attention_mask = ctx_input["attention_mask"].to(self.encoder.device)
        ctx_outputs = self.encoder(ctx_input_ids, ctx_attention_mask).last_hidden_state[:, 0]

        return ctx_outputs
    
    def eval(self, device=None):
        """Set model to evaluation mode.

        Args:
            device: Target device (e.g., "cuda:0", "cuda:1").
                    If None, keeps current device or uses cuda:0 if on CPU.
        """
        self.encoder.eval()

        # Only move to device if specified or if currently on CPU
        if device is not None:
            self.encoder.to(device)
        elif not hasattr(self.encoder, 'device') or str(next(self.encoder.parameters()).device).startswith('cpu'):
            # Default to cuda:0 only if currently on CPU and no device specified
            if torch.cuda.is_available():
                self.encoder.to("cuda:0")
        # Otherwise, keep current device (respects distributed placement)

        self.training = False
        return self

class HiPassBertRetriever(BertRetriever):
    def forward(self, query_input_ids, query_attention_mask, corpus_input_ids, corpus_attention_mask, **kwargs):

        corpus_embeddings = self.encoder(corpus_input_ids, corpus_attention_mask)
        query_embeddings = self.encoder(query_input_ids, query_attention_mask)

        # Handle dict returns (HiPass-BERT multi-output)
        if isinstance(corpus_embeddings, dict):
            # For dict mode, use first available embedding type for queries (doc preferred)
            if isinstance(query_embeddings, dict):
                if "doc" in query_embeddings and query_embeddings["doc"] is not None:
                    co_query_embeddings = torch.cat(self._gather_tensor(query_embeddings["doc"].contiguous()))
                else:
                    # Fallback to first available
                    for key in ["ctx_passages", "passages"]:
                        if key in query_embeddings and query_embeddings[key] is not None:
                            co_query_embeddings = query_embeddings[key][:, 0, :]  # Use first passage
                            co_query_embeddings = torch.cat(self._gather_tensor(co_query_embeddings.contiguous()))
                            break
            else:
                co_query_embeddings = torch.cat(self._gather_tensor(query_embeddings.contiguous()))

            # Gather corpus embeddings for each type
            co_corpus_embeddings = {}
            for key, emb in corpus_embeddings.items():
                if emb is not None:
                    co_corpus_embeddings[key] = torch.cat(self._gather_tensor(emb.contiguous()))

            # Compute loss with dict
            co_loss = compute_multi_passage_loss(self.loss_fct, co_query_embeddings, co_corpus_embeddings, self.multi_loss_aggregation)

        # Handle tensor returns (standard)
        else:
            co_query_embeddings = torch.cat(self._gather_tensor(query_embeddings.contiguous()))
            co_corpus_embeddings = torch.cat(self._gather_tensor(corpus_embeddings.contiguous()))

            co_loss = self.loss_fct(co_query_embeddings, co_corpus_embeddings)

        return (co_loss,)
    
    def tokenize(self, sub_input):
        ctx_input = self.data_collator(sub_input)
        ctx_input_ids = ctx_input["input_ids"].to(self.encoder.device)
        ctx_attention_mask = ctx_input["attention_mask"].to(self.encoder.device)
        ctx_outputs = self.encoder(ctx_input_ids, ctx_attention_mask) # No last_hidden_state

        return ctx_outputs

    def tokenize_multi(self, sub_input):
        """
        Tokenize and return dict of all enabled outputs (HiPass-BERT multi-output).
        Used for evaluation with multiple output types.
        """
        ctx_input = self.data_collator(sub_input)
        ctx_input_ids = ctx_input["input_ids"].to(self.encoder.device)
        ctx_attention_mask = ctx_input["attention_mask"].to(self.encoder.device)

        outputs_dict = self.encoder(ctx_input_ids, ctx_attention_mask)

        # Add indices if available (for passage-level outputs)
        if "index" in ctx_input:
            outputs_dict["indices"] = ctx_input["index"]

        return outputs_dict

    def encode_corpus_multi(self, corpus, batch_size, **kwargs):
        """
        Encode corpus with multiple output types (HiPass-BERT only).
        Returns dict of embeddings and indices for each enabled type.

        Returns:
            dict: {
                "doc": {"embeddings": np.array, "ids": list},
                "ctx_passages": {"embeddings": np.array, "ids": list},
                "passages": {"embeddings": np.array, "ids": list}
            }
        """
        outputs = {
            "doc": {"embeddings": [], "ids": []},
            "ctx_passages": {"embeddings": [], "ids": []},
            "passages": {"embeddings": [], "ids": []},
        }

        sentences = extract_corpus_sentences(corpus=corpus, sep=self.sep)

        verbose = kwargs.get("verbose", True)
        range_fct = trange if verbose else range

        with torch.no_grad():
            for start_idx in range_fct(0, len(sentences), batch_size):
                sub_sentences = sentences[start_idx : start_idx + batch_size]
                sub_corpus = corpus[start_idx : start_idx + batch_size]

                # Get dict of outputs
                ctx_outputs_dict = self.tokenize_multi(sub_sentences)

                # Process each output type
                for output_type in ["doc", "ctx_passages", "passages"]:
                    emb = ctx_outputs_dict.get(output_type)
                    if emb is None:
                        continue

                    if output_type == "doc":
                        # Single embedding per document
                        doc_ids = [item["_id"] for item in sub_corpus]
                        outputs["doc"]["embeddings"].append(emb.cpu())
                        outputs["doc"]["ids"].extend(doc_ids)

                    else:  # Passage-level outputs
                        # Multiple embeddings per document
                        # Create passage IDs: "doc_id-passage_idx"
                        indices = ctx_outputs_dict.get("indices", [])
                        doc_ids = [item["_id"] for item in sub_corpus]

                        # Flatten passage embeddings [B, N, D] -> [B*N, D]
                        if len(emb.size()) == 3:
                            B, N, D = emb.size()
                            emb_flat = emb.view(B * N, D)
                        else:
                            emb_flat = emb
                            B = emb.size(0)
                            N = 1

                        # Create passage IDs
                        passage_ids = []
                        for doc_idx in range(B):
                            for block_idx in range(N):
                                passage_ids.append(f"{doc_ids[doc_idx]}-{block_idx}")

                        outputs[output_type]["embeddings"].append(emb_flat.cpu())
                        outputs[output_type]["ids"].extend(passage_ids)

        # Concatenate embeddings and convert to numpy
        for output_type in ["doc", "ctx_passages", "passages"]:
            if outputs[output_type]["embeddings"]:
                outputs[output_type]["embeddings"] = torch.cat(outputs[output_type]["embeddings"]).numpy()
            else:
                outputs[output_type] = None

        return outputs


class SiameseRetriever(BertRetriever):
    def __init__(self, 
                 ctx_encoder,
                 q_encoder,
                 data_collator=DataCollatorForEvaluatingBert("bert-base-uncased", 512, 512, 8), 
                 normalize=False, 
                 loss_function="contrastive"):
        super().__init__(None, data_collator, normalize, loss_function)

        self.encoder = None
        self.ctx_encoder = ctx_encoder
        self.q_encoder = q_encoder

    
    def tokenize(self, sub_input, encoder):
        input = self.data_collator(sub_input)
        input_ids = input["input_ids"].to(encoder.device)
        attention_mask = input["attention_mask"].to(encoder.device)
        outputs = encoder(input_ids, attention_mask).pooler_output

        return outputs
    
    def encode_corpus(self, corpus, batch_size, **kwargs):
        corpus_embeddings = []
        sentences = extract_corpus_sentences(corpus=corpus, sep=self.sep)

        with torch.no_grad():
            for start_idx in trange(0, len(sentences), batch_size):

                sub_sentences = sentences[start_idx : start_idx + batch_size]

                corpus_embeddings.append(self.tokenize(sub_sentences, self.ctx_encoder))

        co_corpus_embeddings = torch.cat(corpus_embeddings)

        # Normalize if requested (self.normalize takes priority over passed parameter)
        if kwargs.get("normalize_embeddings", self.normalize):
            co_corpus_embeddings = F.normalize(co_corpus_embeddings, p=2, dim=1)

        return co_corpus_embeddings.cpu()
    
    
    def encode_queries(self, queries, batch_size,**kwargs):
        query_embeddings = []
        with torch.no_grad():
            for start_idx in trange(0, len(queries), batch_size):
                sub_queries = queries[start_idx:start_idx + batch_size]
                query_embeddings.append(self.tokenize(sub_queries, self.q_encoder))

        co_query_embeddings = torch.cat(query_embeddings)

        # Normalize if requested (self.normalize takes priority over passed parameter)
        if kwargs.get("normalize_embeddings", self.normalize):
            co_query_embeddings = F.normalize(co_query_embeddings, p=2, dim=1)

        return co_query_embeddings.cpu()
    
    
    def eval(self, device=None):
        """Set model to evaluation mode.

        Args:
            device: Target device (e.g., "cuda:0", "cuda:1").
                    If None, keeps current device or uses cuda:0 if on CPU.
        """
        self.ctx_encoder.eval()
        self.q_encoder.eval()

        # Only move to device if specified or if currently on CPU
        if device is not None:
            self.ctx_encoder.to(device)
            self.q_encoder.to(device)
        elif not hasattr(self.ctx_encoder, 'device') or str(next(self.ctx_encoder.parameters()).device).startswith('cpu'):
            # Default to cuda:0 only if currently on CPU and no device specified
            if torch.cuda.is_available():
                self.ctx_encoder.to("cuda:0")
                self.q_encoder.to("cuda:0")
        # Otherwise, keep current device (respects distributed placement)

        self.training = False
        return self