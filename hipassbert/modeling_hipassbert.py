import torch
from transformers import BertModel
from transformers.models.bert.modeling_bert import BertEmbeddings,BertLayer,BertOnlyMLMHead,BertPreTrainedModel,BertConfig
from torch import Tensor, nn
from typing import Optional
from .enhancedDecoder import BertLayerForDecoder


class HiPassBertConfig(BertConfig):
    model_type = "hipassbert"

    def __init__(self, ncls_window_size=1, **kwargs):
        super().__init__(**kwargs)
        self.ncls_window_size = ncls_window_size


# Mean pooling useful for encoder based models with Mean Pooling usually used with cosine similarity and normalization.
def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output # First element of model_output contains all token embeddings
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)

# CLS pooling useful for encoder based models with CLS Pooling usually used with dot-product similarity.
def cls_pooling(model_output, attention_mask=None):
    return model_output.last_hidden_state[:, 0, :]  # CLS token is first token


class HiPassBertEmbeddings(BertEmbeddings):
    def __init__(self, config, **kwargs):
        super().__init__(config)
        self.ncls_window_size = kwargs.get("window_size", 1)

    def add_blockwise_ncls_tokens(self, inputs_embeds, attention_mask, window_size):
        """
        Add neighboring CLS (NCLS) tokens to each block within a window.

        Args:
            inputs_embeds: [B, N, L, D] - embeddings for N blocks
            attention_mask: [B, N, L] - attention mask
            window_size: int - number of neighbors on each side

        Returns:
            new_embeds: [B, N, L+2*window_size, D]
            new_masks: [B, N, L+2*window_size]
        """
        B, N, L, D = inputs_embeds.shape
        cls_embeds = inputs_embeds[:, :, 0, :]  # [B, N, D]

        new_L = L + 2 * window_size
        new_embeds = torch.zeros(B, N, new_L, D, device=inputs_embeds.device, dtype=inputs_embeds.dtype)
        new_masks = torch.zeros(B, N, new_L, device=attention_mask.device, dtype=attention_mask.dtype)

        # Position 0: CLS
        new_embeds[:, :, 0, :] = inputs_embeds[:, :, 0, :]
        new_masks[:, :, 0] = attention_mask[:, :, 0]

        # Positions 1 to window_size: Left NCLS using torch.roll
        for offset in range(1, window_size + 1):
            # Block i gets CLS from block i-offset
            left_cls = torch.roll(cls_embeds, shifts=offset, dims=1)
            new_embeds[:, :, offset, :] = left_cls
            # Attention mask: only valid for blocks >= offset (handles edge)
            new_masks[:, offset:, offset] = 1

        # Positions window_size+1 to window_size+L-1: Regular tokens
        new_embeds[:, :, window_size+1:window_size+L, :] = inputs_embeds[:, :, 1:, :]
        new_masks[:, :, window_size+1:window_size+L] = attention_mask[:, :, 1:]

        # Positions window_size+L to 2*window_size+L-1: Right NCLS
        for offset in range(1, window_size + 1):
            # Block i gets CLS from block i+offset
            right_cls = torch.roll(cls_embeds, shifts=-offset, dims=1)
            right_pos = window_size + L - 1 + offset
            new_embeds[:, :, right_pos, :] = right_cls
            # Attention mask: only valid for blocks < N-offset
            new_masks[:, :N-offset, right_pos] = 1

        return new_embeds, new_masks

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.LongTensor] = None,
        token_type_ids: Optional[torch.LongTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        past_key_values_length: int = 0,
    ) -> torch.Tensor:
        if input_ids is not None:
            input_shape = input_ids.size()
        else:
            input_shape = inputs_embeds.size()[:-1]

        # Infer block shape
        batch_size, num_blocks, seq_length = input_shape

        # Calculate real sequence length after NCLS expansion
        if num_blocks > 1:
            real_seq_length = seq_length + 2 * self.ncls_window_size
        else:
            real_seq_length = seq_length

        if position_ids is None:
            position_ids = self.position_ids[:, past_key_values_length : real_seq_length + past_key_values_length]

        if token_type_ids is None:
            if hasattr(self, "token_type_ids"):
                buffered_token_type_ids = self.token_type_ids[:, :seq_length]
                buffered_token_type_ids_expanded = buffered_token_type_ids.expand(batch_size, num_blocks, seq_length)
                token_type_ids = buffered_token_type_ids_expanded
            else:
                token_type_ids = torch.zeros(input_shape, dtype=torch.long, device=self.position_ids.device)

        if inputs_embeds is None:
            inputs_embeds = self.word_embeddings(input_ids)

        # Add blockwise NCLS tokens if multiple blocks
        if num_blocks > 1:
            block_input_embeds, block_attention_mask = self.add_blockwise_ncls_tokens(
                inputs_embeds, attention_mask, self.ncls_window_size
            )
            # Expand token_type_ids to match new sequence length
            token_type_ids = torch.zeros(
                (batch_size, num_blocks, real_seq_length),
                dtype=torch.long,
                device=token_type_ids.device
            )
        else:
            block_input_embeds = inputs_embeds
            block_attention_mask = attention_mask

        token_type_embeddings = self.token_type_embeddings(token_type_ids)
        embeddings = block_input_embeds + token_type_embeddings

        if self.position_embedding_type == "absolute":
            position_embeddings = self.position_embeddings(position_ids)
            embeddings += position_embeddings

        embeddings = self.LayerNorm(embeddings)
        embeddings = self.dropout(embeddings)

        if attention_mask is not None:
            return embeddings, block_attention_mask
        else:
            return embeddings


class BlockLevelContextawareEncoder(nn.Module):
    def __init__(self, config, **kwargs):
        super().__init__()
        self.config = config
        self.text_encoding_layer = nn.ModuleList([BertLayer(config) for _ in range(config.num_hidden_layers)])
        self.information_exchanging_layer = nn.ModuleList([BertLayer(config) for _ in range(config.num_hidden_layers)])
        # Defaults: inter_block_encoder=True, doc_token=True

    def forward(
        self,
        hidden_states,
        attention_mask,
        reduce_hidden_states,
        node_mask,
    ):
        _, L_, D = hidden_states.shape
        B, _, _, N_ = node_mask.shape
        N=N_-1
        for i, layer_module in enumerate(self.text_encoding_layer):
            # inter_block_encoder = True, so first layer has special attention mask
            if i > 0:
                layer_outputs = layer_module(hidden_states, attention_mask, output_attentions=self.config.output_attentions)
            else:
                temp_attention_mask = attention_mask.clone()
                temp_attention_mask[:,:,:,0] = -10000.0
                layer_outputs = layer_module(hidden_states, temp_attention_mask, output_attentions=self.config.output_attentions)
                reduce_hidden_states=reduce_hidden_states[None,:,:].repeat(B,1,1)

            hidden_states = layer_outputs[0]

            # inter_block_encoder = True
            hidden_states = hidden_states.view(B, N, L_, D)
            cls_hidden_states = hidden_states[:, :, 1, :].clone()

            reduce_cls_hidden_states=torch.cat([reduce_hidden_states,cls_hidden_states],dim=1) #[B,N+1,D]
            station_hidden_states = self.information_exchanging_layer[i](reduce_cls_hidden_states, node_mask, output_attentions=self.config.output_attentions)[0]
            reduce_hidden_states = station_hidden_states[:,:1,:]
            hidden_states[:, :, 0, :] = station_hidden_states[:,1:,:]
            hidden_states = hidden_states.view(B * N, L_, D)

        return (reduce_hidden_states, hidden_states, )


class BlockLevelHiPassBertEncoder(nn.Module):
    def __init__(self, config, **kwargs):
        super().__init__()
        self.config = config
        self.text_encoding_layer = nn.ModuleList([BertLayer(config) for _ in range(config.num_hidden_layers)])
        self.information_exchanging_layer = nn.ModuleList([BertLayer(config) for _ in range(config.num_hidden_layers)])
        self.ncls_window_size = kwargs.get("window_size", 1)

        # Multi-output parameters for ablation
        self.output_doc_embedding = kwargs.get("output_doc_embedding", True)
        self.output_ctx_passage_embeddings = kwargs.get("output_ctx_passage_embeddings", False)
        self.output_passage_embeddings = kwargs.get("output_passage_embeddings", False)

        # Error if none are enabled
        if not (self.output_doc_embedding or self.output_ctx_passage_embeddings or self.output_passage_embeddings):
            raise ValueError(
                "At least one output type must be enabled: output_doc_embedding, "
                "output_ctx_passage_embeddings, or output_passage_embeddings"
            )

        # Warning for mixed mode
        if (self.output_doc_embedding or self.output_ctx_passage_embeddings) and self.output_passage_embeddings:
            import logging
            logging.warning(
                "Both doc/ctx_passage and non-ctx passage embeddings enabled. "
                "This may lead to inconsistencies. Consider using them separately for ablation."
            )

    def update_blockwise_ncls_tokens(self, cls_hidden_states, hidden_states, B, N, L_, D, window_size):
        """
        Update NCLS token positions with fresh CLS representations from neighboring blocks.

        Args:
            cls_hidden_states: [B, N, D] - current CLS from all blocks
            hidden_states: [B, N, L_, D] - current hidden states where L_ = L + 2*window_size
            B, N, L_, D: batch size, num blocks, expanded seq length, hidden dim
            window_size: number of neighbors on each side

        Returns:
            hidden_states: [B, N, L_, D] - updated hidden states
        """
        # Update left NCLS positions (positions 1 to window_size)
        for offset in range(1, window_size + 1):
            # Position `offset` should contain CLS from block i-offset
            left_cls = torch.roll(cls_hidden_states, shifts=offset, dims=1)
            hidden_states[:, :, offset, :] = left_cls

        # Update right NCLS positions
        # Right NCLS start at position: window_size + (original_L - 1)
        # Original L = L_ - 2*window_size
        original_L = L_ - 2 * window_size
        for offset in range(1, window_size + 1):
            # Position should contain CLS from block i+offset
            right_cls = torch.roll(cls_hidden_states, shifts=-offset, dims=1)
            right_pos = window_size + original_L - 1 + offset
            hidden_states[:, :, right_pos, :] = right_cls

        return hidden_states

    def forward(
        self,
        hidden_states,
        attention_mask,
        reduce_hidden_states,
        node_mask,
    ):
        _, L_, D = hidden_states.shape
        B, _, _, N_ = node_mask.shape
        N = N_ - 1

        # Initialize output storage
        raw_cls_tokens = None  # Non-contextualized passages
        ctx_cls_tokens = None  # Contextualized passages

        for i, layer_module in enumerate(self.text_encoding_layer):
            # inter_block_encoder = True, so first layer has special attention mask
            if i > 0:
                layer_outputs = layer_module(hidden_states, attention_mask, output_attentions=self.config.output_attentions)
            else:
                temp_attention_mask = attention_mask.clone()
                temp_attention_mask[:, :, :, 0] = -10000.0
                layer_outputs = layer_module(hidden_states, temp_attention_mask, output_attentions=self.config.output_attentions)
                reduce_hidden_states = reduce_hidden_states[None, :, :].repeat(B, 1, 1)

            hidden_states = layer_outputs[0]

            # Reshape to work with blocks
            hidden_states = hidden_states.view(B, N, L_, D)

            # Extract current CLS representations
            cls_hidden_states = hidden_states[:, :, 0, :].clone()

            # Capture non-contextualized passages (after intra-block, before NCLS/inter-block)
            # Store from last layer for best representation
            if self.output_passage_embeddings and i == len(self.text_encoding_layer) - 1:
                raw_cls_tokens = cls_hidden_states.clone()  # [B, N, D]

            # Update NCLS tokens with fresh CLS values
            if N > 1:  # Only if multiple blocks
                hidden_states = self.update_blockwise_ncls_tokens(
                    cls_hidden_states, hidden_states, B, N, L_, D, self.ncls_window_size
                )

            # Inter-block information exchange
            reduce_cls_hidden_states = torch.cat([reduce_hidden_states, cls_hidden_states], dim=1)  # [B, N+1, D]
            station_hidden_states = self.information_exchanging_layer[i](
                reduce_cls_hidden_states, node_mask, output_attentions=self.config.output_attentions
            )[0]
            reduce_hidden_states = station_hidden_states[:, :1, :]
            hidden_states[:, :, 0, :] = station_hidden_states[:, 1:, :]  # Update CLS with inter-block info

            # Capture contextualized passages (after inter-block exchange)
            # Store from last layer
            if self.output_ctx_passage_embeddings and i == len(self.text_encoding_layer) - 1:
                ctx_cls_tokens = station_hidden_states[:, 1:, :].clone()  # [B, N, D]

            hidden_states = hidden_states.view(B * N, L_, D)

        # Return dict with all enabled outputs
        return {
            "doc": reduce_hidden_states if self.output_doc_embedding else None,  # [B, 1, D]
            "ctx_passages": ctx_cls_tokens if self.output_ctx_passage_embeddings else None,  # [B, N, D]
            "passages": raw_cls_tokens if self.output_passage_embeddings else None,  # [B, N, D]
            "hidden_states": hidden_states  # Keep for compatibility
        }


class HiPassBert(BertModel):
    config_class = HiPassBertConfig

    def __init__(self, config, **kwargs):
        super().__init__(config, add_pooling_layer=False)
        self.config = config
        self.ncls_window_size = getattr(config, 'ncls_window_size', 1)

        # Use HiPassBert-specific embeddings and encoder
        self.embeddings = HiPassBertEmbeddings(config, window_size=self.ncls_window_size)
        self.encoder = BlockLevelHiPassBertEncoder(config, window_size=self.ncls_window_size, **kwargs)

        self.doc_token_init = kwargs.get("doc_token_init", "default")
        if self.doc_token_init == "cls":
            self.doc_embeddings = None
        else:
            self.doc_embeddings = nn.Embedding(1, config.hidden_size).weight  # [1, D]
            if self.doc_token_init == "default":
                self.doc_embeddings.data.uniform_(-1e-20, 1e-20)  # Initialize near zero
            elif self.doc_token_init == "zero":
                self.doc_embeddings.data.zero_()

        # Initialize weights and apply final processing
        self.post_init()

    def get_extended_attention_mask(self, attention_mask: Tensor, doc_token=True) -> Tensor:
        if doc_token:
            station_mask = torch.ones((attention_mask.shape[0],1),dtype=attention_mask.dtype,device=attention_mask.device) # [B*N,1]
            attention_mask = torch.cat([station_mask,attention_mask],dim=1) # [B*N,1+L]
        extended_attention_mask = attention_mask[:, None, None, :]
        extended_attention_mask = extended_attention_mask.to(dtype=self.dtype)  # fp16 compatibility
        extended_attention_mask = (1.0 - extended_attention_mask) * -10000.0
        return extended_attention_mask

    def forward(
        self,
        input_ids,
        attention_mask,
        sentence_mask=None,
        return_last_hiddens=False
    ):
        if sentence_mask is None:
            sentence_mask = (torch.sum(attention_mask, dim=-1) > 0).to(dtype=attention_mask.dtype)

        sentence_mask = torch.cat([torch.ones_like(sentence_mask[:, :1]), sentence_mask], dim=1)

        input_shape = input_ids.size()
        batch_size, sent_num, seq_length = input_shape

        # Calculate expanded sequence length after NCLS addition
        if sent_num > 1:
            real_seq_length = seq_length + 2 * self.ncls_window_size
        else:
            real_seq_length = seq_length

        # Get embeddings with NCLS tokens (embeddings handles the expansion)
        embedding_output, block_attention_mask = self.embeddings(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        # Reshape for processing
        embedding_output = embedding_output.view(batch_size * sent_num, real_seq_length, self.config.hidden_size)
        block_attention_mask = block_attention_mask.view(batch_size * sent_num, real_seq_length)

        # Extended attention mask for within-block attention
        extended_attention_mask: torch.Tensor = self.get_extended_attention_mask(block_attention_mask)  # [B*N,1,1,1+L_]
        extended_sentence_mask = (1.0 - sentence_mask[:, None, None, :]) * -10000.0

        # doc_token = True for HiPassBert - add station placeholder
        station_placeholder = torch.zeros(
            (embedding_output.shape[0], 1, embedding_output.shape[-1]),
            dtype=embedding_output.dtype,
            device=embedding_output.device
        )
        embedding_output = torch.cat([station_placeholder, embedding_output], dim=1)  # [B*N, 1+L_, D]

        encoder_outputs = self.encoder(
            embedding_output,
            attention_mask=extended_attention_mask,
            reduce_hidden_states=self.doc_embeddings,
            node_mask=extended_sentence_mask,
        )

        # encoder_outputs is now a dict
        output_dict = {}

        if encoder_outputs.get("doc") is not None:
            output_dict["doc"] = encoder_outputs["doc"].squeeze(1)  # [B, D]

        if encoder_outputs.get("ctx_passages") is not None:
            output_dict["ctx_passages"] = encoder_outputs["ctx_passages"]  # [B, N, D]

        if encoder_outputs.get("passages") is not None:
            output_dict["passages"] = encoder_outputs["passages"]  # [B, N, D]

        if not return_last_hiddens:
            return output_dict
        else:
            # For return_last_hiddens mode, return dict with hidden states
            last_hiddens = encoder_outputs["hidden_states"].view(batch_size, sent_num, real_seq_length + 1, self.config.hidden_size)
            output_dict["last_hiddens"] = last_hiddens
            return output_dict

