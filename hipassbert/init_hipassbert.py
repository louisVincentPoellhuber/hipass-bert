import os
import sys
import dotenv
dotenv.load_dotenv()

from hipassbert.modeling_hipassbert import HiPassBert, HiPassBertConfig
from hipassbert.arguments import DataTrainingArguments, ModelArguments
from hipassbert.modeling_utils import log_message

from transformers import AutoModel, AutoTokenizer, HfArgumentParser, TrainingArguments

STORAGE_DIR = os.getenv("STORAGE_DIR")

def init_hipassbert_params(base_model, hipassbert):
    # Get the state_dict of the BERT encoder
    base_state_dict = base_model.state_dict()

    # Get the state_dict of the HiPassBert model
    hipassbert_state_dict = hipassbert.state_dict()

    # Map weights from BERT to HiPassBert
    new_state_dict = {}
    for bert_key, bert_value in base_state_dict.items():
        if "layer" in bert_key:
            # Map BERT's "layer.X" to HiPassBert's "text_encoding_layer.X"
            new_key = bert_key.replace("layer", "text_encoding_layer")
            if new_key in hipassbert_state_dict:
                new_state_dict[new_key] = bert_value

            # Map BERT's "layer.X" to HiPassBert's "information_exchanging_layer.X"
            new_key = bert_key.replace("layer", "information_exchanging_layer")
            if new_key in hipassbert_state_dict:
                new_state_dict[new_key] = bert_value
        else:
            if bert_key in hipassbert_state_dict:
                new_state_dict[bert_key] = bert_value

    # Update HiPassBert's state_dict with the new weights
    hipassbert_state_dict.update(new_state_dict)

    # Load the updated state_dict into HiPassBert
    hipassbert.load_state_dict(hipassbert_state_dict)

    return hipassbert

if __name__ == "__main__":
    # Parse all the arguments
    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    model_args: ModelArguments
    data_args: DataTrainingArguments
    training_args: TrainingArguments

    # Parameters
    model_path = data_args.base_model

    vault_dir = os.path.join(STORAGE_DIR, "models", "vault")
    os.makedirs(vault_dir, exist_ok=True)

    pretrained_dir = os.path.join(vault_dir, "pretrained")
    os.makedirs(pretrained_dir, exist_ok=True)

    save_path = os.path.join(pretrained_dir, model_path.split("/")[-1])
    if data_args.base_model_postfix != None and data_args.base_model_postfix != "false":
        if data_args.base_model_postfix == "true":
            postfix = len(os.listdir(pretrained_dir)) + 1
        else:
            postfix = data_args.base_model_postfix
        save_path = save_path + f"-{postfix}"
        log_message(f"base_model_postfix enabled, adding postfix to model name. New save path: {save_path}", print_message=True)

    if not training_args.overwrite_output_dir and os.path.exists(save_path):
        log_message(f"Model {save_path} already exists, skipping.", print_message=True)
    else:
        # Load tokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)

        # Load the base BERT model
        base_model = AutoModel.from_pretrained(model_path)

        # Instantiate HiPassBert from pretrained config
        config = HiPassBertConfig.from_pretrained(model_path)
        hipassbert = HiPassBert(config)

        # Initialize HiPassBert's intra- and inter-block encoders with BERT weights
        init_hipassbert_params(base_model, hipassbert)

        # Save everything
        hipassbert.save_pretrained(save_path)
        tokenizer.save_pretrained(save_path)
