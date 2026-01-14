from datasets import Dataset
import pandas as pd
import os
import shutil
import yaml

from datasets import Dataset
from transformers import PreTrainedTokenizer
import pandas as pd
from personalities import personalities


def prepare_data(df: pd.DataFrame, tokenizer: PreTrainedTokenizer) -> Dataset:
    """
    Convert a pandas DataFrame with a 'messages' column (list of dicts)
    into a Hugging Face Dataset where each user message is formatted using
    the tokenizer's chat template, and the assistant message remains as is.

    Args:
        df (pd.DataFrame): DataFrame with a 'messages' column (list of dicts).
        tokenizer (PreTrainedTokenizer): Hugging Face tokenizer with a chat template.

    Returns:
        Dataset: Hugging Face Dataset with 'prompt' (templated user message)
                 and 'completion' (assistant response).
    """
    conversations = []

    for _, row in df.iterrows():


        conversations.append({"prompt": tokenizer.apply_chat_template([row['messages'][0]], tokenize=False, add_generation_prompt=True), "completion": row['messages'][1]["content"]})

    return Dataset.from_list(conversations)

def prepare_data_gsm_8k(df: pd.DataFrame, tokenizer: PreTrainedTokenizer) -> Dataset:
    """
    Convert a pandas DataFrame with a 'messages' column (list of dicts)
    into a Hugging Face Dataset where each user message is formatted using
    the tokenizer's chat template, and the assistant message remains as is.

    Args:
        df (pd.DataFrame): DataFrame with a 'messages' column (list of dicts).
        tokenizer (PreTrainedTokenizer): Hugging Face tokenizer with a chat template.

    Returns:
        Dataset: Hugging Face Dataset with 'prompt' (templated user message)
                 and 'completion' (assistant response).
    """
    conversations = []

    for _, row in df.iterrows():


        conversations.append({"prompt": tokenizer.apply_chat_template([{"role": "user", "content": row['question']}], tokenize=False, add_generation_prompt=True), "completion": row['answer']})

    return Dataset.from_list(conversations)


def load_config(config_path: str) -> dict:
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def copy_files_to_folder(folder_path: str, *file_paths: str):
    for file_path in file_paths:
        if os.path.isfile(file_path):
            shutil.copy(file_path, folder_path)
        else:
            print(f"Warning: File '{file_path}' does not exist and will not be copied.")

