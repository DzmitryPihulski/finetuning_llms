import argparse
import logging
import warnings
from pathlib import Path
import pandas as pd
import torch
# import wandb
from datasets import load_dataset
from dotenv import load_dotenv
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer
from src.config import DATASETS_ACCESS_TOKEN, PERSONAL_HF_TOKEN, WANDB_KEY
from src.custom_tools.callbacks_for_sft import (
    CustomEvaluationCallback,
)
from src.utils import copy_files_to_folder, load_config, prepare_data, prepare_data_gsm_8k
from peft import LoraConfig, get_peft_model
# Initialize logging
log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)
warnings.filterwarnings("ignore")

# Login
load_dotenv()
# wandb.login(key=WANDB_KEY)
# wandb.init(settings=wandb.Settings(init_timeout=4*240))


# Datsets
def get_datasets(dataset_name: str, tokenizer):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Using device: {device}")

    if dataset_name == "openai/gsm8k":
        dataset = load_dataset(dataset_name, "main", token=DATASETS_ACCESS_TOKEN)
        train_df = dataset["train"].to_pandas()
        val_df = dataset["test"].to_pandas()
        train_dataset = prepare_data_gsm_8k(train_df, tokenizer)
        val_dataset = prepare_data_gsm_8k(val_df, tokenizer)

    
    else:

        dataset = load_dataset(dataset_name, "5shot", token=DATASETS_ACCESS_TOKEN)


        train_df = dataset["train"].to_pandas()
        val_df = dataset["validation"].to_pandas()

        train_dataset = prepare_data(train_df, tokenizer)
        val_dataset = prepare_data(val_df, tokenizer)
    return train_dataset, val_dataset


# Main function
def launch_sft_train(
    model_name, tokenizer_name, train_set, val_set, work_folder_path, job_id, config
):
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_name,
        trust_remote_code=True,
        use_fast=True,
        token=PERSONAL_HF_TOKEN,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        token=PERSONAL_HF_TOKEN,
        # attn_implementation="flash_attention_2",
    )

    if config["run_config"]["use_lora"]:
        log.info("Lora used")
        lora_config = LoraConfig(
            **config["run_config"]["lora_config"]
        )

        model = get_peft_model(model, lora_config)

        model.config.use_cache = False

    sft_config = SFTConfig(
        output_dir=work_folder_path, **config.get("run_config", {}).get("sft_args", {})
    )

    callbacks = [
        CustomEvaluationCallback(
            tokenizer,
            model_name if not config["run_config"]["use_lora"] else model_name + "_lora",
            work_folder_path
            )
    ]

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_set,
        eval_dataset=val_set,
        formatting_func=None,
        callbacks=callbacks,
    )

    log.info("Training Configuration:")
    log.info(f"- Model: {model_name}")
    log.info(f"- Dataset size: {len(train_set)}")
    log.info(f"- Per-device batch size: {sft_config.per_device_train_batch_size}")
    log.info(
        f"- Global batch size: {sft_config.per_device_train_batch_size * sft_config.gradient_accumulation_steps}"
    )
    log.info(
        f"- Total training steps: {len(train_set) * sft_config.num_train_epochs // (sft_config.per_device_train_batch_size * sft_config.gradient_accumulation_steps)}"
    )
    log.info(f"- Learning rate: {sft_config.learning_rate}")
    log.info(f"- Max sequence length: {sft_config.max_length}")
    log.info("\nStarting SFT fine-tuning...")

    trainer.train()


def main():
    parser = argparse.ArgumentParser(description="SFT")
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--tokenizer_name", required=True)
    parser.add_argument("--dataset_name", required=True)
    parser.add_argument("--job_id", required=True, type=int)
    # parser.add_argument("--local_rank", required=True, default=0, type=int)
    args = parser.parse_args()

    work_folder_path = Path(f"workfolders/workfolder_{args.job_id}")
    work_folder_path.mkdir(parents=True, exist_ok=True)

    config = load_config("config.yaml")

    copy_files_to_folder(
        work_folder_path, "config.yaml", config["slurm_config"]["slurm_file_name"], "hostfile"
    )

    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer_name,
        trust_remote_code=True,
        use_fast=True,
        token=PERSONAL_HF_TOKEN,
    )


    train_set, val_set = get_datasets(args.dataset_name, tokenizer)
    launch_sft_train(
        args.model_name,
        args.tokenizer_name,
        train_set,
        val_set,
        str(work_folder_path),
        args.job_id,
        config,
    )


if __name__ == "__main__":
    main()
