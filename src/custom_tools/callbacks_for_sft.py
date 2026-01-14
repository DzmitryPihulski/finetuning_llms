from typing import Any, Callable

from transformers import (
    TrainerCallback,
)

from src.custom_tools.evaluator import evaluate_model


class CustomEvaluationCallback(TrainerCallback):
    def __init__(self, tokenizer, model_name, workfolder):
        self.tokenizer = tokenizer
        self.model_name = model_name
        self.workfolder = workfolder

    def on_evaluate(self, args, state, control, model=None, logs=None, **kwargs):
        """Called after each evaluation (every eval_steps)"""
        if model is not None:
            model.eval()
            
            # Run your custom evaluation
            custom_results = evaluate_model(
                model=model, 
                tokenizer=self.tokenizer, 
                tasks=["global_mmlu_full_en", "global_mmlu_full_pl", "global_mmlu_full_ru", "hellaswag"], 
                model_name=self.model_name, 
                num_fewshot=5, 
                save_results=True, 
                output_file=f"{self.workfolder}/step_{state.global_step}_results.json"
            )
            
            # Add metrics to the logs dict - this will go to wandb automatically
            if logs is not None:
                logs['eval_custom_hellaswag'] = custom_results["results"]["hellaswag"]["acc,none"]
                logs['eval_custom_global_mmlu_pl'] = custom_results["results"]["global_mmlu_full_pl"]["acc,none"]
                logs['eval_custom_global_mmlu_ru'] = custom_results["results"]["global_mmlu_full_ru"]["acc,none"]
                logs['eval_custom_global_mmlu_en'] = custom_results["results"]["global_mmlu_full_en"]["acc,none"]
            
            model.train()

            return control

    def on_train_begin(self, args, state, control, model=None, logs=None, **kwargs):
        if model is not None:
            model.eval()
            
            # Run your custom evaluation
            custom_results = evaluate_model(
                model=model, 
                tokenizer=self.tokenizer, 
                tasks=["global_mmlu_full_en", "global_mmlu_full_pl", "global_mmlu_full_ru", "hellaswag"], 
                model_name=self.model_name, 
                num_fewshot=5, 
                save_results=True, 
                output_file=f"{self.workfolder}/step_{state.global_step}_results.json"
            )
            
            # Add metrics to the logs dict - this will go to wandb automatically
            if logs is not None:
                logs['eval_custom_hellaswag'] = custom_results["results"]["hellaswag"]["acc,none"]
                logs['eval_custom_mmlu'] = custom_results["results"]["mmlu"]["acc,none"]
                logs['eval_custom_global_mmlu_pl'] = custom_results["results"]["global_mmlu_full_pl"]["acc,none"]
                logs['eval_custom_global_mmlu_ru'] = custom_results["results"]["global_mmlu_full_ru"]["acc,none"]
                logs['eval_custom_global_mmlu_en'] = custom_results["results"]["global_mmlu_full_en"]["acc,none"]
            
            model.train()

            return control