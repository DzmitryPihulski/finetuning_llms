import json
from datetime import datetime
from typing import Any, Dict, Optional, Union

from lm_eval import evaluator
from lm_eval.models.huggingface import HFLM


class PreloadedModelEvaluator:
    def __init__(self, model, tokenizer=None, model_name: str = "custom_model"):
        """
        Initialize the model evaluator with a pre-loaded model.

        Args:
            model: Your pre-loaded transformers model
            tokenizer: Your tokenizer (optional, will try to infer if not provided)
            model_name: Name for the model (used in results)
        """
        self.model = model
        self.tokenizer = tokenizer
        self.model_name = model_name
        self.device = next(model.parameters()).device

    def create_lm_eval_model(self) -> HFLM:
        """Create an lm-eval compatible model wrapper using the existing model."""

        # Use HFLM's built-in support for pre-loaded models
        lm_eval_model = HFLM(
            pretrained=self.model,  # Pass the pre-loaded model directly
            tokenizer=self.tokenizer,  # Pass the tokenizer
            device=str(self.device),  # Convert device to string
            token="",
        )

        return lm_eval_model

    def run_evaluation(
        self,
        tasks: list,
        num_fewshot: int = 0,
        limit: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Run evaluation on specified tasks.

        Args:
            tasks: List of task names to evaluate
            num_fewshot: Number of few-shot examples
            limit: Limit number of examples per task (useful for testing)

        Returns:
            Dictionary containing evaluation results
        """
        print(f"Starting evaluation on tasks: {tasks}")
        print(f"Using device: {self.device}")

        if self.tokenizer is None:
            raise ValueError(
                "Tokenizer is required for evaluation. Please provide it when initializing the evaluator."
            )

        # Create lm-eval compatible model
        lm_eval_model = self.create_lm_eval_model()

        # Prepare evaluation arguments
        eval_args = {
            "model": lm_eval_model,
            "tasks": tasks,
            "num_fewshot": num_fewshot,
            "batch_size": "auto",
            "cache_requests": True,
        }

        # Add limit if specified
        if limit is not None:
            eval_args["limit"] = limit

        # Run evaluation
        results = evaluator.simple_evaluate(**eval_args)

        return results

    def save_results(self, results: Dict[str, Any], output_file: str = None) -> str:
        """
        Save evaluation results to JSON file.

        Args:
            results: Evaluation results dictionary
            output_file: Output file path (optional)

        Returns:
            Path to the saved file
        """
        if output_file is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            model_name_safe = self.model_name.replace("/", "_").replace("\\", "_")
            output_file = f"eval_results_{model_name_safe}_{timestamp}.json"

        # Add metadata to results
        print(results.keys())
        print(results["results"].keys())
        del results["config"]
        results_with_metadata = {
            "metadata": {
                "model_name": self.model_name,
                "evaluation_date": datetime.now().isoformat(),
            },
            "results": results["results"],
        }

        # Save to JSON file
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(results_with_metadata, f, indent=2, ensure_ascii=False)

        print(f"Results saved to: {output_file}")
        return output_file


# Simple function for quick evaluation
def evaluate_model(
    model,
    tokenizer=None,
    tasks=None,
    model_name="custom_model",
    num_fewshot=0,
    save_results=True,
    output_file=None,
    limit=None,
):
    """
    Quick evaluation function for your pre-loaded model.

    Args:
        model: Your pre-loaded transformers model
        tokenizer: Your tokenizer (optional)
        tasks: List of tasks to evaluate (default: ["hellaswag", "mmlu", "global_mmlu"])
        model_name: Name for your model
        num_fewshot: Number of few-shot examples
        save_results: Whether to save results to file
        output_file: Custom output file path
        limit: Limit number of examples per task (useful for testing)

    Returns:
        Dictionary containing evaluation results
    """
    if tasks is None:
        tasks = ["hellaswag", "mmlu", "global_mmlu", "gsm8k"]

    # Create evaluator
    evaluator_instance = PreloadedModelEvaluator(
        model=model, tokenizer=tokenizer, model_name=model_name
    )

    # Run evaluation
    results = evaluator_instance.run_evaluation(
        tasks=tasks, num_fewshot=num_fewshot, limit=limit
    )

    # Save results if requested
    if save_results:
        evaluator_instance.save_results(results, output_file)

    return results
