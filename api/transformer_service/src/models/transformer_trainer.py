"""Transformer model training"""
import os
import numpy as np
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
import mlflow
import mlflow.pyfunc  # used only if you want pyfunc-style; we will log artifacts instead


class TransformerTrainer:
    """Train a transformer model for ticket classification"""

    def __init__(
        self,
        model_name: str = "distilbert-base-multilingual-cased",
        max_length: int = 128,
        num_labels: int = None
    ):
        self.model_name = model_name
        self.max_length = max_length
        self.num_labels = num_labels
        # GPU setup
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = True
            torch.cuda.empty_cache()

        print(f"Using device: {self.device}")
        if torch.cuda.is_available():
            try:
                print(f"GPU: {torch.cuda.get_device_name(0)}")
            except Exception:
                pass
        # Disable wandb
        os.environ["WANDB_DISABLED"] = "true"

        print(f"🤖 Initializing {model_name}...")

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        # Model will be initialized after we know num_labels
        self.model = None

    def _tokenize_function(self, examples):
        """Tokenize text examples"""
        return self.tokenizer(
            examples['text'],
            padding=False,
            truncation=True,
            max_length=self.max_length
        )

    def prepare_datasets(self, train_df, test_df):
        """Convert pandas DataFrames to Hugging Face Datasets"""
        print("🔄 Preparing datasets...")

        # Create datasets (expecting 'Document' and 'label' columns in input dfs)
        train_dataset = Dataset.from_pandas(
            train_df[['Document', 'label']].rename(columns={'Document': 'text'})
        )
        test_dataset = Dataset.from_pandas(
            test_df[['Document', 'label']].rename(columns={'Document': 'text'})
        )

        # Tokenize
        train_dataset = train_dataset.map(self._tokenize_function, batched=True)
        test_dataset = test_dataset.map(self._tokenize_function, batched=True)

        print("✅ Datasets prepared!")

        return train_dataset, test_dataset

    def compute_metrics(self, eval_pred):
        """Compute metrics during evaluation"""
        predictions, labels = eval_pred
        # predictions may be logits
        predictions = np.argmax(predictions, axis=1)

        accuracy = accuracy_score(labels, predictions)
        f1 = f1_score(labels, predictions, average='weighted')

        return {
            'accuracy': accuracy,
            'f1': f1
        }

    def train(
        self,
        train_dataset,
        test_dataset,
        output_dir: str = "./results",
        epochs: int = 3,
        batch_size: int = 16,
        learning_rate: float = 2e-5,
        experiment_name: str = "CallCenterAI-Transformer"
    ):
        """Train the transformer model"""

        # Initialize model if not already done
        if self.model is None:
            if self.num_labels is None:
                raise ValueError("num_labels must be provided to initialize the model.")
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name,
                num_labels=self.num_labels
            )

        # Training arguments
        training_args = TrainingArguments(
            output_dir=output_dir,
            learning_rate=learning_rate,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            num_train_epochs=epochs,
            weight_decay=0.01,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            push_to_hub=False,
            logging_steps=100,
            report_to="none",  # Disable wandb/loggers
            save_total_limit=2,  # avoid too many checkpoints
        )

        # Data collator — pass tokenizer by name `tokenizer=...`
        data_collator = DataCollatorWithPadding(tokenizer=self.tokenizer)

        # Trainer — pass tokenizer using tokenizer= to be compatible
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=test_dataset,
            tokenizer=self.tokenizer,
            data_collator=data_collator,
            compute_metrics=self.compute_metrics,
        )

        # MLflow tracking
        mlflow.set_experiment(experiment_name)

        with mlflow.start_run(run_name=f"{self.model_name}-training"):
            # Log parameters
            mlflow.log_params({
                "model_name": self.model_name,
                "num_train_samples": len(train_dataset),
                "num_test_samples": len(test_dataset),
                "num_labels": self.num_labels,
                "epochs": epochs,
                "learning_rate": learning_rate,
                "batch_size": batch_size,
                "max_length": self.max_length
            })

            # Train
            print("🚀 Starting training...")
            train_result = trainer.train()

            # Evaluate
            print("📊 Evaluating model...")
            eval_results = trainer.evaluate()

            # Log metrics (guard for keys)
            mlflow.log_metric("train_loss", float(train_result.training_loss) if hasattr(train_result, "training_loss") else float(train_result.metrics.get("train_loss", 0.0)))
            # Use keys produced by evaluate()
            if "eval_accuracy" in eval_results:
                mlflow.log_metric("eval_accuracy", float(eval_results["eval_accuracy"]))
            if "eval_f1" in eval_results:
                mlflow.log_metric("eval_f1", float(eval_results["eval_f1"]))
            if "eval_loss" in eval_results:
                mlflow.log_metric("eval_loss", float(eval_results["eval_loss"]))

            # Save model locally to output_dir (ensures files on disk)
            print("💾 Saving model locally to output_dir...")
            os.makedirs(output_dir, exist_ok=True)
            trainer.save_model(output_dir)  # this will call model.save_pretrained
            # also save tokenizer to same dir
            self.tokenizer.save_pretrained(output_dir)

            # Log model artifacts to MLflow (reliable, non-blocking)
            print("💾 Logging model artifacts to MLflow...")
            mlflow.log_artifacts(output_dir, artifact_path="model")

            print("✅ Training completed!")

        # return trainer and eval_results so caller can call save_model again if needed
        return trainer, eval_results

    def save_model(self, save_dir: str):
        """Save model and tokenizer to disk"""
        os.makedirs(save_dir, exist_ok=True)

        self.model.save_pretrained(save_dir)
        self.tokenizer.save_pretrained(save_dir)

        print(f"💾 Model saved to {save_dir}")
