"""Main training script for Transformer model"""
import os
from dotenv import load_dotenv
from src.data.data_loader import DataLoader
from src.models.transformer_trainer import TransformerTrainer
from src.utils.mlflow_utils import setup_mlflow

import mlflow 
import torch
# Load environment variables
load_dotenv()

def main():
    print("=" * 60)
    print("🚀 CallCenterAI - Transformer Training")
    print("=" * 60)
    
    # Configuration
    DATA_PATH = "data/raw/data_final.csv"
    MODEL_NAME = os.getenv("MODEL_NAME", "distilbert-base-multilingual-cased")
    MAX_LENGTH = int(os.getenv("MAX_LENGTH", 128))
    BATCH_SIZE = int(os.getenv("BATCH_SIZE", 16))
    EPOCHS = int(os.getenv("EPOCHS", 3))
    LEARNING_RATE = float(os.getenv("LEARNING_RATE", 2e-5))
    
    MODEL_OUTPUT_DIR = "models/transformer"
    LABEL_ENCODER_PATH = os.path.join(MODEL_OUTPUT_DIR, "label_encoder.pkl")
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    setup_mlflow(
        experiment_name=os.getenv("MLFLOW_EXPERIMENT_NAME", "CallCenterAI-Transformer")
    )

    # Setup MLflow
    if mlflow.active_run():
            mlflow.end_run()
            mlflow.set_tracking_uri("http://127.0.0.1:5000")
    
    
    # Clear GPU cache
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    # Step 1: Load data
    print("\n" + "=" * 60)
    print("📊 Step 1: Loading Data")
    print("=" * 60)
    
    data_loader = DataLoader(DATA_PATH)
    train_df, test_df, label_encoder = data_loader.load_data()
    
    # Save label encoder
    data_loader.save_label_encoder(LABEL_ENCODER_PATH)
    
    # Step 2: Initialize trainer
    print("\n" + "=" * 60)
    print("🤖 Step 2: Initializing Transformer")
    print("=" * 60)
    
    trainer = TransformerTrainer(
        model_name=MODEL_NAME,
        max_length=MAX_LENGTH,
        num_labels=len(label_encoder.classes_)
    )
    
    # Step 3: Prepare datasets
    print("\n" + "=" * 60)
    print("🔄 Step 3: Preparing Datasets")
    print("=" * 60)
    
    train_dataset, test_dataset = trainer.prepare_datasets(train_df, test_df)
    
    # Step 4: Train model
    print("\n" + "=" * 60)
    print("🚀 Step 4: Training Model")
    print("=" * 60)
    
    trained_model, results = trainer.train(
        train_dataset=train_dataset,
        test_dataset=test_dataset,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE
    )
    
    # Step 5: Save model
    print("\n" + "=" * 60)
    print("💾 Step 5: Saving Model")
    print("=" * 60)
    
    trainer.save_model(MODEL_OUTPUT_DIR)
    
    # Step 6: Test prediction
    print("\n" + "=" * 60)
    print("🧪 Step 6: Testing Prediction")
    print("=" * 60)
    
    from src.models.transformer_predictor import TransformerPredictor
    
    predictor = TransformerPredictor(MODEL_OUTPUT_DIR, LABEL_ENCODER_PATH)
    
    test_texts = [
        "My laptop screen is broken and needs repair",
        "I forgot my password and cannot login",
        "Need to purchase new software licenses"
    ]
    
    for text in test_texts:
        result = predictor.predict(text, return_probas=False)
        print(f"\n📝 Text: {result['text']}")
        print(f"📂 Category: {result['category']}")
        print(f"💯 Confidence: {result['confidence']:.2%}")
    
    print("\n" + "=" * 60)
    print("✅ Training completed successfully!")
    print("=" * 60)
    print(f"\n📂 Model saved in: {MODEL_OUTPUT_DIR}")
    print(f"📊 MLflow UI: mlflow ui --backend-store-uri ./mlruns")
    print("=" * 60)

if __name__ == "__main__":
    main()