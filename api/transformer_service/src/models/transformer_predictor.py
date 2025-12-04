"""Transformer model prediction"""
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import pickle


class TransformerPredictor:
    """Make predictions with trained transformer model"""
    
    def __init__(self, model_path: str, label_encoder_path: str):
        print(f"📂 Loading model from {model_path}...")
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        
        # Load label encoder
        with open(label_encoder_path, 'rb') as f:
            self.label_encoder = pickle.load(f)
        
        # Set to eval mode
        self.model.eval()
        
        print("✅ Model loaded successfully!")
    
    def predict(self, text: str, return_probas: bool = True):
        """Predict category for a single ticket"""
        # Tokenize
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=128
        )
        
        # Predict
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probas = torch.nn.functional.softmax(logits, dim=-1)
        
        # Get prediction
        pred_idx = torch.argmax(probas, dim=-1).item()
        confidence = probas[0][pred_idx].item()
        category = self.label_encoder.inverse_transform([pred_idx])[0]
        
        result = {
            "text": text,
            "category": category,
            "confidence": confidence
        }
        
        if return_probas:
            # Get all class probabilities
            all_probas = {
                self.label_encoder.inverse_transform([i])[0]: probas[0][i].item()
                for i in range(len(self.label_encoder.classes_))
            }
            result["all_probabilities"] = all_probas
        
        return result
    
    def predict_batch(self, texts: list):
        """Predict categories for multiple tickets"""
        return [self.predict(text) for text in texts]