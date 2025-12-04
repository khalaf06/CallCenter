# Create a test file: test_model.py
from src.models.transformer_predictor import TransformerPredictor

predictor = TransformerPredictor(
    model_path="models/transformer",
    label_encoder_path="models/transformer/label_encoder.pkl"
)

# Test with different tickets
test_tickets = [
    "My laptop screen is broken and needs repair",
    "I need access to the HR portal",
    "We need to purchase 10 new licenses",
    "The server storage is full",
    "I forgot my password"
]

for ticket in test_tickets:
    result = predictor.predict(ticket, return_probas=False)
    print(f"\n📝 Ticket: {result['text']}")
    print(f"📂 Category: {result['category']}")
    print(f"💯 Confidence: {result['confidence']:.2%}")