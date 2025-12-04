# Only import what's needed to avoid unnecessary dependencies
# TransformerTrainer is only needed for training, not for API

__all__ = []

# Import on demand to avoid loading training dependencies
def get_transformer_predictor():
    from .transformer_predictor import TransformerPredictor
    return TransformerPredictor

def get_transformer_trainer():
    from .transformer_trainer import TransformerTrainer
    return TransformerTrainer