from backend.pipeline.classifier import advanced_predict

def predict_category(text: str):
    """
    Predicts category using the Advanced Classification Pipeline.
    """
    return advanced_predict(text)
