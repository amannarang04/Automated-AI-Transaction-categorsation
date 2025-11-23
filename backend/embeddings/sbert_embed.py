from sentence_transformers import SentenceTransformer
import numpy as np

from functools import lru_cache

# Load model once (global variable to avoid reloading)
# using 'paraphrase-multilingual-MiniLM-L12-v2' for multilingual support
model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

def get_embeddings(text_list: list) -> np.ndarray:
    """
    Generates SBERT embeddings for a list of texts.
    Returns a numpy array.
    """
    if not text_list:
        return np.array([])
        
    embeddings = model.encode(text_list)
    return embeddings

@lru_cache(maxsize=10000)
def get_single_embedding(text: str) -> np.ndarray:
    """
    Generates embedding for a single text string.
    Returns a 1D numpy array.
    """
    return model.encode([text])[0]
