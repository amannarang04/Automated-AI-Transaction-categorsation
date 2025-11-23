import numpy as np
from backend.embeddings.sbert_embed import get_single_embedding, model
from sklearn.metrics.pairwise import cosine_similarity

import json
import os

# Load Configuration
CONFIG_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "config", "taxonomy.json")

def load_config():
    try:
        with open(CONFIG_PATH, "r") as f:
            return json.load(f)
    except Exception as e:
        print(f"Error loading config: {e}")
        return {"category_descriptions": {}, "concept_mapping": {}}

config = load_config()
CATEGORY_DESCRIPTIONS = config.get("category_descriptions", {})
CONCEPT_MAPPING = config.get("concept_mapping", {})

# Pre-compute centroid embeddings
CATEGORY_CENTROIDS = {cat: get_single_embedding(desc) for cat, desc in CATEGORY_DESCRIPTIONS.items()}

# Pre-compute hypothesis embeddings for Zero-Shot Validator
HYPOTHESIS_TEMPLATES = {cat: f"This is a transaction for {cat}" for cat in CATEGORY_DESCRIPTIONS.keys() if cat != "Income"}
HYPOTHESIS_EMBEDDINGS = {cat: get_single_embedding(hyp) for cat, hyp in HYPOTHESIS_TEMPLATES.items()}

def reload_config():
    global CATEGORY_DESCRIPTIONS, CONCEPT_MAPPING, CATEGORY_CENTROIDS, HYPOTHESIS_EMBEDDINGS
    config = load_config()
    CATEGORY_DESCRIPTIONS = config.get("category_descriptions", {})
    CONCEPT_MAPPING = config.get("concept_mapping", {})
    # Recompute centroids
    CATEGORY_CENTROIDS = {cat: get_single_embedding(desc) for cat, desc in CATEGORY_DESCRIPTIONS.items()}
    # Recompute hypotheses
    HYPOTHESIS_TEMPLATES = {cat: f"This is a transaction for {cat}" for cat in CATEGORY_DESCRIPTIONS.keys() if cat != "Income"}
    HYPOTHESIS_EMBEDDINGS = {cat: get_single_embedding(hyp) for cat, hyp in HYPOTHESIS_TEMPLATES.items()}

def detect_context(text: str):
    """
    Detects if the transaction is Income or Expense based on phrases.
    """
    text = text.lower()
    
    income_phrases = [
        "salary credited", "amount received", "refund credited", "cashback received", 
        "money received", "interest credited", "bonus received", "sent you", 
        "rent credited", "reimbursed", "refund"
    ]
    
    expense_phrases = [
        "paid for", "spent on", "bought", "payment to", "transfer to", "paid to", 
        "bill paid", "recharge done", "order placed", "forwarded", "sent to",
        "payment via", "paid using"
    ]
    
    # Priority Check: Explicit expense phrases that might contain income keywords
    # e.g. "payment via cashback" -> Expense
    for phrase in ["payment via", "paid using"]:
        if phrase in text:
            return "Expense", phrase
    
    for phrase in income_phrases:
        if phrase in text:
            return "Income", phrase
            
    for phrase in expense_phrases:
        if phrase in text:
            return "Expense", phrase
            
    # Default to Expense if ambiguous but contains "paid"
    if "paid" in text or "spent" in text:
        # print(f"DEBUG: Context detected as 'Expense' (default keyword fallback) for: '{text}'", flush=True)
        return "Expense", "paid/spent"
        
    # print(f"DEBUG: Context 'Unknown' for: '{text}'", flush=True)
    return "Unknown", None

def classify_product(text: str, context_type: str):
    """
    Classifies the product/service using SBERT semantic similarity.
    """
    # Lowercase text for better matching with lowercase taxonomy descriptions
    text_lower = text.lower()
    embedding = get_single_embedding(text_lower).reshape(1, -1)
    
    best_category = None
    max_score = -1.0
    
    # 0. Check Concept Mapping
    for concept, mapped_cat in CONCEPT_MAPPING.items():
        if concept in text.lower():
            # CRITICAL FIX: If context is explicitly 'Income', do NOT let concept map override it
            # unless the mapped category is also Income.
            if context_type == "Income" and mapped_cat != "Income":
                continue
                
            # print(f"DEBUG: Concept Map HIT: '{concept}' -> '{mapped_cat}'", flush=True)
            return mapped_cat, 0.95 # High confidence for mapped concepts

    # Filter categories based on context if known
    allowed_categories = list(CATEGORY_CENTROIDS.keys())
    if context_type == "Income":
        if "Income" in CATEGORY_CENTROIDS:
            allowed_categories = ["Income"]
        else:
            allowed_categories = [] # Should not happen if config is correct
    elif context_type == "Expense":
        allowed_categories = [c for c in allowed_categories if c != "Income"]
        
    # Debug: Print allowed categories if needed
    # print(f"DEBUG: Allowed categories for context '{context_type}': {allowed_categories}")
    
    scores = []
    for category in allowed_categories:
        centroid = CATEGORY_CENTROIDS[category].reshape(1, -1)
        score = cosine_similarity(embedding, centroid)[0][0]
        scores.append((category, score))
        
        if score > max_score:
            max_score = score
            best_category = category
            
    # Sort and print top 3
    scores.sort(key=lambda x: x[1], reverse=True)
    # print(f"DEBUG: Top 3 SBERT Scores for '{text}': {scores[:3]}", flush=True)
            
    return best_category, max_score

def zero_shot_validator(text: str, initial_category: str, initial_score: float):
    """
    Fallback validator for ambiguous items.
    Checks: "This is a transaction for [CATEGORY]"
    """
    if initial_score > 0.5: # High confidence, no need to validate
        return initial_category, initial_score
        
    # If low confidence, try hypothesis testing
    # Use pre-computed embeddings
    
    text_embedding = get_single_embedding(text).reshape(1, -1)
    
    best_cat = initial_category
    best_score = initial_score
    
    for cat, hyp_embedding in HYPOTHESIS_EMBEDDINGS.items():
        hyp_embedding = hyp_embedding.reshape(1, -1)
        score = cosine_similarity(text_embedding, hyp_embedding)[0][0]
        
        if score > best_score:
            # print(f"DEBUG: Zero-Shot Improvement: {cat} ({score:.4f}) > {best_cat} ({best_score:.4f})", flush=True)
            best_score = score
            best_cat = cat
            
    # Enforce a minimum threshold for Zero-Shot to override
    # If the best zero-shot score is still low, don't switch blindly
    if best_score < 0.55:
        # print(f"DEBUG: Zero-Shot best score ({best_score:.4f}) is too low. Reverting to initial category '{initial_category}'", flush=True)
        return initial_category, initial_score
            
    return best_cat, best_score

def scale_confidence(raw_score):
    """
    Balanced scaling: Strict on noise, generous on good matches.
    Capped at 0.95 for realistic confidence scores.
    """
    if raw_score < 0.22:
        # Noise: 0.0 - 0.22 -> 0.0 - 0.40
        return raw_score * 1.8
    elif raw_score < 0.32:
        # Transition: 0.22 - 0.32 -> 0.40 - 0.85
        # Slope = 0.45 / 0.10 = 4.5 (Steep rise)
        return 0.40 + (raw_score - 0.22) * 4.5
    else:
        # High Confidence: 0.32+ -> 0.85 - 0.95
        return min(0.95, 0.85 + (raw_score - 0.32) * 0.35)

def advanced_predict(text: str):
    """
    Main pipeline function.
    """
    # 1. Context Detection
    context_type, context_phrase = detect_context(text)
    # print(f"DEBUG: Pipeline Context: {context_type} (Phrase: {context_phrase})", flush=True)
    
    # 1.5 Responsible AI: Sensitive Category Filter
    sensitive_keywords = ["betting", "gambling", "casino", "porn", "adult", "onlyfans", "dream11"]
    for kw in sensitive_keywords:
        if kw in text.lower():
            return {
                "category": "General",
                "confidence": 1.0,
                "method": "responsible_ai_filter",
                "reasoning": "Flagged as sensitive/restricted category. Classified as 'General' for privacy.",
                "status": "SENSITIVE_FLAG"
            }

    # 2. Product Classification
    category, score = classify_product(text, context_type)
    
    # 2.5 Hard Threshold for "General"
    # If the best match is still garbage, force General
    if score < 0.22:
        category = "General"
        # Keep the score low so it shows as low confidence
    
    # 3. Zero-Shot Validation (if needed)
    if context_type != "Income" and category != "General":
        category, score = zero_shot_validator(text, category, score)
    
    # 4. Scale Confidence for UX
    scaled_score = scale_confidence(score)
    
    # 5. Reasoning Generation
    reasoning = []
    if context_phrase:
        reasoning.append(f"Detected context '{context_type}' from phrase '{context_phrase}'.")
    else:
        reasoning.append(f"Context inferred as '{context_type or 'Expense'}' (default).")
        
    reasoning.append(f"Classified as '{category}' based on semantic similarity (Raw: {score:.2f}, Scaled: {scaled_score:.2f}).")
    
    status = "SUCCESS"
    # Threshold check on RAW score to ensure quality
    if score < 0.22:
        reasoning.append("Low confidence detection. Please verify.")
        status = "REVIEW_NEEDED"
        
    return {
        "category": category,
        "confidence": float(scaled_score),
        "method": "advanced_pipeline",
        "reasoning": " ".join(reasoning),
        "status": status
    }
