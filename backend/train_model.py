import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.preprocessing import LabelEncoder
import joblib
import os
import sys

# Add parent directory to path to import modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.pipeline.cleaner import clean_text
from backend.embeddings.sbert_embed import get_embeddings

# Dummy data for initial training
data = [
    # Food & Dining
    ("swiggy order", "Food & Dining"),
    ("zomato payment", "Food & Dining"),
    ("starbucks coffee", "Food & Dining"),
    ("mcdonalds burger", "Food & Dining"),
    ("pizza hut", "Food & Dining"),
    ("restaurant bill", "Food & Dining"),
    ("lunch at cafe", "Food & Dining"),
    ("dinner date", "Food & Dining"),
    ("burger king", "Food & Dining"),
    ("kfc order", "Food & Dining"),
    
    # Transport
    ("uber ride", "Transport"),
    ("ola cab", "Transport"),
    ("rapido bike", "Transport"),
    ("petrol pump", "Transport"),
    ("fuel station", "Transport"),
    ("metro card recharge", "Transport"),
    ("bus ticket", "Transport"),
    ("train ticket", "Transport"),
    ("auto rickshaw", "Transport"),
    ("shell petrol", "Transport"),
    ("paid on car", "Transport"),
    ("car service", "Transport"),
    ("car repair", "Transport"),
    ("car wash", "Transport"),
    ("mechanic bill", "Transport"),
    ("scooty repair", "Transport"),
    ("bike service", "Transport"),
    ("parking charges", "Transport"),
    ("toll tax", "Transport"),

    # Bills
    ("electricity bill", "Bills"),
    ("internet bill", "Bills"),
    ("water bill", "Bills"),
    ("gas cylinder", "Bills"),
    ("mobile recharge", "Bills"),
    ("broadband payment", "Bills"),
    ("rent payment", "Bills"),
    ("house rent", "Bills"),
    ("credit card bill", "Bills"),
    
    # Shopping
    ("amazon shopping", "Shopping"),
    ("flipkart order", "Shopping"),
    ("myntra fashion", "Shopping"),
    ("ajio clothing", "Shopping"),
    ("nike shoes", "Shopping"),
    ("zara clothes", "Shopping"),
    ("h&m store", "Shopping"),
    ("electronics purchase", "Shopping"),
    ("laptop bag", "Shopping"),
    
    # Home & Living (New Category)
    ("bean bag", "Home & Living"),
    ("sofa set", "Home & Living"),
    ("furniture purchase", "Home & Living"),
    ("bed sheet", "Home & Living"),
    ("curtains", "Home & Living"),
    ("home decor", "Home & Living"),
    ("ikea furniture", "Home & Living"),
    ("chair", "Home & Living"),
    ("table", "Home & Living"),
    ("mattress", "Home & Living"),
    ("pillow", "Home & Living"),
    ("kitchen appliances", "Home & Living"),
    ("cookware", "Home & Living"),
    ("home equipment", "Home & Living"),
    ("flower pot", "Home & Living"),
    ("paid for furniture", "Home & Living"),
    ("bought a sofa", "Home & Living"),
    ("paid on bean bag", "Home & Living"),
    ("spending on home decor", "Home & Living"),
    ("new curtains for home", "Home & Living"),
    ("bed sheet set", "Home & Living"),
    ("paid for mattress", "Home & Living"),
    ("bought chairs", "Home & Living"),

    # Groceries
    ("groceries blinkit", "Groceries"),
    ("bigbasket order", "Groceries"),
    ("zepto delivery", "Groceries"),
    ("milk and bread", "Groceries"),
    ("vegetables market", "Groceries"),
    ("fruits shop", "Groceries"),
    ("supermarket bill", "Groceries"),
    ("rice and dal", "Groceries"),
    ("cooking oil", "Groceries"),
    ("basic household needs", "Groceries"),
    
    # Personal Care (Investment in Self)
    ("makeup kit", "Personal Care"),
    ("lipstick shade", "Personal Care"),
    ("skincare products", "Personal Care"),
    ("haircut salon", "Personal Care"),
    ("spa treatment", "Personal Care"),
    ("cosmetics shop", "Personal Care"),
    ("shampoo and conditioner", "Personal Care"),
    ("face wash", "Personal Care"),
    ("perfume bottle", "Personal Care"),
    ("luxury makeup", "Personal Care"),
    ("mac cosmetics", "Personal Care"),
    ("sephora haul", "Personal Care"),
    ("nykaa order", "Personal Care"),
    ("sugar cosmetics", "Personal Care"),
    ("facial treatment", "Personal Care"),
    ("manicure pedicure", "Personal Care"),
    ("grooming kit", "Personal Care"),
    ("beard oil", "Personal Care"),
    ("hair color", "Personal Care"),
    ("body lotion", "Personal Care"),
    ("sunscreen", "Personal Care"),
    ("invested in myself", "Personal Care"),
    ("self care day", "Personal Care"),
    ("personal grooming", "Personal Care"),
    ("beauty parlour", "Personal Care"),
    ("salon services", "Personal Care"),
    ("dermatologist visit", "Personal Care"), # Could be Health, but often seen as self-care
    ("laser treatment", "Personal Care"),
    
    # Health
    ("gym membership", "Health"),
    ("doctor consultation", "Health"),
    ("hospital bill", "Health"),
    ("medicine purchase", "Health"),
    ("medical store", "Health"),
    ("yoga class", "Health"),
    ("blood test", "Health"),
    
    # Entertainment
    ("movie ticket", "Entertainment"),
    ("netflix subscription", "Entertainment"),
    ("spotify premium", "Entertainment"),
    ("concert ticket", "Entertainment"),
    ("cinema hall", "Entertainment"),
    ("gaming console", "Entertainment"),
    ("steam game", "Entertainment"),
    
    # Travel
    ("flight ticket", "Travel"),
    ("hotel booking", "Travel"),
    ("airbnb stay", "Travel"),
    ("train booking irctc", "Travel"),
    ("bus booking redbus", "Travel"),
    ("holiday package", "Travel"),
    
    # Income
    ("salary credited", "Income"),
    ("interest received", "Income"),
    ("freelance payment", "Income"),
    ("bonus received", "Income"),
    ("refund processed", "Income"),
]

def train():
    print("Preparing data...")
    df = pd.DataFrame(data, columns=["text", "category"])
    
    # Clean text
    df['cleaned_text'] = df['text'].apply(clean_text)
    
    # Generate embeddings
    print("Generating embeddings...")
    X = get_embeddings(df['cleaned_text'].tolist())
    
    # Encode labels
    le = LabelEncoder()
    y = le.fit_transform(df['category'])
    
    # Train XGBoost
    print("Training XGBoost model...")
    model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='mlogloss')
    model.fit(X, y)
    
    # Save models
    os.makedirs("backend/models", exist_ok=True)
    joblib.dump(model, "backend/models/xgb_model.pkl")
    joblib.dump(le, "backend/models/label_encoder.pkl")
    
    print("Models saved to backend/models/")

if __name__ == "__main__":
    train()
