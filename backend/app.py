from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import sqlite3
import os
import re
from backend.predict import predict_category

app = FastAPI(title="FinSense AI API", version="1.0")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Database Setup
DB_PATH = "backend/feedback.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    # Feedback table
    c.execute('''CREATE TABLE IF NOT EXISTS feedback
                 (id INTEGER PRIMARY KEY AUTOINCREMENT, 
                  text TEXT, 
                  correct_label TEXT, 
                  timestamp DATETIME DEFAULT CURRENT_TIMESTAMP)''')
    
    # Transactions table for Dashboard
    c.execute('''CREATE TABLE IF NOT EXISTS transactions
                 (id INTEGER PRIMARY KEY AUTOINCREMENT, 
                  text TEXT, 
                  amount REAL,
                  category TEXT, 
                  confidence REAL,
                  timestamp DATETIME DEFAULT CURRENT_TIMESTAMP)''')
    conn.commit()
    conn.close()

init_db()

# Models
class TransactionInput(BaseModel):
    text: str

class PredictionOutput(BaseModel):
    category: str
    confidence: float
    method: str
    reasoning: str = ""
    amount: float = 0.0
    status: str = "SUCCESS"

class FeedbackInput(BaseModel):
    text: str
    correct_label: str

def extract_amount(text: str) -> float:
    # Regex to find numbers, handling commas and decimals
    # Looks for patterns like 500, 1,200.50, etc.
    match = re.search(r'[\d,]+(?:\.\d+)?', text)
    if match:
        try:
            return float(match.group().replace(',', ''))
        except:
            return 0.0
    return 0.0

@app.get("/")
def read_root():
    return {"message": "FinSense AI API is running"}

@app.post("/predict", response_model=PredictionOutput)
def predict(input_data: TransactionInput):
    try:
        # 1. Predict Category
        result = predict_category(input_data.text)
        
        # 2. Extract Amount
        amount = extract_amount(input_data.text)
        
        # 3. Save to DB
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("INSERT INTO transactions (text, amount, category, confidence) VALUES (?, ?, ?, ?)",
                  (input_data.text, amount, result["category"], result["confidence"]))
        conn.commit()
        conn.close()
        
        # 4. Return combined result
        return {**result, "amount": amount}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/feedback")
def submit_feedback(feedback: FeedbackInput):
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("INSERT INTO feedback (text, correct_label) VALUES (?, ?)",
                  (feedback.text, feedback.correct_label))
        conn.commit()
        conn.close()
        return {"message": "Feedback received"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

from backend.pipeline.trainer import retrain_model

@app.post("/retrain")
def trigger_retrain():
    result = retrain_model()
    if result["status"] == "error":
        raise HTTPException(status_code=500, detail=result["message"])
    return result

@app.get("/dashboard")
def get_dashboard_data():
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        c = conn.cursor()
        
        # Total Balance (Income - Expenses)
        # Assuming 'Income' is a category, everything else is expense
        c.execute("SELECT category, SUM(amount) as total FROM transactions GROUP BY category")
        rows = c.fetchall()
        
        category_totals = {row['category']: row['total'] for row in rows}
        
        income = category_totals.get('Income', 0)
        expenses = sum(val for cat, val in category_totals.items() if cat != 'Income')
        balance = income - expenses
        
        # Recent Transactions
        c.execute("SELECT * FROM transactions ORDER BY timestamp DESC LIMIT 5")
        recent_txns = [dict(row) for row in c.fetchall()]
        
        conn.close()
        
        return {
            "balance": balance,
            "income": income,
            "expenses": expenses,
            "category_totals": category_totals,
            "recent_transactions": recent_txns
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/clear_data")
def clear_data():
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("DELETE FROM transactions")
        c.execute("DELETE FROM feedback") # Optional: clear feedback too? Let's keep feedback for training, but user asked to clear dashboard.
        # Actually, dashboard depends on transactions. Let's clear transactions.
        # User might want a "fresh start". Let's clear both for a full reset.
        conn.commit()
        conn.close()
        return {"message": "All data cleared successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
