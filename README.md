# FinSense AI - Intelligent Transaction Categorization

An AI-powered financial transaction categorization system using SBERT embeddings and zero-shot learning.

## Features

- **Smart Categorization**: Automatically categorizes transactions into 13+ categories
- **Context-Aware**: Distinguishes between Income and Expense transactions
- **Ambiguity Resolution**: Handles brand vs. generic terms (e.g., "Apple" iPhone vs. apple fruit)
- **Zero-Shot Fallback**: Validates low-confidence predictions
- **Modern Dashboard**: Beautiful Next.js frontend with real-time analytics
- **High Accuracy**: 85-95% confidence scores on real-world examples

## Tech Stack

**Backend:**
- FastAPI (Python)
- SBERT (Sentence Transformers)
- SQLite Database
- Scikit-learn

**Frontend:**
- Next.js 14
- TypeScript
- Tailwind CSS
- Recharts for visualizations

## Setup

### Backend

```bash
cd backend
python -m venv venv
venv\Scripts\activate  # Windows
pip install -r requirements.txt
python app.py
```

Backend runs on `http://localhost:8000`

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Frontend runs on `http://localhost:3000`

## Usage

### Predict Transaction Category

**API Endpoint:**
```
POST http://localhost:8000/predict
Content-Type: application/json

{
  "text": "Starbucks payment via Amazon Pay"
}
```

**Response:**
```json
{
  "category": "Food & Dining",
  "confidence": 0.95,
  "reasoning": "Detected context 'Expense' from phrase 'payment via'. Classified as 'Food & Dining' based on semantic similarity.",
  "status": "SUCCESS"
}
```

### Categories

- Food & Dining
- Transport
- Groceries
- Bills
- Shopping
- Personal Care
- Health
- Entertainment
- Home & Living
- Travel
- Income
- Cash Withdrawal
- General

## Project Structure

```
ghci/
├── backend/
│   ├── app.py              # FastAPI server
│   ├── predict.py          # Main prediction logic
│   ├── pipeline/
│   │   └── classifier.py   # Classification pipeline
│   ├── embeddings/
│   │   └── sbert_embed.py  # SBERT model
│   └── config/
│       └── taxonomy.json   # Category definitions
├── frontend/
│   ├── app/
│   │   ├── dashboard/      # Dashboard page
│   │   ├── predict/        # Prediction page
│   │   └── feedback/       # Feedback page
│   └── components/         # Reusable components
└── README.md
```

## Key Features

### Context Detection
Automatically detects Income vs. Expense based on keywords:
- Income: "salary credited", "amount received", "reimbursed"
- Expense: "paid for", "bought", "payment via"

### Concept Mapping
Direct keyword-to-category mapping for high accuracy:
- "Starbucks" → Food & Dining
- "Uber" → Transport
- "kg apple" → Groceries (not Shopping)

### Zero-Shot Validation
Validates low-confidence predictions using hypothesis testing to prevent misclassification.

## License

MIT

## Author

Built with ❤️ for intelligent financial management
