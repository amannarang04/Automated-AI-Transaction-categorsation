# GitHub Push Instructions

## Step 1: Initialize Git Repository

```bash
cd "c:/Users/OMEN/Downloads/ghci (2)/ghci"
git init
```

## Step 2: Add All Files

```bash
git add .
```

## Step 3: Create Initial Commit

```bash
git commit -m "Initial commit: FinSense AI - Intelligent Transaction Categorization System"
```

## Step 4: Create GitHub Repository

1. Go to https://github.com/new
2. Repository name: `finsense-ai` (or your preferred name)
3. Description: "AI-powered financial transaction categorization using SBERT"
4. Keep it Public or Private (your choice)
5. **DO NOT** initialize with README (we already have one)
6. Click "Create repository"

## Step 5: Link and Push to GitHub

Replace `YOUR_USERNAME` with your GitHub username:

```bash
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/finsense-ai.git
git push -u origin main
```

## Alternative: Using GitHub Desktop

1. Open GitHub Desktop
2. File → Add Local Repository
3. Choose: `c:/Users/OMEN/Downloads/ghci (2)/ghci`
4. Click "Publish repository"
5. Choose name and visibility
6. Click "Publish"

## What's Included

✅ Backend code (FastAPI, SBERT classifier)
✅ Frontend code (Next.js dashboard)
✅ Configuration files (taxonomy.json)
✅ README.md with setup instructions
✅ .gitignore (excludes node_modules, venv, etc.)

## What's Excluded (via .gitignore)

❌ Test files (video_test.py, ambiguity_test.py, etc.)
❌ Debug files (debug_*.txt, *_results.txt)
❌ Dependencies (node_modules/, venv/)
❌ Build artifacts (.next/, __pycache__/)
❌ Temporary files (*.log, *.tmp)

## Repository Link

After pushing, your repository will be available at:
`https://github.com/YOUR_USERNAME/finsense-ai`

Share this link for your project! 🚀
