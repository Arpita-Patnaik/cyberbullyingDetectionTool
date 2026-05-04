# Cyberbullying & Hate Speech Detection Tool

> A complete end-to-end NLP project that detects cyberbullying and hate speech from text using classical ML, deep learning, and transformer-based models.

---

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Pipeline](#pipeline)
- [Models & Results](#models--results)
- [Tech Stack](#tech-stack)
- [Installation](#installation)
- [Usage](#usage)
- [Key Challenges & Solutions](#key-challenges--solutions)
- [Saved Files](#saved-files)
- [Future Improvements](#future-improvements)

---

## Overview

This project builds a text classification system that detects **6 categories** of cyberbullying and hate speech from social media text (tweets). The system progresses through three generations of models — from classical ML to deep learning to transformers — comparing performance at each stage.

### What it detects:

| Category | Description |
|---|---|
| `not_cyberbullying` | Safe, normal text |
| `gender` | Gender-based hate speech |
| `ethnicity` | Ethnic/racial hate speech |
| `religion` | Religious hate speech |
| `age` | Age-based discrimination |
| `other_cyberbullying` | Direct personal attacks & bullying |

---

## Dataset

**Source:** [Cyberbullying Classification — Kaggle](https://www.kaggle.com/datasets/andrewmvd/cyberbullying-classification)

| Property | Value |
|---|---|
| Raw samples | 47,692 tweets |
| After cleaning | 45,711 tweets |
| Number of classes | 6 |
| Class balance | ~16–17% each (near perfect) |
| Imbalance ratio | 1.02× |
| Avg words per tweet | 23.7 |

> **Key insight:** The dataset is remarkably well-balanced — no SMOTE or oversampling needed. Class weights used as a safety net.

---

## Project Structure

```
cyberbullying-detector/
│
├── data/
│   ├── cyberbullying_tweets.csv      ← Raw downloaded dataset
│   ├── cleaned_tweets.csv            ← Preprocessed dataset
│   ├── class_distribution.png        ← EDA chart
│   ├── text_length_analysis.png      ← EDA chart
│   └── wordclouds.png                ← Word clouds per class
│
├── models/
│   ├── label_encoder.pkl             ← Sklearn LabelEncoder
│   ├── tfidf_vectorizer.pkl          ← TF-IDF vectorizer
│   ├── svm_model.pkl                 ← Trained SVM model
│   ├── vocab.pkl                     ← Word vocabulary (LSTM)
│   ├── tokenizer.pkl                 ← LSTM tokenizer
│   ├── lstm_best.pt                  ← Best LSTM weights
│   ├── bilstm_best.pt                ← Best BiLSTM weights
│   └── bert/
│       ├── bert_classifier.pt        ← DistilBERT weights
│       ├── tokenizer_config.json     ← BERT tokenizer config
│       └── vocab.txt                 ← BERT vocabulary
│
└── notebooks/
    ├── 01_EDA.ipynb                  ← Exploratory Data Analysis
    ├── 02_preprocessing.ipynb        ← Text cleaning pipeline
    ├── 03_ml_models.ipynb            ← SVM, LR, Naive Bayes
    ├── 04_deep_learning.ipynb        ← LSTM & BiLSTM (PyTorch)
    └── 05_transformers.ipynb                 ← DistilBERT fine-tuning
```

---

## Pipeline

```
Raw Tweet Text
      │
      ▼
┌─────────────────────────────────┐
│         PREPROCESSING           │
│  • Lowercase                    │
│  • Remove URLs, @mentions       │
│  • Convert emojis → text        │
│  • Expand contractions          │
│  • Normalize slang (100+ rules) │
│  • Remove special characters    │
│  • Remove stopwords             │
│  • Lemmatization (WordNet)      │
└───────────────┬─────────────────┘
                │
      ┌─────────┴──────────┐
      │                    │
      ▼                    ▼
┌───────────┐      ┌──────────────┐
│  TF-IDF   │      │  Tokenizer   │
│ Vectorizer│      │  + Padding   │
│ (50K feat)│      │  (seq len=60)│
└─────┬─────┘      └──────┬───────┘
      │                   │
      ▼                   ▼
┌──────────┐      ┌───────────────┐
│ ML Models│      │  DL Models    │
│ • SVM    │      │  • LSTM       │
│ • LR     │      │  • BiLSTM     │
│ • NB     │      │  • DistilBERT │
└──────────┘      └───────────────┘
      │                   │
      └─────────┬─────────┘
                ▼
     6-Class Prediction +
     Confidence Score
```

---

## Models & Results

### Performance Comparison

| Model | Type | Accuracy | F1 Score |
|---|---|---|---|
| Naive Bayes | Classical ML | 78.08% | 0.7680 |
| SVM | Classical ML | 83.99% | 0.8390 |
| Logistic Regression | Classical ML | 84.15% | 0.8430 |
| LSTM | Deep Learning | 84.44% | 0.8445 |
| BiLSTM | Deep Learning | 84.57% | 0.8466 |
| **DistilBERT** | **Transformer** | **84.92%** | **0.8489** |

### Per-Class Performance (BiLSTM)

| Class | F1 Score | Notes |
|---|---|---|
| ethnicity | 0.980 | ✅ Excellent — distinct vocabulary |
| age | 0.977 | ✅ Excellent |
| religion | 0.947 | ✅ Great |
| gender | 0.879 | ⚠️ Good |
| other_cyberbullying | 0.627 | ❌ Hard — vague catch-all category |
| not_cyberbullying | 0.612 | ❌ Hard — overlaps with mild content |

> **Key insight:** The ~85% ceiling is expected. `other_cyberbullying` and `not_cyberbullying` are genuinely ambiguous even for humans. This is how real content moderation works — unclear cases go to human review.

### Why SVM Was Chosen Over Logistic Regression
Despite LR having a slightly higher test F1 (0.8430 vs 0.8390), SVM was chosen because its **cross-validation F1 (0.8378) marginally beat LR's (0.8374)**, meaning SVM generalizes slightly better to unseen data — the most important real-world metric.

---

## Tech Stack

### Core Libraries
| Library | Version | Purpose |
|---|---|---|
| Python | 3.14 | Core language |
| Pandas | 2.x | Data manipulation |
| NumPy | 1.x | Numerical operations |
| Matplotlib / Seaborn | latest | Visualization |
| WordCloud | latest | EDA word clouds |

### NLP & Preprocessing
| Library | Purpose |
|---|---|
| NLTK | Stopwords, lemmatization, tokenization |
| contractions | Expand "don't" → "do not" |
| emoji | Convert 😡 → "angry face" |
| scikit-learn | TF-IDF, ML models, evaluation |

### Deep Learning
| Library | Purpose |
|---|---|
| PyTorch 2.11 | LSTM, BiLSTM implementation |
| HuggingFace Transformers | DistilBERT tokenizer & model |

### API & Data
| Tool | Purpose |
|---|---|
| Kaggle API (KGAT format) | Dataset download |

---

## Installation

```bash
# 1. Clone or create project directory
mkdir cyberbullying-detector
cd cyberbullying-detector

# 2. Install core dependencies (inside Jupyter)
import sys
!{sys.executable} -m pip install pandas numpy matplotlib seaborn wordcloud
!{sys.executable} -m pip install nltk contractions emoji scikit-learn
!{sys.executable} -m pip install torch --index-url https://download.pytorch.org/whl/cpu
!{sys.executable} -m pip install transformers kaggle tqdm
```

### NLTK Downloads
```python
import nltk
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('punkt')
nltk.download('omw-1.4')
```

### Kaggle Setup (New KGAT Token Format)
```python
import os, json

os.makedirs(os.path.expanduser('~/.kaggle'), exist_ok=True)

credentials = {
    "username": "your_kaggle_username",
    "key": "KGAT_your_token_here"
}
with open(os.path.expanduser('~/.kaggle/kaggle.json'), 'w') as f:
    json.dump(credentials, f)
```

---

## Usage

### Quick Restart (Load All Models)
```python
import torch, torch.nn as nn, pickle, numpy as np, pandas as pd
from transformers import DistilBertTokenizer, DistilBertModel

# Load label encoder
with open('models/label_encoder.pkl', 'rb') as f:
    le = pickle.load(f)

# Load SVM
with open('models/tfidf_vectorizer.pkl', 'rb') as f:
    tfidf = pickle.load(f)
with open('models/svm_model.pkl', 'rb') as f:
    svm = pickle.load(f)

# Load vocab
with open('models/vocab.pkl', 'rb') as f:
    vocab = pickle.load(f)
```

### Make a Prediction (SVM)
```python
def predict_svm(raw_text):
    import re, emoji, contractions
    from nltk.corpus import stopwords
    from nltk.stem   import WordNetLemmatizer

    lemmatizer = WordNetLemmatizer()
    stops = set(stopwords.words('english')) - {'not','no','never','hate'}

    # Clean
    text = raw_text.lower()
    text = re.sub(r'http\S+|@\w+', '', text)
    text = emoji.demojize(text, delimiters=(' ', ' '))
    text = contractions.fix(text)
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = [lemmatizer.lemmatize(w) for w in text.split()
              if w not in stops and len(w) > 1]
    cleaned = ' '.join(tokens)

    vec   = tfidf.transform([cleaned])
    pred  = svm.predict(vec)[0]
    return le.classes_[pred]

# Example
print(predict_svm("You are so stupid, nobody likes you!"))
# → other_cyberbullying

print(predict_svm("Having a wonderful day with family!"))
# → not_cyberbullying
```

---

## Key Challenges & Solutions

| Challenge | Solution Applied |
|---|---|
| Slang & abbreviations | 100+ entry slang dictionary (`u→you`, `kys→kill yourself`) |
| Emojis in text | `emoji.demojize()` converts 😡 → "angry face" |
| Contractions | `contractions.fix()` expands `don't→do not` |
| Class imbalance | `class_weight='balanced'` in all models |
| Overfitting in LSTM | Dropout (0.3–0.4), early stopping, gradient clipping |
| PyArrow conflicts | `np.array(df['col'].tolist())` instead of `.values` |
| Python 3.14 incompatibility | PyTorch instead of TensorFlow |
| Removed sklearn params | `multi_class` removed → handled automatically |
| Removed PyTorch params | `verbose` removed from schedulers |
| Kernel restart memory loss | Master Loader cell + all models saved to disk |

---

## Saved Files

All models are saved and can be reloaded without retraining:

```
models/
├── label_encoder.pkl       → Maps class names ↔ numbers
├── tfidf_vectorizer.pkl    → 50K feature TF-IDF (1+2 grams)
├── svm_model.pkl           → LinearSVC (C=best tuned value)
├── vocab.pkl               → 30K word vocabulary for LSTM
├── tokenizer.pkl           → LSTM tokenizer
├── lstm_best.pt            → Best LSTM epoch weights
├── bilstm_best.pt          → Best BiLSTM epoch weights
└── bert/
    └── bert_classifier.pt  → Fine-tuned DistilBERT weights
```

> **Reload time:** ~30 seconds to load all models from disk. No retraining required.

---

## Future Improvements

### Short Term
- [ ] **Step 8: LIME Explainability** — highlight which words triggered the flag
- [ ] **Step 9: Streamlit Web App** — interactive UI with confidence scores
- [ ] **Step 10: Error Analysis** — study what the model gets wrong and why

### Medium Term
- [ ] Upgrade to full **BERT-base** or **RoBERTa** for better accuracy
- [ ] Add **sarcasm detection** layer
- [ ] Expand slang dictionary with automated mining
- [ ] Add **multilingual support** (Hindi, Spanish cyberbullying)

### Long Term
- [ ] Real-time Twitter/Reddit stream monitoring
- [ ] Active learning — retrain on flagged-then-reviewed examples
- [ ] Ensemble model (SVM + BiLSTM + BERT voting)
- [ ] REST API with FastAPI for production deployment

---

## Lessons Learned

1. **Clean data beats complex models** — preprocessing had more impact than switching from SVM to BERT
2. **Dataset ceiling is real** — all models plateau around 85% due to genuinely ambiguous classes
3. **Classical ML is underrated** — SVM at 83.9% F1 with millisecond inference vs BERT at 84.9% with 30× slower inference
4. **Always save models** — kernel restarts are inevitable; saving to disk is non-negotiable
5. **Debug by reading errors** — most errors were simple version incompatibilities, not logic bugs

---

## Built With Guidance From

This project was built step-by-step with AI mentorship, covering:
- Real-world NLP engineering practices
- Debugging version compatibility issues
- Understanding tradeoffs between model complexity and performance
- Professional ML project structure and workflow

---
