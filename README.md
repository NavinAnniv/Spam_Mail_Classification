# Email Spam Detection

An end-to-end NLP email spam classification system built in Python using **spaCy**, **scikit-learn**, and **FastAPI**. Starting from a labeled dataset of emails, the system normalizes raw text, converts messages into Bag-of-Words n-gram features, classifies emails as **HAM** (legitimate) or **SPAM** (junk/phishing) using a trained **Multinomial Naive Bayes** model, and serves predictions through an interactive web UI and REST API.

---

## Overview

Manual email filtering and static keyword rule-lists break down quickly as spammers vary their phrasing. Instead of brittle rules, this project learns the statistical vocabulary patterns of spam vs. legitimate mail from labeled data:

| Without NLP | With NLP (This Project) |
| :--- | :--- |
| Manual flagging of junk mail | Automatic **HAM** vs. **SPAM** classification |
| Static rule-lists miss new phrasing | Learns statistical word & bigram patterns from data |
| Inboxes accumulate clutter and phishing risk | Flags spam with confidence scores and token-level explanations |

---

## System Architecture

The system is organized into two pipelines connected by a shared model store (`models/`), guaranteeing that inference applies the exact same preprocessing and vocabulary transformation used during training.

```mermaid
flowchart LR
    subgraph Build["Build Pipeline (Offline)"]
        A["Email Dataset<br/>(CSV)"] --> B["Preprocess<br/>(spaCy clean + lemma)"]
        B --> C["CountVectorizer<br/>(Bag of Words, 1-2 ngrams)"]
        C --> D["MultinomialNB<br/>(Train & Evaluate)"]
    end

    D -- "Save artifacts" --> M[("Model Store: models/<br/>spam_model.pkl<br/>count_vectorizer.pkl")]
    M -- "Load artifacts" --> F

    subgraph Serve["Serve Pipeline (Online)"]
        E["Incoming Email<br/>(Web UI / API)"] --> F["clean_text()<br/>(spaCy)"]
        F --> G["Saved Vectorizer<br/>(Transform)"]
        G --> H["MultinomialNB<br/>(Predict + Log-Odds)"]
        H --> I["HAM (Safe)"]
        H --> J["SPAM (Flagged)"]
    end
```

1. **Build Pipeline (Offline):** Loads raw labeled emails, cleans text with `clean_batch()`, fits a 5,000-feature `CountVectorizer`, trains a `MultinomialNB` classifier, evaluates test performance, and persists `spam_model.pkl` and `count_vectorizer.pkl`.
2. **Serve Pipeline (Online):** Accepts single or batch emails via FastAPI, applies the exact same `clean_text()` normalization, transforms text with the saved vectorizer, and returns the predicted label, class probabilities, and top influential tokens.

---

## NLP & ML Techniques

| Component | Implementation | Purpose |
| :--- | :--- | :--- |
| **Text Cleaning & Lowercasing** | `str(text).lower()` + regex | Normalizes casing and strips URLs (`http\S+`) |
| **Punctuation & Stop-Words** | `re.sub(r"[^a-zA-Z ]", "")` + `token.is_stop` | Removes symbols, numbers, and common filler words |
| **Tokenization & Lemmatization** | spaCy (`en_core_web_sm`) `token.lemma_` | Splits text into tokens and reduces words to base forms |
| **Feature Extraction** | `CountVectorizer(max_features=5000, ngram_range=(1, 2))` | Bag-of-Words vectors capturing unigrams and bigrams |
| **Classifier** | `MultinomialNB(alpha=1.0)` | Probabilistic classifier with Laplace smoothing |

---

## Project Structure

```text
Spam_Mail_Classification/
├── data/
│   ├── raw/
│   │   └── email_spam_dataset.csv     # Labeled raw email dataset
│   └── processed/
│       └── cleaned_emails.csv         # Preprocessed dataset with clean_email column
├── models/
│   ├── count_vectorizer.pkl           # Fitted CountVectorizer (5,000 features)
│   └── spam_model.pkl                 # Trained MultinomialNB classifier
├── src/
│   ├── api/
│   │   ├── app.py                     # FastAPI application & prediction endpoints
│   │   └── static/
│   │       ├── index.html             # Web UI layout
│   │       ├── styles.css             # UI styling
│   │       └── app.js                 # Frontend logic (single, batch, history)
│   ├── data/
│   │   ├── load_data.py               # CSV dataset loader
│   │   ├── preprocess.py              # clean_text() and clean_batch() via spaCy
│   │   └── process_dataset.py         # Full dataset cleaning pipeline
│   ├── features/
│   │   └── vectorizer.py              # Feature extraction & vectorizer persistence
│   └── models/
│       ├── build_model.py             # MultinomialNB model definition
│       ├── train.py                   # Train/test split fitting & model export
│       ├── evaluate.py                # Classification report & confusion matrix
│       └── predict.py                 # Interactive CLI email tester
├── main.py                            # Dataset processing entry point
├── requirements.txt                   # Python dependencies
└── README.md
```

---

## Model Evaluation

Evaluated on a stratified 20% held-out test split (1,115 emails: 966 `ham`, 149 `spam`) using `src/models/evaluate.py`:

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **ham** | 0.98 | 0.99 | 0.99 | 966 |
| **spam** | 0.96 | 0.90 | 0.93 | 149 |
| **Accuracy** | | | **0.98** | **1,115** |

---

## Web UI & API

### Web Interface
- **Single Email Mode:** Paste any email or try built-in Spam/Ham sample presets to view the verdict, probability bars, top log-odds feature signals, and preprocessed text output.
- **Batch Scan Mode:** Classify up to 200 emails at once by pasting multi-line text or uploading a `.txt`/`.csv` file, filter results by verdict, and export results to CSV.
- **History:** Locally stored history of recent classifications for quick re-inspection.

### Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the interactive web UI |
| `GET` | `/api/health` | Returns model type, vocabulary size, n-gram range, and classes |
| `POST` | `/api/predict` | Classifies a single email (`{"email": "..."}`) with probabilities and token signals |
| `POST` | `/api/predict-batch` | Classifies up to 200 emails (`{"emails": ["..."]}`) with summary counts |

---

## Running the App

Start the FastAPI server from the project root using the virtual environment:

```powershell
.\.venv\Scripts\uvicorn.exe src.api.app:app --host 127.0.0.1 --port 8000 --reload
```

Then open:
- **Web UI:** `http://127.0.0.1:8000`
- **API Docs (Swagger):** `http://127.0.0.1:8000/docs`
