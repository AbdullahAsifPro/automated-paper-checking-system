# Context-Based Automated Paper Checking System

An NLP-based Automatic Short Answer Grading (ASAG) decision-support prototype developed for the **Department of Computer Science, University of Engineering and Technology (UET) Lahore** (Session 2025–2028).

**Team:** Meerub Alvii, Abdullah Asif, Hafiz Abdullah, Mahnoor  
**Supervisor:** Miss Areej

---

## Architecture & Methodology

This implementation follows the project proposal directly:

1. **Dataset:** Mohler ASAG (`nkazi/MohlerASAG` on Hugging Face) — cleaned, deduplicated, and split into leak-free `train` (70%), `val` (15%), and held-out `test` (15%) partitions.
2. **Preprocessing (`src/preprocessing.py`):** Preserves CS terminology and symbols (`C++`, `C#`, `O(n log n)`, hyphenated terms) for keyword matching while keeping natural sentence structure intact for Sentence-BERT.
3. **Semantic Similarity (`src/grading_engine.py`):** Pre-trained frozen **`sentence-transformers/all-mpnet-base-v2`** (inference only, no fine-tuning, no question-vector subtraction). Cosine similarity:
   $$S_{\text{ans}} = \frac{u_S \cdot u_R}{\|u_S\| \times \|u_R\|}$$
4. **Keyword Coverage (`src/keywords.py`):** Extracts key concepts from the reference answer (CS-preserving content terms or TF-IDF-ranked terms, with optional instructor-curated overrides) and checks matched vs. missing terms in the student response.
5. **Transparent Weighted Scoring:**
   $$\text{combined} = w_s \cdot S_{\text{ans,clipped}} + w_k \cdot C_{\text{kw}}, \qquad \text{marks} = \text{combined} \times M_{\max}$$
   Weights are selected strictly on the validation split (`val.csv`) and evaluated on the untouched test split (`test.csv`).
6. **Baseline (`src/baseline.py`):** TF-IDF (1–2 grams) + cosine similarity.
7. **Evaluation (`src/evaluate.py`):** Reports actual measured **Pearson correlation ($r$)**, **MAE**, **RMSE**, and supplementary **QWK** (rounded integer grades 0–5), and generates `EVALUATION_REPORT.md` plus matplotlib charts.
8. **Streamlit Prototype (`app.py`):** One-answer grading workflow with input validation, sample Mohler loader, estimated marks, similarity/coverage metrics, matched & missing keyword chips, transparent formula breakdown, optional batch CSV tab, and evaluation dashboard tab.

---

## Project Structure

```text
automated-paper-checker/
├── app.py                  # Streamlit web prototype
├── requirements.txt        # Python dependencies
├── README.md               # This file
├── EVALUATION_REPORT.md    # Actual measured evaluation results (generated)
├── src/
│   ├── __init__.py
│   ├── preprocessing.py    # Text cleaning, CS-aware tokenization, validation
│   ├── keywords.py         # Keyword extraction & coverage matching
│   ├── baseline.py         # TF-IDF + cosine similarity baseline
│   ├── grading_engine.py   # Frozen SBERT encoder & weighted scoring engine
│   ├── prepare_data.py     # Download, clean, and split Mohler ASAG
│   └── evaluate.py         # Val-set tuning, test-set evaluation, charts, report
├── data/                   # Raw snapshot + cleaned train/val/test CSVs
└── outputs/                # metrics.json, predictions CSV, weight search, plots
```

---

## Setup & How to Run

### 1. Create and activate the virtual environment

```powershell
cd D:\automated-paper-checker
python -m venv .venv --system-site-packages
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Prepare the Mohler ASAG dataset

```powershell
python src/prepare_data.py
```

### 3. Run baseline comparison, weight selection, and test evaluation

```powershell
python src/evaluate.py
```

This generates `EVALUATION_REPORT.md`, `outputs/metrics.json`, `outputs/weight_search.csv`, `outputs/test_predictions.csv`, and plots inside `outputs/`.

### 4. Launch the Streamlit grading prototype

```powershell
streamlit run app.py
```

---

## Scope & Limitations

- **Typed English text only:** OCR for handwritten/scanned papers is out of scope.
- **Computer-science short answers:** Benchmarked on Mohler ASAG; performance on other subjects/languages is not established.
- **Text-only grading:** Does not evaluate diagrams, mathematical proofs, or executable code.
- **Decision support:** Automated marks are advisory estimates only; instructors retain final grading authority.
