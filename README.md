# ShadowFox ML Engineer Internship

The three tasks completed during the ShadowFox Machine Learning internship, in order of difficulty:

| Task | Level | Project | Headline result |
|---|---|---|---|
| [Task 1](Task1) | Beginner | Boston house price prediction | Gradient Boosting, CV R² **0.886**, hold-out R² **0.907** |
| [Task 2](Task2) | Intermediate | Used-car selling price prediction + Streamlit app | Linear + XGBoost ensemble, CV R² **0.941**, MAE **₹0.63 lakh** |
| [Task 3](Task3) | Advanced | GPT-2 language model analysis and deployment | Generation loop rebuilt from scratch, 8 decoding strategies compared, reusable generation service |

Everything runs on a normal laptop CPU. No GPU or paid APIs are needed.

## Repository structure

```
Task1/   Boston_House_price_prediction.ipynb, HousingData.csv
Task2/   Car_Price_Analysis.ipynb, train.py, app.py, model.joblib, car_data.csv, README.md
Task3/   Advanced_Level_Task.ipynb
```

---

## Task 1: Boston house price prediction

Predicts the median home value (`MEDV`, in $1000s) of Boston suburbs from 12 neighbourhood features
such as rooms per dwelling, crime rate and pupil–teacher ratio.

**Approach**
- 506 homes; 20 missing values in each of six columns, filled with the median inside the pipeline (no data leakage).
- Target modelled as log(MEDV), since it is right-skewed and capped at $50k.
- The `B` column is excluded because it encodes the racial make-up of each town.
- Six models compared with 5-fold cross-validation repeated 5 times.

| Model | CV R² | CV MAE ($1000s) | CV RMSE ($1000s) |
|---|---|---|---|
| **Gradient Boosting** | **0.886** | **2.13** | **3.05** |
| XGBoost | 0.874 | 2.17 | 3.21 |
| Random Forest | 0.844 | 2.37 | 3.56 |
| Linear Regression | 0.743 | 3.10 | 4.57 |
| Ridge | 0.743 | 3.10 | 4.57 |
| Lasso | 0.742 | 3.10 | 4.58 |

**Hold-out test (20%):** R² 0.907, MAE about $1,900.

**Key findings:** average rooms (`RM`) and the share of lower-status residents (`LSTAT`) are the main price
drivers, followed by distance to employment centres (`DIS`). Tree ensembles beat linear models by about
a third in RMSE because these relationships are curved.

---

## Task 2: Car selling price prediction

Estimates the resale price of a used car or two-wheeler (in lakhs of rupees) from fuel type, years of
service, showroom price, previous owners, kilometres driven, seller type and transmission.
See [Task2/README.md](Task2/README.md) for full details.

**Approach**
- 299 listings after removing duplicates; log transforms for skewed prices and kilometres.
- Seven models compared with repeated cross-validation; a 2:1 blend of Linear Regression and XGBoost
  performed best and is the deployed model.
- `train.py` holds the pipeline and is shared by the notebook and the app.

**Results:** CV R² 0.941, MAE ₹0.63 lakh (hold-out R² 0.886).

**Key findings:** showroom price is the strongest predictor; cars lose about 6% of value per year;
diesel cars resell about 18% higher than petrol; each previous owner costs about 9%.

**Web app:** a Streamlit app gives an estimated price, a typical range and the share of showroom price retained.

---

## Task 3: GPT-2 language model analysis

A deep dive into GPT-2 small (124M parameters) using Hugging Face Transformers:

- Architecture, parameter breakdown and byte-level BPE tokenisation
- Forward pass re-derived by hand, and a generation loop written from scratch with a KV cache
  (output matches Hugging Face's `generate` exactly)
- 8 decoding strategies compared on diversity, repetition, perplexity and speed
- Perplexity across text types, per-token surprisal, attention maps and embeddings
- Capability probes, zero-shot vs few-shot classification, and a gender-bias probe
- Inference speed, KV-cache speed-up (4.3×) and a GPT-2 vs DistilGPT-2 comparison
- A reusable generation service class and an optional Gradio demo

| Measure | Result |
|---|---|
| Perplexity, encyclopedic text vs shuffled words | 14.2 vs 975.6 |
| Characters per token, English vs Hindi | 6.06 vs 0.61 |
| Sentiment accuracy, zero-shot → 4-shot | 67% → 75% |
| Generation speed on CPU (KV cache) | 18.5 tokens/s |

---

## How to run

```bash
python -m venv venv
venv\Scripts\activate            # Linux/macOS: source venv/bin/activate
pip install pandas numpy scikit-learn xgboost matplotlib seaborn jupyter streamlit joblib
```

**Task 1:** open `Task1/Boston_House_price_prediction.ipynb` in Jupyter and run all cells.

**Task 2:**
```bash
cd Task2
pip install -r requirements.txt
python train.py          # retrains and saves model.joblib
streamlit run app.py     # opens http://localhost:8501
```

**Task 3:**
```bash
pip install torch transformers
# optional, for the web demo: pip install gradio
```
Then open `Task3/Advanced_Level_Task.ipynb` and run all cells. GPT-2 (~550 MB) downloads on first run.

## Tech stack

Python · pandas · NumPy · scikit-learn · XGBoost · PyTorch · Hugging Face Transformers · Matplotlib · Seaborn · Streamlit · Gradio · Jupyter
