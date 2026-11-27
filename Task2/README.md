# Car Selling Price Prediction

Predicts an approximate resale price for a used car or two-wheeler from:
fuel type, years of service, showroom (present) price, number of previous owners,
kilometers driven, seller type (dealer/individual) and transmission (manual/automatic).

Prices are in **lakhs of rupees** (1 lakh = ₹1,00,000).

## Files
| File | Purpose |
|---|---|
| `car_data.csv` | Dataset (301 rows, 299 after removing duplicates) |
| `Car_Price_Analysis.ipynb` | EDA, model comparison, evaluation, key findings (already executed) |
| `train.py` | Training pipeline: compares 7 models, saves the best to `model.joblib` |
| `app.py` | Streamlit web app for price estimates |
| `model.joblib` | Trained pipeline (preprocessing + model) |
| `model_comparison.csv`, `metrics.json` | Scores from the last training run |

## Run it (Windows / Linux, CPU only)
```bash
python -m venv venv
venv\Scripts\activate          # Linux/WSL: source venv/bin/activate
pip install -r requirements.txt
python train.py                # retrains and rewrites model.joblib (~15 s)
streamlit run app.py           # opens http://localhost:8501
```
Re-run `python train.py` if you install different library versions, so the saved model matches them.

## Approach
- **Feature engineering:** `Years_Of_Service = 2019 − Year` (listings go up to 2018);
  `Car_Name` dropped (not one of the app inputs; showroom price captures most of it).
- **Preprocessing:** log(1+x) on showroom price and kms driven; scaling; one-hot encoding
  of fuel, seller and transmission. The target is modelled as log(price).
- **Validation:** 5-fold CV repeated 5 times (small dataset, so a single split is noisy).

| Model | CV R² | CV MAE (lakhs) | CV RMSE (lakhs) |
|---|---|---|---|
| **Linear + XGBoost ensemble (2:1)** | **0.941** | **0.632** | **1.185** |
| Linear Regression | 0.939 | 0.712 | 1.187 |
| Lasso | 0.939 | 0.714 | 1.194 |
| Ridge | 0.937 | 0.719 | 1.209 |
| XGBoost | 0.910 | 0.633 | 1.422 |
| Gradient Boosting | 0.909 | 0.635 | 1.440 |
| Random Forest | 0.896 | 0.677 | 1.512 |

Linear regression on log features extrapolates well to rare expensive cars; XGBoost is more
accurate on typical cars. Blending them gives the best overall result.

## Key findings (holding other features fixed)
- Showroom price dominates: 10% higher showroom price → ≈ 7.6% higher resale.
- About **−6% per year** of service; median car keeps ~80% of showroom price at 3 years, ~50% at 7.
- Diesel ≈ +18% vs petrol; each previous owner ≈ −9%; individual sellers ≈ −11% vs dealers.
- Kms driven and transmission matter little once age is known.

## Limitations
~300 listings from 2003–2018, mostly Maruti, Toyota, Hyundai, Honda and two-wheelers.
Estimates are weakest for luxury cars, CNG (2 rows) and very old vehicles. Prices reflect the
market when the data was collected, not today's prices.
