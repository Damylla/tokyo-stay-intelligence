# Tokyo Stay Intelligence

Tokyo Stay Intelligence explores Tokyo's short-term rental market with Python, PostgreSQL, and a Streamlit app. The project follows a listing snapshot from data cleaning through feature engineering, price estimation, host-aware evaluation, and SHAP explainability.

| Streamlit page | What you can explore |
| --- | --- |
| Market Intelligence | Compare observed asking prices and listing counts by neighbourhood or room type. Add the cleaned snapshot to combine filters and see the full price distribution. |
| Price Predictor | Estimate nightly asking prices in JPY with the fitted XGBoost pipeline. |
| Explainable AI | Explore global feature importance and reconstruct an individual prediction with Tree SHAP after submitting a listing. |
| Model Performance | Compare the median baseline and tuned model, inspect errors by group, and review residual diagnostics. |

## Run the app

Use Python **3.14** to match the original model export. The application is also tested on Python 3.12 with the matching scikit-learn and XGBoost versions in `requirements.txt`.

```bash
git clone https://github.com/Damylla/tokyo-stay-intelligence.git
cd tokyo-stay-intelligence
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on macOS/Linux or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. Then run:

```bash
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

Open [http://localhost:8501](http://localhost:8501). You can choose a different port with `--server.port 8502`.

The published summaries power Market Intelligence, Model Performance, and global SHAP on a fresh clone. For live estimation and local SHAP, place your existing trusted model export at `artifacts/final_model.joblib`, or set the `TOKYO_MODEL_PATH` environment variable to its local path. The app loads this fitted `TransformedTargetRegressor` and its preprocessing pipeline without retraining. For the full market dashboard, add `data/processed/tokyo_listings_clean.csv` from notebook 02.

## Reproduce the analysis

Download the detailed Tokyo `listings.csv.gz` from the **25 September 2026** snapshot at [Inside Airbnb](https://beta.insideairbnb.com/get-the-data/) and save it locally as `data/raw/listings.csv.gz`. The original snapshot has 35,970 listings, of which 33,581 have usable prices. Run JupyterLab from the repository root with `python -m jupyterlab`. Plotly PNG exports use Kaleido with Chrome or Chromium. If Chrome is unavailable, install it with `kaleido_get_chrome`.

| Notebook | Purpose |
| --- | --- |
| `01_veriyi_tani.ipynb` | Inspect the original data and compare asking prices across selected districts and room types. |
| `02_data_cleaning.ipynb` | Clean listing records, extract amenities, and write the market dataset. |
| `03_eda.ipynb` | Explore pricing, capacity, amenities, and geographic patterns. |
| `04_sql_analysis.ipynb` | Run checked-in PostgreSQL analysis queries against the locally loaded clean dataset. Optional for model training. |
| `05_feature_engineering.ipynb` | Calculate features, split listings by host, and save preprocessing and train/holdout inputs. |
| `06_machine_learning.ipynb` | Benchmark regressors, tune XGBoost with GroupKFold, and export `artifacts/final_model.joblib`. |
| `07_model_evaluation.ipynb` | Measure holdout performance, bias, price-segment errors, and outlier sensitivity. |
| `08_explainable_ai.ipynb` | Generate global and local SHAP diagnostics and write the explainability report. |

Run the notebooks in numerical order. Reuse an existing trusted model export for the app if you already have it. Notebook 06 refits the experiments and can take considerable time.

### Optional PostgreSQL setup

1. Copy `.env.example` to `.env` and fill in your local PostgreSQL connection settings.
2. Create a database matching `DB_NAME`, then apply `sql/01_create_schema.sql` using the PostgreSQL client `psql`:

   ```bash
   psql -h 127.0.0.1 -U postgres -d tokyo_stay_intelligence -v ON_ERROR_STOP=1 -f sql/01_create_schema.sql
   ```

3. From the repository root, open `psql` for that database and load the clean CSV into the empty table. Use the CSV from the updated notebook 02, which exports nullable integer columns in the format PostgreSQL expects.

   ```sql
   \copy public.listings FROM 'data/processed/tokyo_listings_clean.csv' WITH (FORMAT csv, HEADER true)
   \i sql/06_create_indexes.sql
   ```

4. Run notebook 04. It displays the first 20 rows of each query result using a read-only connection.

## Model evaluation

The existing tuned XGBoost pipeline models `log1p(price)` and converts predictions back to JPY with `expm1`. Five-fold GroupKFold groups listings by host during model selection. The final evaluation uses 6,635 listings from held-out hosts.

| Published holdout metric | Tuned XGBoost |
| --- | ---: |
| Mean absolute error | ¥10,084 |
| Median absolute error | ¥4,430 |
| Root mean squared error | ¥49,617 |
| R² | 0.060 |
| MAE reduction vs. median baseline | 29.3% |

The large difference between RMSE and median absolute error reflects heavy-tailed errors. Predictions estimate listing asking prices. Individual SHAP contributions explain the model on its log-price scale and do not establish causal price effects. See [evaluation](artifacts/evaluation/evaluation_report.md) and [explainability](artifacts/explainability/explainability_report.md) for methodology and limitations.

## Project layout and verification

- `streamlit_app.py` registers the four pages. `app/views/` handles rendering, while `app/services/` handles feature engineering, prediction and SHAP.
- `artifacts/` contains published aggregate results and model metadata. `visualizations/` contains charts from the notebooks.
- `sql/` contains the PostgreSQL schema, queries and indexes.
- `python -m pytest -q` verifies notebook structure and code syntax, SHAP reconstruction, the predictor-to-SHAP session flow, and dashboard controls without private artifacts.

The repository keeps raw and processed listings, fitted model exports, `.env`, and Streamlit secrets local. Before committing notebook changes, clear all outputs and review the staged files with `git diff --cached --stat`. Some notebook cells display individual listing information during local execution.
