# Junior Data Scientist — Trader Behavior Insights
This repository contains a complete, step-by-step codebase to analyze the relationship between trader performance and market sentiment
(assignment referenced in the uploaded PDF). See the original assignment for dataset links: fileciteturn0file0

## What's included
- `src/download_data.py` — download helper (uses `gdown`) or manual instructions.
- `src/preprocess.py` — data cleaning, parsing, feature engineering, merging trader metrics with sentiment.
- `src/analysis.py` — EDA, visualizations, statistical tests, baseline model (logistic regression).
- `notebooks/analysis_notebook.ipynb` — interactive notebook (step-by-step cells).
- `requirements.txt` — packages to install.
- `README.md` (this file).

## Expected dataset placement
Place the two datasets (downloaded from the Google Drive links in the assignment PDF) into the `data/` folder with these filenames:
- `data/historical_trades.csv`  (Historical trader data from Hyperliquid)
- `data/fear_greed.csv`        (Bitcoin Fear & Greed index)

Alternatively run:
```bash
python src/download_data.py
```
(Requires internet and `gdown`.)

## Quick start
1. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate   # Linux / macOS
venv\Scripts\activate    # Windows
```
2. Install dependencies:
```bash
pip install -r requirements.txt
```
3. Download datasets (either manually or run the script):
```bash
python src/download_data.py
```
4. Preprocess and run analysis:
```bash
python src/preprocess.py
python src/analysis.py
```
or open the notebook:
```bash
jupyter notebook notebooks/analysis_notebook.ipynb
```

## Deliverables produced by the pipeline
- `data/processed/merged_by_day.csv` — per-day aggregated trader metrics merged with sentiment.
- `data/processed/account_level_summary.csv` — per-account aggregated statistics.
- `outputs/` — charts and model outputs (created by `src/analysis.py`).

---

If you want, I can also:
- convert the scripts to a runnable Streamlit dashboard,
- prepare a short presentation (PDF) with findings,
- or run the full analysis here if you upload the two datasets into the workspace.
