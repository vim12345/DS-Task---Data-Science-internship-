# src/analysis.py
"""Exploratory Data Analysis, statistical testing, and a baseline predictive model.

Produces:
- outputs/plots_*.png
- outputs/model_report.txt
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
import joblib

BASE = os.path.join(os.path.dirname(__file__), '..')
PROCESSED = os.path.join(BASE, 'data', 'processed')
OUT = os.path.join(BASE, 'outputs')
os.makedirs(OUT, exist_ok=True)

def load_processed():
    path = os.path.join(PROCESSED, 'merged_with_sentiment.csv')
    if not os.path.exists(path):
        raise FileNotFoundError('Run preprocess.py first to create ' + path)
    df = pd.read_csv(path)
    return df

def eda(df):
    print('EDA: head and describe')
    print(df.head())
    print(df.describe(include='all'))

    # Example: plot total_pnl over time (each plot saved separately)
    if 'date' in df.columns and 'total_pnl' in df.columns:
        df['date'] = pd.to_datetime(df['date'])
        plt.figure()
        plt.plot(df['date'], df['total_pnl'])
        plt.title('Total PnL over time')
        plt.xlabel('Date')
        plt.ylabel('Total PnL')
        plt.tight_layout()
        plt.savefig(os.path.join(OUT, 'total_pnl_over_time.png'))
        plt.close()

def group_stats(df):
    # If sentiment has 'Classification' column, compare groups
    if 'Classification' in df.columns:
        groups = df.groupby('Classification')['total_pnl'].agg(['mean','median','count','std'])
        print('\nPnL by sentiment classification:')
        print(groups)
        groups.to_csv(os.path.join(OUT, 'pnl_by_classification.csv'))

        # simple t-test between two groups if exactly 2 classes
        classes = df['Classification'].dropna().unique()
        if len(classes) == 2:
            a = df[df['Classification']==classes[0]]['total_pnl'].dropna()
            b = df[df['Classification']==classes[1]]['total_pnl'].dropna()
            tstat, p = stats.ttest_ind(a, b, equal_var=False, nan_policy='omit')
            print('T-test between', classes[0], 'and', classes[1], 'tstat,p:', tstat, p)
            with open(os.path.join(OUT, 'ttest_pnl.txt'), 'w') as f:
                f.write(f'T-test between {classes[0]} and {classes[1]}: t={tstat}, p={p}\n')

def baseline_model(df):
    # Build a simple logistic model: predict whether total_pnl>0 on a day using sentiment and volume features.
    df = df.copy()
    df['profitable'] = (df['total_pnl'] > 0).astype(int)
    # Choose predictors
    features = []
    if 'Value' in df.columns:
        df['sentiment_value'] = pd.to_numeric(df['Value'], errors='coerce')
        features.append('sentiment_value')
    if 'total_volume' in df.columns:
        features.append('total_volume')
    if 'mean_leverage' in df.columns:
        features.append('mean_leverage')

    df = df.dropna(subset=features + ['profitable'])
    if df.shape[0] < 50:
        print('Not enough rows for a stable model; skipping model training.')
        return

    X = df[features]
    y = df['profitable']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:,1]

    report = classification_report(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    print('Classification report:\n', report)
    print('ROC AUC:', auc)

    with open(os.path.join(OUT, 'model_report.txt'), 'w') as f:
        f.write('Features: ' + str(features) + '\n')
        f.write('Classification report:\n' + report + '\n')
        f.write('ROC AUC: ' + str(auc) + '\n')

    joblib.dump(model, os.path.join(OUT, 'baseline_logreg.joblib'))
    print('Saved baseline model and report to outputs/')

def main():
    df = load_processed()
    eda(df)
    group_stats(df)
    baseline_model(df)

if __name__ == '__main__':
    main()
