# src/preprocess.py
"""Load raw CSVs, clean data, create per-trade and per-day features, and merge with Fear & Greed index.

Outputs:
- data/processed/merged_by_day.csv
- data/processed/account_level_summary.csv
"""

import os
import pandas as pd
import numpy as np

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
OUT_DIR = os.path.join(DATA_DIR, 'processed')
os.makedirs(OUT_DIR, exist_ok=True)

# --- Helpers ---
def load_trades(path):
    print('Loading trades from', path)
    df = pd.read_csv(path)
    # Basic inspections
    print('raw trades rows, cols:', df.shape)
    return df

def load_sentiment(path):
    print('Loading sentiment from', path)
    df = pd.read_csv(path)
    print('raw sentiment rows, cols:', df.shape)
    return df

def preprocess_trades(df):
    # Ensure time column is datetime
    if 'time' in df.columns:
        df['time'] = pd.to_datetime(df['time'], errors='coerce')
        # Create date column for daily aggregation
        df['date'] = df['time'].dt.date
    else:
        # Try common names
        for c in ['timestamp', 'ts']:
            if c in df.columns:
                df['time'] = pd.to_datetime(df[c], errors='coerce')
                df['date'] = df['time'].dt.date
                break

    # Numeric conversions
    for c in ['execution price', 'size', 'closedPnL', 'leverage']:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')

    # Standardize side column
    if 'side' in df.columns:
        df['side'] = df['side'].astype(str).str.lower()

    return df

def engineer_account_day_metrics(trades):
    # Per-account per-day aggregates
    agg = trades.groupby(['date','account']).agg(
        trades_count = ('size','count'),
        avg_size = ('size','mean'),
        total_volume = ('size','sum'),
        mean_leverage = ('leverage','mean'),
        total_pnl = ('closedPnL','sum'),
        mean_pnl = ('closedPnL','mean'),
        win_trades = (lambda x: (x>0).sum(), 'closedPnL'),
    )
    # Note: the lambda grouping above may not be accepted by older pandas; we'll compute after:
    trades['win'] = trades['closedPnL'].apply(lambda x: 1 if pd.notna(x) and x>0 else 0)
    agg2 = trades.groupby(['date','account']).agg(
        trades_count = ('size','count'),
        avg_size = ('size','mean'),
        total_volume = ('size','sum'),
        mean_leverage = ('leverage','mean'),
        total_pnl = ('closedPnL','sum'),
        mean_pnl = ('closedPnL','mean'),
        wins = ('win','sum'),
    ).reset_index()
    # win rate
    agg2['win_rate'] = agg2['wins'] / agg2['trades_count']
    return agg2

def aggregate_daily_market(trades):
    # Per-day totals across all accounts (market-level)
    daily = trades.groupby('date').agg(
        total_trades = ('size','count'),
        total_volume = ('size','sum'),
        mean_leverage = ('leverage','mean'),
        total_pnl = ('closedPnL','sum'),
    ).reset_index()
    return daily

def merge_with_sentiment(daily_df, sentiment_df):
    # normalize date formats
    sentiment_df = sentiment_df.copy()
    # try different column names
    if 'Date' in sentiment_df.columns:
        sentiment_df['date'] = pd.to_datetime(sentiment_df['Date'], errors='coerce').dt.date
    elif 'date' in sentiment_df.columns:
        sentiment_df['date'] = pd.to_datetime(sentiment_df['date'], errors='coerce').dt.date

    # If sentiment has a numeric index column (e.g., 'Index' or 'Value'), keep it
    # Keep Classification column as categorical label if present
    merged = pd.merge(daily_df, sentiment_df, on='date', how='left')
    return merged

def main():
    trades_path = os.path.join(DATA_DIR, 'historical_trades.csv')
    sentiment_path = os.path.join(DATA_DIR, 'fear_greed.csv')

    if not os.path.exists(trades_path) or not os.path.exists(sentiment_path):
        print('One or both datasets are missing. Please put them in data/ or run src/download_data.py')
        return

    trades = load_trades(trades_path)
    sentiment = load_sentiment(sentiment_path)

    trades = preprocess_trades(trades)
    acc_day = engineer_account_day_metrics(trades)
    daily = aggregate_daily_market(trades)
    merged = merge_with_sentiment(daily, sentiment)

    # Save outputs
    acc_day.to_csv(os.path.join(OUT_DIR, 'account_day_aggregates.csv'), index=False)
    daily.to_csv(os.path.join(OUT_DIR, 'merged_by_day.csv'), index=False)
    merged.to_csv(os.path.join(OUT_DIR, 'merged_with_sentiment.csv'), index=False)

    print('Saved processed files to', OUT_DIR)

if __name__ == '__main__':
    main()
