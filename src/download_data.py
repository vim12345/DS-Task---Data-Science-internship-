# src/download_data.py
"""Download the two datasets referenced in the assignment PDF (Google Drive).
If you prefer, download manually from the Drive links and place files into data/ folder.

Drive file IDs (from the assignment PDF):
- Historical Data ID: 1IAfLZwu6rJzyWKgBToqwSmmVYU6VbjVs
- Fear Greed Index ID: 1PgQC0tO8XN-wqkNyghWc_-mnrYv_nhSf

This script uses gdown to fetch files using the drive file id and saves them under data/.
"""

import os
import sys

try:
    import gdown
except Exception as e:
    print("gdown not installed. Please install with: pip install gdown")
    sys.exit(1)

BASE_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
os.makedirs(BASE_DIR, exist_ok=True)

files = {
    '1IAfLZwu6rJzyWKgBToqwSmmVYU6VbjVs': os.path.join(BASE_DIR, 'historical_trades.csv'),
    '1PgQC0tO8XN-wqkNyghWc_-mnrYv_nhSf': os.path.join(BASE_DIR, 'fear_greed.csv'),
}

for fid, out_path in files.items():
    url = f'https://drive.google.com/uc?id={fid}'
    print(f'Downloading {url} -> {out_path}')
    try:
        gdown.download(url, out_path, quiet=False)
    except Exception as e:
        print('Download failed:', e)
        print('Please download manually using the Drive link in the assignment PDF and place the file at:', out_path)
