"""
ATP match data loader.

Downloads per-year CSV files from TML-Database and combines them into a single
DataFrame. Falls back to Jeff Sackmann's data for any year that fails.

Author: Aarush Channur
"""

import os
from typing import Optional

import pandas as pd
import requests


def download_atp_data(year: int, data_dir: str = "data/raw",
                      use_tml: bool = True) -> Optional[str]:
    """Download one year of ATP match data. Returns the local filepath, or None on failure."""
    if use_tml:
        url = f"https://raw.githubusercontent.com/Tennismylife/TML-Database/master/{year}.csv"
    else:
        url = f"https://raw.githubusercontent.com/JeffSackmann/tennis_atp/master/atp_matches_{year}.csv"

    filepath = os.path.join(data_dir, f"atp_matches_{year}.csv")
    os.makedirs(data_dir, exist_ok=True)

    if os.path.exists(filepath):
        return filepath

    try:
        source = "TML-Database" if use_tml else "Jeff Sackmann"
        print(f"Downloading {year} from {source}…")
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        with open(filepath, 'wb') as f:
            f.write(r.content)
        return filepath
    except requests.exceptions.RequestException as e:
        print(f"Download failed for {year}: {e}")
        return None


def load_all_atp_data(start_year: int = 1981, end_year: int = 2025,
                      data_dir: str = "data/raw", force_download: bool = False,
                      use_tml: bool = True) -> pd.DataFrame:
    """Download and combine per-year ATP CSV files into a single DataFrame."""
    if force_download:
        for year in range(start_year, end_year + 1):
            p = os.path.join(data_dir, f"atp_matches_{year}.csv")
            if os.path.exists(p):
                os.remove(p)

    downloaded = []
    for year in range(start_year, end_year + 1):
        path = download_atp_data(year, data_dir, use_tml=use_tml)
        if path:
            downloaded.append(path)
        elif use_tml:
            path = download_atp_data(year, data_dir, use_tml=False)
            if path:
                downloaded.append(path)

    if not downloaded:
        raise ValueError("No data files downloaded successfully.")

    print(f"\nCombining {len(downloaded)} files…")
    dfs = []
    for path in downloaded:
        try:
            dfs.append(pd.read_csv(path, low_memory=False))
        except Exception as e:
            print(f"Could not load {path}: {e}")

    if not dfs:
        raise ValueError("No data files could be loaded.")

    combined = pd.concat(dfs, ignore_index=True)
    print(f"Total: {len(combined):,} matches loaded")
    if 'tourney_date' in combined.columns:
        print(f"Date range: {combined['tourney_date'].min()} – {combined['tourney_date'].max()}")
    return combined
