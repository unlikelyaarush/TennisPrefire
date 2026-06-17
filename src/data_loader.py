"""
Data loader module for downloading and combining ATP tennis match data.
Downloads data from TML-Database GitHub repository (more accurate than Jeff Sackmann's).
TML-Database: https://github.com/Tennismylife/TML-Database
"""

import os
import pandas as pd
import requests
from typing import Optional
from pathlib import Path


def download_atp_data(year: int, data_dir: str = "data/raw", 
                     use_tml: bool = True) -> Optional[str]:
    """
    Download ATP match data for a specific year from GitHub.
    
    Args:
        year: Year of data to download (1968-2025 for TML, 1981-2024 for Jeff Sackmann)
        data_dir: Directory to save the downloaded file
        use_tml: If True, use TML-Database (more accurate, includes 2025). 
                 If False, use Jeff Sackmann's data (fallback).
        
    Returns:
        Path to downloaded file if successful, None otherwise
    """
    if use_tml:
        # TML-Database: More accurate, includes 2025, uses official ATP player IDs
        # Files are named by year: 1968.csv, 1969.csv, ..., 2025.csv
        base_url = "https://raw.githubusercontent.com/Tennismylife/TML-Database/master/{}.csv"
        url = base_url.format(year)
        filepath = os.path.join(data_dir, f"atp_matches_{year}.csv")
    else:
        # Jeff Sackmann's data (fallback)
        base_url = "https://raw.githubusercontent.com/JeffSackmann/tennis_atp/master/atp_matches_{}.csv"
        url = base_url.format(year)
        filepath = os.path.join(data_dir, f"atp_matches_{year}.csv")
    
    os.makedirs(data_dir, exist_ok=True)
    
    # Skip if file already exists
    if os.path.exists(filepath):
        print(f"File already exists: {filepath}, skipping download")
        return filepath
    
    try:
        source = "TML-Database" if use_tml else "Jeff Sackmann"
        print(f"Downloading {year} data from {source}...")
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        
        with open(filepath, 'wb') as f:
            f.write(response.content)
        
        print(f"Successfully downloaded: {filepath}")
        return filepath
    
    except requests.exceptions.RequestException as e:
        print(f"Error downloading {year} from {source}: {e}")
        return None


def load_all_atp_data(start_year: int = 1981, end_year: int = 2025, 
                     data_dir: str = "data/raw", force_download: bool = False,
                     use_tml: bool = True) -> pd.DataFrame:
    """
    Download and combine all ATP match data files from TML-Database.
    
    TML-Database advantages:
    - More accurate and complete data
    - Includes 2025 data (no scraping needed!)
    - Uses official ATP player IDs
    - Covers 1968-2025 (vs. 1981-2024 for Jeff Sackmann)
    - Regularly updated with latest matches
    
    Args:
        start_year: Starting year (default: 1981, can go back to 1968 with TML)
        end_year: Ending year (default: 2025, TML has data up to 2025)
        data_dir: Directory to save/load data files
        force_download: If True, re-download even if files exist
        use_tml: If True, use TML-Database (recommended). 
                 If False, use Jeff Sackmann's data (fallback for older years).
        
    Returns:
        Combined DataFrame with all ATP match data
    """
    if force_download:
        # Remove existing files if forcing re-download
        for year in range(start_year, end_year + 1):
            filepath = os.path.join(data_dir, f"atp_matches_{year}.csv")
            if os.path.exists(filepath):
                os.remove(filepath)
    
    # Download all years from TML-Database (1968-2025)
    downloaded_files = []
    for year in range(start_year, end_year + 1):
        filepath = download_atp_data(year, data_dir, use_tml=use_tml)
        if filepath:
            downloaded_files.append(filepath)
        else:
            # If TML fails and we're using TML, try Jeff Sackmann as fallback for older years
            if use_tml and year < 2025:
                print(f"  TML-Database failed for {year}, trying Jeff Sackmann as fallback...")
                filepath = download_atp_data(year, data_dir, use_tml=False)
                if filepath:
                    downloaded_files.append(filepath)
    
    if not downloaded_files:
        raise ValueError("No data files were downloaded successfully")
    
    # Combine all CSV files
    print(f"\nCombining {len(downloaded_files)} data files...")
    dfs = []
    
    for filepath in downloaded_files:
        try:
            df = pd.read_csv(filepath, low_memory=False)
            print(f"Loaded {len(df)} matches from {os.path.basename(filepath)}")
            dfs.append(df)
        except Exception as e:
            print(f"Error loading {filepath}: {e}")
            continue
    
    if not dfs:
        raise ValueError("No data files could be loaded")
    
    # Combine all DataFrames
    combined_df = pd.concat(dfs, ignore_index=True)
    print(f"\nTotal matches loaded: {len(combined_df)}")
    
    # Report date range if tourney_date column exists
    if 'tourney_date' in combined_df.columns:
        print(f"Date range: {combined_df['tourney_date'].min()} to {combined_df['tourney_date'].max()}")
    
    return combined_df


if __name__ == "__main__":
    # Test the data loader with TML-Database
    print("Testing TML-Database loader...")
    df = load_all_atp_data(2024, 2025, use_tml=True)
    print(f"\nCombined dataset shape: {df.shape}")
    print(f"\nColumns: {df.columns.tolist()}")
    if 'tourney_date' in df.columns:
        print(f"\nDate range: {df['tourney_date'].min()} to {df['tourney_date'].max()}")

