# Scraper Compatibility Analysis

## Data Source Migration: Jeff Sackmann → TML-Database

This project originally used the [Jeff Sackmann ATP dataset](https://github.com/JeffSackmann/tennis_atp)
as its primary data source and included a web scraper to supplement 2025 data.

### Current Data Source

The project now uses the [TML-Database](https://github.com/Tennismylife/TML-Database) as its
primary source, which offers several advantages:

| Feature | Jeff Sackmann | TML-Database |
|---------|--------------|--------------|
| Coverage | 1968–2024 | 1968–present |
| 2025 data | Requires scraping | Included natively |
| Update frequency | Periodic | Regular |
| Player IDs | Custom | Official ATP IDs |

### Removed Components

- `scrape_2025_matches.py` — no longer needed; 2025 data comes from TML-Database directly
- `replicate_video.py` — standalone experiment, unrelated to core prediction pipeline

### Fallback Behaviour

`data_loader.py` automatically falls back to Jeff Sackmann's data for any year where the
TML-Database download fails, so the pipeline remains functional even during temporary
source outages.
