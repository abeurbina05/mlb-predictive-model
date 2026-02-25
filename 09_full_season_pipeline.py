import sqlite3
import pandas as pd
from pybaseball import statcast
import time
from datetime import datetime, timedelta

print("Initializing Full-Season Data Pipeline...")

# 1. Define the parameters for the 2025 Regular Season
start_date = datetime(2025, 3, 18)
end_date = datetime(2025, 9, 28)
chunk_size_days = 14 # Pulling two weeks at a time to avoid API timeouts

# Define the columns we need to keep the database lightweight
columns_to_keep = [
    'game_date', 'player_name', 'pitch_type', 'release_speed', 
    'release_spin_rate', 'pfx_x', 'pfx_z', 'plate_x', 'plate_z', 
    'events', 'description', 'home_team', 'away_team', 'home_score', 'away_score'
]

# Connect to the database
conn = sqlite3.connect('mlb_predictive_model_full.db') # Creating a new DB for the massive dataset

current_start = start_date

while current_start <= end_date:
    current_end = current_start + timedelta(days=chunk_size_days - 1)
    if current_end > end_date:
        current_end = end_date
        
    start_str = current_start.strftime('%Y-%m-%d')
    end_str = current_end.strftime('%Y-%m-%d')
    
    print(f"\nFetching batch: {start_str} to {end_str}...")
    
    try:
        # Extract
        df_chunk = statcast(start_dt=start_str, end_dt=end_str)
        
        if not df_chunk.empty:
            # Transform
            # Keep only columns that actually exist in the return payload to prevent KeyError
            available_columns = [col for col in columns_to_keep if col in df_chunk.columns]
            df_clean = df_chunk[available_columns].copy()
            
            # Drop rows missing crucial metrics
            df_clean = df_clean.dropna(subset=['release_speed', 'release_spin_rate'])
            
            # Load
            # 'append' adds the new chunk to the bottom of the existing table
            df_clean.to_sql('pitch_data', conn, if_exists='append', index=False)
            print(f"Successfully loaded {len(df_clean)} pitches into the database.")
        else:
            print("No games found in this date range.")
            
    except Exception as e:
        print(f"Error fetching data for {start_str} to {end_str}: {e}")
        
    # Be polite to the API so we don't get banned
    time.sleep(3)
    
    # Move to the next chunk
    current_start = current_end + timedelta(days=1)

# Verify the final database size
total_rows = pd.read_sql("SELECT COUNT(*) FROM pitch_data", conn).iloc[0, 0]
print(f"\n✅ Pipeline Complete! Total pitches saved: {total_rows:,}")

conn.close()