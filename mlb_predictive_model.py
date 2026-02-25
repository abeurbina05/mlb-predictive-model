import sqlite3
import pandas as pd 
from pybaseball import statcast

# Step 1 pulling the data 
print("Fetching Statcast data... ")
df_statcast = statcast(start_dt='2025-03-27', end_dt = '2025-04-04')

# Step 2 Transform the data 
# Return 90 plus columns cut it down for the ones i want to keep 
columns_to_keep = [
    'game_date', 'player_name', 'pitch_type', 'release_speed', 
    'release_spin_rate', 'pfx_x', 'pfx_z', 'plate_x', 'plate_z', 
    'events', 'description', 'home_team', 'away_team'
]

# Create a clean dataframe 
df_clean = df_statcast[columns_to_keep.copy()]

# drop rows 
df_clean = df_clean.dropna(subset=['release_speed', 'release_spin_rate'])

print(f"Data transformed. Total valid pitches captured: {len(df_clean)}")

#Load data 
#Connect to database 
print("Loading into database...")
conn = sqlite3.connect("mlb_predictive_model.db")

#Write the datatable 
df_clean.to_sql("pitch_data", conn, if_exists="replace", index=False)

conn.close()
print("Pipeline Complete! data has been saved to mlb_predictive_model.db")
