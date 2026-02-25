import sqlite3
import pandas as pd

# 1. Connect to the database and load the data
print("Loading data from SQLite...")
conn = sqlite3.connect('mlb_predictive_model.db')
query = "SELECT * FROM pitch_data"
df = pd.read_sql(query, conn)

# Ensure the data is sorted chronologically so our pitch sequences are correct
# Statcast usually provides events in reverse order, so we need to sort it
df = df.sort_values(by=['game_date', 'home_team', 'player_name']).reset_index(drop=True)

# 2. Calculate the "Baseline" (Average velocity of a pitcher's first 15 pitches in a game)
print("Calculating pitcher baselines...")
# Create a pitch count column for each pitcher per game
df['pitch_count'] = df.groupby(['game_date', 'player_name']).cumcount() + 1

# Filter for the first 15 pitches
first_15_pitches = df[df['pitch_count'] <= 15]

# Get the average initial velocity for each pitcher per game
baseline_velo = first_15_pitches.groupby(['game_date', 'player_name'])['release_speed'].mean().reset_index()
baseline_velo.rename(columns={'release_speed': 'baseline_speed'}, inplace=True)

# Merge the baseline back into the main dataset
df = pd.merge(df, baseline_velo, on=['game_date', 'player_name'], how='left')

# 3. Calculate the Rolling Current Velocity and the PFD
print("Calculating Pitcher Fatigue Decay (PFD)...")
# Let's look at their rolling average velocity over their last 5 pitches
df['rolling_speed'] = df.groupby(['game_date', 'player_name'])['release_speed'].transform(lambda x: x.rolling(window=5, min_periods=1).mean())

# The PFD Formula: (Current Rolling Speed - Baseline Speed) / Baseline Speed
df['pfd_metric'] = (df['rolling_speed'] - df['baseline_speed']) / df['baseline_speed']

# 4. Save the upgraded dataset back to the database
df.to_sql('pitch_data_with_features', conn, if_exists='replace', index=False)
conn.close()

print("Success! PFD metric added and saved to 'pitch_data_with_features' table.")