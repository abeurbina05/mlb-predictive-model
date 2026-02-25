import sqlite3
import pandas as pd 
import numpy as np 

print("Loading data to calculate Rolling Chase Rate...")
conn = sqlite3.connect('mlb_predictive_model.db')
df = pd.read_sql("SELECT * FROM pitch_data_with_features", conn)

# 1. Define the Strike Zone and Swings
# A standard strike zone is roughly plate_x between -0.83 and 0.83, and plate_z between 1.5 and 3.5
df['out_of_zone'] = np.where(
    (df['plate_x'] < -0.83) | (df['plate_x'] > 0.83) | 
    (df['plate_z'] < 1.5) | (df['plate_z'] > 3.5), 
    1, 0
)

# Identify if the batter swung (Statcast descriptions for swings)
swing_descriptions = ['hit_into_play', 'swinging_strike', 'foul', 'swinging_strike_blocked']
df['swung'] = np.where(df['description'].isin(swing_descriptions), 1, 0)

# 2. Calculate "Chases"
# A chase is when a pitch is out of the zone AND the batter swung
df['chase'] = np.where((df['out_of_zone'] == 1) & (df['swung'] == 1), 1, 0)

# 3. Calculate the Rolling Chase Rate (Last 30 pitches seen by the team)
print("Calculating Rolling Chase Rate for the batting team...")
# Sort chronologically
df = df.sort_values(by=['away_team', 'game_date']).reset_index(drop=True)

# Calculate the rolling sum of chases and out-of-zone pitches
# Note: For simplicity, we are mapping this to the away team representing the batters
df['team_rolling_chases'] = df.groupby('away_team')['chase'].transform(lambda x: x.rolling(window=30, min_periods=1).sum())
df['team_rolling_ooz_pitches'] = df.groupby('away_team')['out_of_zone'].transform(lambda x: x.rolling(window=30, min_periods=1).sum())

# The Chase Rate Formula: Chases / Total Out-of-Zone Pitches
df['rolling_chase_rate'] = df['team_rolling_chases'] / df['team_rolling_ooz_pitches']
df['rolling_chase_rate'] = df['rolling_chase_rate'].fillna(0) # Handle division by zero

# 4. Save the finalized dataset
df.to_sql('pitch_data_with_features', conn, if_exists='replace', index=False)
conn.close()

print("Success! Dataset fully engineered and ready for visualization.")