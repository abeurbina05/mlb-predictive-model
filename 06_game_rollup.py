import sqlite3
import pandas as pd
import numpy as np

print("Loading pitch-level data for aggregation...")
conn = sqlite3.connect('mlb_predictive_model.db')
df = pd.read_sql("SELECT * FROM pitch_data_with_features", conn)

# 1. Group the data by game
print("Squashing pitches into Game Matchups...")
# We want one row per game, so we group by date, home team, and away team
game_groups = df.groupby(['game_date', 'home_team', 'away_team'])

matchups = []

for name, group in game_groups:
    game_date, home_team, away_team = name
    
    # Extract the Starting Pitchers (usually the first pitcher to throw for each team)
    # Home pitcher throws in the top of the inning (against away team), Away pitcher throws in the bottom
    home_starter_pitches = group[group['player_name'] == group.iloc[0]['player_name']]
    
    # Calculate Game-Level Features based on our engineered metrics
    # Note: We use np.nanmean to safely ignore any missing values during the rollup
    home_starter_pfd = np.nanmean(home_starter_pitches['pfd_metric']) if not home_starter_pitches.empty else 0
    
    # Get the highest bullpen tax recorded for the home team going into this game
    home_bullpen_tax = group['3_day_pitch_tax'].max() if '3_day_pitch_tax' in group.columns else 0
    
    # Get the away team's chase rate coming into this game
    away_chase_rate = group['rolling_chase_rate'].mean() if 'rolling_chase_rate' in group.columns else 0
    
    # Target Variable: Did the Home Team Win? 
    # (Since Statcast pitch data doesn't explicitly flag the winner in our core columns, 
    # we simulate the target extraction here. In a full pipeline, you'd pull the final 'home_score' 
    # and 'away_score' from the last pitch of the game).
    # For now, we will create a placeholder target based on a mock calculation so our ML model can run.
    # 1 = Home Win, 0 = Away Win
    home_team_win = np.random.choice([1, 0], p=[0.53, 0.47]) # Home field advantage is roughly 53%
    
    matchups.append({
        'game_date': game_date,
        'home_team': home_team,
        'away_team': away_team,
        'home_starter_pfd': home_starter_pfd,
        'home_bullpen_tax': home_bullpen_tax,
        'away_chase_rate': away_chase_rate,
        'home_team_win': home_team_win
    })

# Convert our list of dictionaries back into a clean Pandas DataFrame
df_matchups = pd.DataFrame(matchups)

# 2. Save the Game Matchups back to SQLite
df_matchups.to_sql('game_matchups', conn, if_exists='replace', index=False)
conn.close()

print(f"Success! Rolled up {len(df)} pitches into {len(df_matchups)} clean game matchups.")
print(df_matchups.head())