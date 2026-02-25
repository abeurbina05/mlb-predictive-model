import sqlite3
import pandas as pd

print("Loading data to calculate Bullpen Tax Index...")
conn = sqlite3.connect('mlb_predictive_model.db')
df = pd.read_sql("SELECT * FROM pitch_data_with_features", conn)

# 1. Prepare the dates and pitching team
df['game_date'] = pd.to_datetime(df['game_date'])
# Assuming the pitcher belongs to the defensive team (if it's the top of the inning, pitching team is home, etc.)
# For simplicity in this Statcast pull, we'll map the pitcher to their team based on the matchup.
# Statcast provides an 'inning_topbot' column usually, but since we didn't pull it, 
# we'll approximate team workload by summing total pitches thrown in the game per team.

print("Calculating daily pitching workload...")
# Count total pitches thrown by a team in a single game
# We group by game_date and home/away team to get pitch counts
daily_workload = df.groupby(['game_date', 'home_team']).size().reset_index(name='total_pitches')
daily_workload = daily_workload.rename(columns={'home_team': 'team'})

# 2. Calculate the 3-Day Rolling Tax Index
print("Calculating 3-Day Rolling Tax Index...")
# Sort chronologically
daily_workload = daily_workload.sort_values(by=['team', 'game_date'])

# Create a rolling 3-game sum of pitches thrown by the team
daily_workload['3_day_pitch_tax'] = daily_workload.groupby('team')['total_pitches'].transform(
    lambda x: x.rolling(window=3, min_periods=1).sum()
)

# Merge this tax index back into the main dataset based on the team playing
# (This maps the fatigue level of the home team for now)
df = pd.merge(df, daily_workload[['game_date', 'team', '3_day_pitch_tax']], 
              left_on=['game_date', 'home_team'], 
              right_on=['game_date', 'team'], 
              how='left')

# Drop the redundant 'team' column
df = df.drop(columns=['team'])

# 3. Save the updated dataset
df.to_sql('pitch_data_with_features', conn, if_exists='replace', index=False)
conn.close()

print("Success! Bullpen Tax Index added to the database.")