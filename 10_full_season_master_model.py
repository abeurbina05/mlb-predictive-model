import sqlite3
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

print("Loading 727k+ pitches into memory... (This takes a few seconds)")
conn = sqlite3.connect('mlb_predictive_model_full.db')
df = pd.read_sql("SELECT * FROM pitch_data", conn)

# 1. Feature: Pitcher Fatigue Decay (PFD)
print("Calculating Pitcher Fatigue Decay...")
df = df.sort_values(by=['game_date', 'home_team', 'player_name']).reset_index(drop=True)
df['pitch_count'] = df.groupby(['game_date', 'player_name']).cumcount() + 1

baseline = df[df['pitch_count'] <= 15].groupby(['game_date', 'player_name'])['release_speed'].mean().reset_index(name='baseline_speed')
df = pd.merge(df, baseline, on=['game_date', 'player_name'], how='left')

# Calculating the rolling average on 727k rows takes some serious CPU power
df['rolling_speed'] = df.groupby(['game_date', 'player_name'])['release_speed'].transform(lambda x: x.rolling(window=5, min_periods=1).mean())
df['pfd_metric'] = (df['rolling_speed'] - df['baseline_speed']) / df['baseline_speed']

# 2. Feature: Bullpen Tax Index
print("Calculating Bullpen Tax Index...")
df['game_date_dt'] = pd.to_datetime(df['game_date'])
daily_workload = df.groupby(['game_date_dt', 'home_team']).size().reset_index(name='total_pitches').rename(columns={'home_team': 'team'})
daily_workload = daily_workload.sort_values(by=['team', 'game_date_dt'])
daily_workload['3_day_pitch_tax'] = daily_workload.groupby('team')['total_pitches'].transform(lambda x: x.rolling(window=3, min_periods=1).sum())

df = pd.merge(df, daily_workload[['game_date_dt', 'team', '3_day_pitch_tax']], left_on=['game_date_dt', 'home_team'], right_on=['game_date_dt', 'team'], how='left')

# 3. Feature: Rolling Chase Rate
print("Calculating Rolling Chase Rate...")
df['out_of_zone'] = np.where((df['plate_x'] < -0.83) | (df['plate_x'] > 0.83) | (df['plate_z'] < 1.5) | (df['plate_z'] > 3.5), 1, 0)
df['swung'] = np.where(df['description'].isin(['hit_into_play', 'swinging_strike', 'foul', 'swinging_strike_blocked']), 1, 0)
df['chase'] = np.where((df['out_of_zone'] == 1) & (df['swung'] == 1), 1, 0)

df = df.sort_values(by=['away_team', 'game_date_dt']).reset_index(drop=True)
df['team_rolling_chases'] = df.groupby('away_team')['chase'].transform(lambda x: x.rolling(window=30, min_periods=1).sum())
df['team_rolling_ooz'] = df.groupby('away_team')['out_of_zone'].transform(lambda x: x.rolling(window=30, min_periods=1).sum())
df['rolling_chase_rate'] = (df['team_rolling_chases'] / df['team_rolling_ooz']).fillna(0)

# 4. Rollup Game Matchups
print("Squashing 727k pitches into Game Matchups...")
game_groups = df.groupby(['game_date', 'home_team', 'away_team'])
matchups = []

for name, group in game_groups:
    game_date, home_team, away_team = name
    first_pitcher = group.iloc[0]['player_name']
    home_starter_pitches = group[group['player_name'] == first_pitcher]
    
    pfd = np.nanmean(home_starter_pitches['pfd_metric']) if not home_starter_pitches.empty else 0
    tax = group['3_day_pitch_tax'].max() if '3_day_pitch_tax' in group.columns else 0
    chase = group['rolling_chase_rate'].mean() if 'rolling_chase_rate' in group.columns else 0
    
    home_score = group['home_score'].max()
    away_score = group['away_score'].max()
    true_win = 1 if home_score > away_score else 0
    
    matchups.append({
        'game_date': game_date, 'home_team': home_team, 'away_team': away_team,
        'home_starter_pfd': pfd, 'home_bullpen_tax': tax, 'away_chase_rate': chase,
        'true_home_win': true_win
    })

df_matchups = pd.DataFrame(matchups)

# 5. Train Model on the Full Season
print("Training AI on the entire 2025 MLB Season...")
features = ['home_starter_pfd', 'home_bullpen_tax', 'away_chase_rate']
df_matchups = df_matchups.dropna(subset=features + ['true_home_win'])

X = df_matchups[features]
y = df_matchups['true_home_win']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
model.fit(X_train, y_train)

accuracy = accuracy_score(y_test, model.predict(X_test))

print(f"\n--- FULL SEASON BACKTEST RESULTS ---")
print(f"Total Games Analyzed: {len(df_matchups)}")
print(f"True Edge Accuracy: {accuracy * 100:.2f}%")
print(f"Vegas Break-Even: ~52.38%")

print("\n--- Feature Importance ---")
for feature, importance in zip(features, model.feature_importances_):
    print(f"{feature}: {importance * 100:.2f}%")

# Save the finalized, production-ready table
df_matchups.to_sql('game_matchups_production', conn, if_exists='replace', index=False)
conn.close()
print("\nPipeline Complete. Model is locked and loaded.")