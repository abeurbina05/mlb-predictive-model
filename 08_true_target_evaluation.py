import sqlite3
import pandas as pd
from pybaseball import statcast
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

print("Connecting to the database...")
conn = sqlite3.connect('mlb_predictive_model.db')
matchups = pd.read_sql("SELECT * FROM game_matchups", conn)

print("Fetching the missing game scores directly from the API...")
df_scores = statcast(start_dt='2025-03-27', end_dt='2025-04-03')

print("Extracting true game outcomes...")
final_scores = df_scores.groupby(['game_date', 'home_team', 'away_team'])[['home_score', 'away_score']].max().reset_index()
final_scores['true_home_win'] = (final_scores['home_score'] > final_scores['away_score']).astype(int)

# THE FIX: Force both date columns into the exact same YYYY-MM-DD format without timestamps
matchups['game_date'] = pd.to_datetime(matchups['game_date']).dt.date.astype(str)
final_scores['game_date'] = pd.to_datetime(final_scores['game_date']).dt.date.astype(str)

print("Merging true outcomes into our matchups...")
matchups = pd.merge(matchups, final_scores[['game_date', 'home_team', 'away_team', 'true_home_win']], 
                    on=['game_date', 'home_team', 'away_team'], how='inner')

if 'home_team_win' in matchups.columns:
    matchups = matchups.drop(columns=['home_team_win'])

print("Training AI on actual historical outcomes...")
features = ['home_starter_pfd', 'home_bullpen_tax', 'away_chase_rate']
matchups = matchups.dropna(subset=features + ['true_home_win'])

X = matchups[features]
y = matchups['true_home_win']

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train the model
model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
model.fit(X_train, y_train)

# Evaluate the True Edge
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print(f"\n--- REAL Model Results ---")
print(f"True Accuracy: {accuracy * 100:.2f}%")
print(f"Vegas Baseline to Beat: ~53.00%")

print("\n--- Feature Importance ---")
for feature, importance in zip(features, model.feature_importances_):
    print(f"{feature}: {importance * 100:.2f}%")

matchups.to_sql('game_matchups_production', conn, if_exists='replace', index=False)
conn.close()