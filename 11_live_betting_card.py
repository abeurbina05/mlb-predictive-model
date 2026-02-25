import sqlite3
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import warnings

# Suppress warnings to keep our terminal output clean
warnings.filterwarnings("ignore")

print("Loading the production database...")
conn = sqlite3.connect('mlb_predictive_model_full.db')
df_matchups = pd.read_sql("SELECT * FROM game_matchups_production", conn)

# 1. Wake up the AI and load its training
print("Training AI on historical edge...")
features = ['home_starter_pfd', 'home_bullpen_tax', 'away_chase_rate']
X = df_matchups[features]
y = df_matchups['true_home_win']

# We train the exact same model that gave us the 56.48% accuracy
model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
model.fit(X, y)

# 2. Build the Prediction Engine
def predict_game(home_team, away_team):
    # Filter the database to find the most recent games for these specific teams
    home_data = df_matchups[df_matchups['home_team'] == home_team]
    away_data = df_matchups[df_matchups['away_team'] == away_team]
    
    if home_data.empty or away_data.empty:
        return f"Skipping {away_team} @ {home_team}: Insufficient historical data."

    # Extract the absolute latest metrics we have on file for these teams
    latest_pfd = home_data['home_starter_pfd'].iloc[-1]
    latest_tax = home_data['home_bullpen_tax'].iloc[-1]
    latest_chase = away_data['away_chase_rate'].iloc[-1]
    
    # Format the data exactly how the AI expects to see it
    live_matchup = pd.DataFrame({
        'home_starter_pfd': [latest_pfd],
        'home_bullpen_tax': [latest_tax],
        'away_chase_rate': [latest_chase]
    })
    
    # Make the Prediction
    prediction = model.predict(live_matchup)[0]
    probabilities = model.predict_proba(live_matchup)[0] # Gets the % confidence
    
    # 1 means Home Win, 0 means Away Win
    winner = home_team if prediction == 1 else away_team
    confidence = probabilities[1] if prediction == 1 else probabilities[0]
    
    # Format a clean output string
    return f"{away_team} @ {home_team} | AI Pick: **{winner}** (Confidence: {confidence * 100:.1f}%)"

# 3. Print the Daily Betting Card
print("\n" + "="*50)
print("  LIVE BETTING CARD: AI PREDICTIONS")
print("="*50)

# Feel free to change these abbreviations to match whatever games are on today!
# Common Statcast abbreviations: NYY, BOS, LAD, SD, HOU, TEX, CHC, STL
matchups_to_predict = [
    ('NYY', 'BOS'), # Red Sox @ Yankees
    ('LAD', 'SD'),  # Padres @ Dodgers
    ('HOU', 'TEX'), # Rangers @ Astros
    ('CHC', 'STL')  # Cardinals @ Cubs
]

for home, away in matchups_to_predict:
    print(predict_game(home, away))

print("="*50)
conn.close()