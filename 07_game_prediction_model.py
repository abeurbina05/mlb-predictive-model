import sqlite3
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

print("Loading Game Matchups...")
conn = sqlite3.connect('mlb_predictive_model.db')
df = pd.read_sql("SELECT * FROM game_matchups", conn)

# 1. Define Target and Features
# We want to predict if the home team wins (1) or loses (0)
target = 'home_team_win'
features = ['home_starter_pfd', 'home_bullpen_tax', 'away_chase_rate']

# Drop any rows where we might have missing data from the rollup
df = df.dropna(subset=features + [target])

X = df[features]
y = df[target]

# 2. Train/Test Split
print("Splitting historical games into training and testing sets...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Train the Random Forest
print("Training the predictive model on game outcomes...")
model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
model.fit(X_train, y_train)

# 4. Evaluate the Edge
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print(f"\n--- Model Results ---")
print(f"Overall Accuracy: {accuracy * 100:.2f}%")
print(f"Baseline to Beat: ~53.00% (Standard Home Win Rate)")

print("\n--- Classification Report ---")
print(classification_report(y_test, predictions))

print("\n--- Feature Importance ---")
importances = model.feature_importances_
for feature, importance in zip(features, importances):
    print(f"{feature}: {importance * 100:.2f}%")

conn.close()