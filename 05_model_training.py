import sqlite3
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

print("Loading engineered data...")
conn = sqlite3.connect('mlb_predictive_model.db')
df = pd.read_sql("SELECT * FROM pitch_data_with_features", conn)

# 1. Define our Target Variable (What are we predicting?)
# For this first run, let's predict if the batter is going to swing and miss (whiff)
# A 'whiff' is highly correlated with pitcher dominance.
df['is_whiff'] = (df['description'] == 'swinging_strike').astype(int)

# 2. Select our Features (The tools the AI uses to guess)
# We use our custom features plus some raw metrics
features = ['release_speed', 'release_spin_rate', 'pfd_metric', 'rolling_chase_rate']
X = df[features].fillna(0) # Fill any missing data with 0 so the model doesn't crash
y = df['is_whiff']

# 3. Split the Data (Training vs. Testing)
# We train on 80% of the data, and hide 20% to test it like a final exam
print("Splitting data into training and testing sets...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Initialize and Train the AI Model
print("Training the Random Forest model... (this might take a few seconds)")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 5. The Moment of Truth: Test the Model
print("Evaluating model performance...")
predictions = model.predict(X_test)

# Calculate Accuracy
accuracy = accuracy_score(y_test, predictions)
print(f"\n--- Model Results ---")
print(f"Overall Accuracy: {accuracy * 100:.2f}%")

# Let's see which features the AI relied on the most
importances = model.feature_importances_
print("\n--- Feature Importance ---")
for feature, importance in zip(features, importances):
    print(f"{feature}: {importance * 100:.2f}%")

conn.close()
print(classification_report(y_test, predictions))