import fastf1
import pandas as pd
import numpy as np
import pickle
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split

# Setup Cache
fastf1.Cache.enable_cache('cache')

def get_race_data(year, gp):
    """
    Fetches FP3 and Quali data, calculating 'Gap to Leader' instead of raw time.
    """
    try:
        print(f"Processing {year} {gp}...")
        
        # Load Sessions
        fp3 = fastf1.get_session(year, gp, 'FP3')
        fp3.load(telemetry=False, weather=False, messages=False) # Speed up loading
        
        quali = fastf1.get_session(year, gp, 'Q')
        quali.load(telemetry=False, weather=False, messages=False)
        
        # 1. Process FP3 (The Features)
        # We focus on the FASTEST lap per driver
        fp3_laps = fp3.laps.pick_quicklaps()
        fp3_best = fp3_laps.groupby('Driver')['LapTime'].min().reset_index()
        
        if fp3_best.empty: return None

        # Calculate Gap to FP3 Leader (Critical Normalization)
        fp3_pole_time = fp3_best['LapTime'].min()
        fp3_best['FP3_Delta'] = (fp3_best['LapTime'] - fp3_pole_time).dt.total_seconds()
        
        # Add Team info
        team_map = fp3.laps[['Driver', 'Team']].drop_duplicates().set_index('Driver')
        fp3_best = fp3_best.join(team_map, on='Driver')

        # 2. Process Qualifying (The Target)
        quali_laps = quali.laps.pick_quicklaps()
        quali_results = quali_results = quali.results[['Abbreviation', 'Position']].copy()
        quali_results.rename(columns={'Abbreviation': 'Driver', 'Position': 'Quali_Pos'}, inplace=True)
        
        # 3. Merge
        merged = pd.merge(fp3_best, quali_results, on='Driver')
        
        # Feature: Is it a Top Team? (Simple weighting)
        top_teams = ['Red Bull Racing', 'Ferrari', 'McLaren', 'Mercedes']
        merged['Is_Top_Team'] = merged['Team'].apply(lambda x: 1 if x in top_teams else 0)
        
        return merged[['Driver', 'FP3_Delta', 'Is_Top_Team', 'Quali_Pos']]

    except Exception as e:
        print(f"Skipping {gp}: {e}")
        return None

# --- Training Data Collection ---
# We use a mix of 2023 and 2024 races to teach the model
races = [
    (2023, 'Bahrain'), (2023, 'Saudi Arabia'), (2023, 'Australia'), (2023, 'Monaco'),
    (2023, 'Spain'), (2023, 'Canada'), (2023, 'Austria'), (2023, 'Britain'),
    (2024, 'Bahrain'), (2024, 'Saudi Arabia'), (2024, 'Australia'), (2024, 'Japan')
]

train_data = pd.DataFrame()

for year, gp in races:
    df = get_race_data(year, gp)
    if df is not None:
        train_data = pd.concat([train_data, df])

# --- Model Training ---
# We want to predict 'Quali_Pos' (Lower is better)
X = train_data[['FP3_Delta', 'Is_Top_Team']]
y = train_data['Quali_Pos']

# Use Gradient Boosting (Good for ranking)
model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3)
model.fit(X, y)

# Save the model
with open('f1_model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("\nModel trained and saved as 'f1_model.pkl'")
print("Feature Importance:")
print(f"FP3 Pace (Delta): {model.feature_importances_[0]:.2f}")
print(f"Car Strength (Top Team): {model.feature_importances_[1]:.2f}")