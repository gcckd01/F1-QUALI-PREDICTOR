import fastf1
import pandas as pd
import pickle

# Setup
fastf1.Cache.enable_cache('cache')

def predict_next_quali(year, gp_name):
    # 1. Load the trained model
    try:
        with open('f1_model.pkl', 'rb') as f:
            model = pickle.load(f)
    except FileNotFoundError:
        print("Error: Model not found. Run 'builder.py' first!")
        return

    print(f"\n--- Gathering Data for {year} {gp_name} ---")
    print("Fetching Practice Session 3 data...")
    
    try:
        # Load FP3 (The 'Next' Race data)
        session = fastf1.get_session(year, gp_name, 'FP3')
        session.load(telemetry=False, weather=False, messages=False)
        
        # Prepare the input data exactly like training
        laps = session.laps.pick_quicklaps()
        best_laps = laps.groupby('Driver')['LapTime'].min().reset_index()
        
        # Calculate Delta to Leader
        pole_time = best_laps['LapTime'].min()
        best_laps['FP3_Delta'] = (best_laps['LapTime'] - pole_time).dt.total_seconds()
        
        # Add Team Info
        team_map = session.laps[['Driver', 'Team']].drop_duplicates().set_index('Driver')
        best_laps = best_laps.join(team_map, on='Driver')
        
        top_teams = ['Red Bull Racing', 'Ferrari', 'McLaren', 'Mercedes']
        best_laps['Is_Top_Team'] = best_laps['Team'].apply(lambda x: 1 if x in top_teams else 0)
        
        # 2. Predict
        X_input = best_laps[['FP3_Delta', 'Is_Top_Team']]
        best_laps['Predicted_Pos_Score'] = model.predict(X_input)
        
        # 3. Sort by Prediction (Lowest score = P1)
        final_grid = best_laps.sort_values('Predicted_Pos_Score').reset_index(drop=True)
        final_grid.index += 1 # Start at P1, not P0
        
        print(f"\n🔮 PREDICTED QUALIFYING ORDER FOR {gp_name.upper()} 🔮")
        print("="*60)
        print(f"{'Pos':<5} {'Driver':<10} {'Team':<20} {'FP3 Gap':<10}")
        print("-" * 60)
        
        for pos, row in final_grid.head(10).iterrows():
            gap_str = f"+{row['FP3_Delta']:.3f}s"
            print(f"P{pos:<4} {row['Driver']:<10} {row['Team']:<20} {gap_str:<10}")
            
        print("="*60)
        print(f"Winner Prediction: {final_grid.iloc[0]['Driver']} ({final_grid.iloc[0]['Team']})")

    except Exception as e:
        print(f"Could not predict: {e}")
        print("Note: Ensure the race name is correct and FP3 has actually happened!")

# --- USER INPUT HERE ---
# Change these values to test different races!
# Try: 'Singapore', 'Monza', 'Silverstone'
TARGET_YEAR = 2024
TARGET_RACE = 'Monza' 

if __name__ == "__main__":
    predict_next_quali(TARGET_YEAR, TARGET_RACE)