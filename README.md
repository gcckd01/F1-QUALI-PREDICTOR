Markdown

# 🏎️ F1 Qualifying Pace Predictor

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Library](https://img.shields.io/badge/Library-FastF1-orange)
![ML](https://img.shields.io/badge/Model-GradientBoosting-green)

A Machine Learning pipeline that predicts Formula 1 Qualifying results based on Practice Session 3 (FP3) telemetry data. Unlike simple lap-time comparisons, this model normalizes track evolution and analyzes "Gap to Leader" to generate a predicted starting grid.

## 🎯 Project Goal
To demonstrate that raw telemetry (Speed, Throttle, Braking) from practice sessions contains hidden signals that correlate strongly with Qualifying performance, even when fuel loads and track conditions vary.

## 🛠️ Technical Architecture

### 1. Data Engineering (ETL)
* **Source:** [FastF1 API](https://github.com/theOehrly/Fast-F1) for granular telemetry (200Hz sample rate).
* **Normalization:** Instead of using raw lap times (which vary by track), the model calculates the **"Delta to Leader"** (percentage gap to the fastest FP3 time).
* **Feature Engineering:**
    * **Telemetry Aggregation:** Summarizes driver inputs (Max Speed, Avg Throttle).
    * **Contextual Features:** Adds "Top Team" weighting to account for constructor performance ceilings.

### 2. Machine Learning Model
* **Algorithm:** Gradient Boosting Regressor (Scikit-Learn).
* **Strategy:** Learning-to-Rank approach. The model predicts a "Performance Score" based on practice deltas, which is then sorted to produce the final grid order.
* **Training Data:** Historical race weekends from 2023-2024.

## 🚀 Installation & Usage

### Prerequisites
* Python 3.8+
* VS Code (Recommended)

### Setup
1. Clone the repository:
   ```bash
   git clone [https://github.com/YOUR_USERNAME/F1_Quali_Predictor.git](https://github.com/YOUR_USERNAME/F1_Quali_Predictor.git)
   cd F1_Quali_Predictor
Install dependencies:

Bash

pip install -r requirements.txt
Train the Model: Fetches historical data and trains the predictor.

Bash

python builder.py
Output: Saves trained model to f1_model.pkl

Predict a Race: Edit the TARGET_RACE variable in predictor.py and run:

Bash

python predictor.py
📊 Example Output
Prediction for 2024 Monza GP:

Plaintext

🔮 PREDICTED QUALIFYING ORDER FOR MONZA 🔮
============================================================
Pos   Driver     Team                 FP3 Gap   
------------------------------------------------------------
P1    HAM        Mercedes             +0.091s   
P2    RUS        Mercedes             +0.000s   
P3    LEC        Ferrari              +0.109s   
P4    PIA        McLaren              +0.135s   
P5    NOR        McLaren              +0.145s   
...
🔮 Future Improvements
Sector Analysis: Breaking down performance by track sectors (Cornering vs. Straight line speed).

Tire Compound Normalization: Adjusting lap times based on Soft vs. Medium tire usage in practice.

Weather Integration: Using API weather data to account for track temperature changes.

📝 License
This project is for educational purposes using open public data.


***

### 4. How to Upload to GitHub (Terminal Commands)

Once those three files are saved, open your terminal in VS Code and run these commands one by one:

```bash
# 1. Initialize Git in your folder
git init

# 2. Add all your files (The .gitignore will handle the exclusions)
git add .

# 3. Commit your changes
git commit -m "Initial commit: F1 Predictor with ML pipeline"

# 4. Connect to GitHub (Replace URL with your actual repo link)
# Go to GitHub.com -> New Repository -> Copy the HTTPS link
git remote add origin https://github.com/YOUR_USERNAME/REPO_NAME.git

# 5. Push your code
git branch -M main
git push -u origin main
