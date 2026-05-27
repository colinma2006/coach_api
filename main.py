from fastapi import FastAPI
from pydantic import BaseModel
import xgboost as xgb
import pandas as pd

app = FastAPI(title="Coach API")

# Load the brain into memory on startup
model = xgb.XGBClassifier()
model.load_model('app_coach_oracle.json')

# Define the exact JSON structure the React Native app will send
class UserState(BaseModel):
    acwr: float
    sleep_7d_avg: float
    stagnation_ratio: float
    global_weighted_delta: float

@app.post("/evaluate")
def evaluate_lifter(state: UserState):
    # Convert the incoming JSON into a 1-row Pandas DataFrame
    df = pd.DataFrame([state.model_dump()])
    
    # Get the raw probability of burnout (0.0 to 1.0)
    burnout_prob = model.predict_proba(df)[0][1]
    
    return {
        "burnout_probability": float(burnout_prob * 100),
        "deload_required": bool(burnout_prob > 0.5)
    }