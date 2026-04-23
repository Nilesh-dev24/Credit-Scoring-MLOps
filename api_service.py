from fastapi import FastAPI
import joblib
import pandas as pd
import numpy as np
from pydantic import BaseModel

# 1. Load the model
model = joblib.load('credit_model.pkl')

# Get the list of columns the model expects
# This ensures we match the training data exactly
model_columns = model.feature_names_in_

app = FastAPI()

class LoanApplication(BaseModel):
    AMT_INCOME_TOTAL: float
    AMT_CREDIT: float
    AMT_ANNUITY: float
    DAYS_BIRTH: int
    DAYS_EMPLOYED: int

@app.post("/predict")
def predict(app_data: LoanApplication):
    # Create a dictionary with ALL columns initialized to 0
    full_data = {col: 0 for col in model_columns}
    
    # Update only the 5 columns we are providing
    user_input = app_data.dict()
    for key, value in user_input.items():
        if key in full_data:
            full_data[key] = value
            
    # Convert to DataFrame
    input_df = pd.DataFrame([full_data])
    
    # Predict
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]
    
    result = "REJECTED" if prediction == 1 else "APPROVED"
    
    return {
        "status": result,
        "default_probability": f"{round(float(probability) * 100, 2)}%",
        "message": f"The system has {result} the application."
    }