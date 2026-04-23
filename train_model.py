import pandas as pd
import mlflow
import mlflow.sklearn
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

def train_and_log():
    # 1. Load the cleaned data
    print("--- Step 1: Loading Cleaned Data ---")
    try:
        df = pd.read_csv('data/cleaned_data.csv')
    except FileNotFoundError:
        print("Error: cleaned_data.csv not found. Please run clean_data.py first!")
        return

    # 2. Separate features and target
    # We drop TARGET (what we predict) and SK_ID_CURR (just an ID number)
    X = df.drop(columns=['TARGET', 'SK_ID_CURR'])
    y = df['TARGET']

    # 3. Split into Training and Testing sets (80/20 split)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 4. Set the MLflow Experiment
    mlflow.set_experiment("Credit_Scoring_Project")

    with mlflow.start_run():
        print("--- Step 2: Training Random Forest Model ---")
        
        # Hyperparameters
        n_est = 100
        m_depth = 10
        
        # Initialize model with class_weight='balanced' to handle the imbalance we saw in the graph
        model = RandomForestClassifier(
            n_estimators=n_est, 
            max_depth=m_depth, 
            class_weight='balanced', 
            n_jobs=-1, 
            random_state=42
        )
        
        model.fit(X_train, y_train)

        # 5. Evaluate
        print("--- Step 3: Evaluating Performance ---")
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred)
        
        print(f"Accuracy: {acc:.2f}")
        print("\nFull Classification Report:")
        print(report)

        # 6. Log everything to MLflow
        print("--- Step 4: Logging to MLflow ---")
        mlflow.log_param("n_estimators", n_est)
        mlflow.log_param("max_depth", m_depth)
        mlflow.log_metric("accuracy", acc)
        
        # This saves the model inside MLflow
        mlflow.sklearn.log_model(model, "random_forest_model")

        # 7. Also save the model locally for our FastAPI app
        joblib.dump(model, 'credit_model.pkl')
        print("Model saved locally as 'credit_model.pkl'")

    print("\nTraining Complete! Run 'mlflow ui' to see the dashboard.")

if __name__ == "__main__":
    train_and_log()