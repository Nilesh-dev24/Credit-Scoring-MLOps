import pandas as pd

# 1. Load the dataset
print("Loading data...")
df = pd.read_csv('data/application_train.csv')

# 2. See the first 5 rows
print("\n--- FIRST 5 ROWS ---")
print(df.head())

# 3. See the column names and data types
print("\n--- DATA INFO ---")
df.info()

# 4. Check for missing values
print("\n--- MISSING VALUES (Top 10) ---")
print(df.isnull().sum().sort_values(ascending=False).head(10))