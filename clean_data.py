import pandas as pd

# Load data
print("Loading data...")
df = pd.read_csv('data/application_train.csv')

# 1. Identify columns with > 50% missing data
threshold = 0.5 * len(df)
cols_to_drop = df.columns[df.isnull().sum() > threshold]
df_cleaned = df.drop(columns=cols_to_drop)

# 2. For remaining missing values, fill with 'unknown' or the median
# Fill text columns with 'Unknown'
text_cols = df_cleaned.select_dtypes(include=['object']).columns
df_cleaned[text_cols] = df_cleaned[text_cols].fillna('Unknown')

# Fill number columns with the median
num_cols = df_cleaned.select_dtypes(include=['number']).columns
df_cleaned[num_cols] = df_cleaned[num_cols].fillna(df_cleaned[num_cols].median())

# 3. Simple Encoding: Convert text to numbers
df_cleaned = pd.get_dummies(df_cleaned)

print(f"Original columns: {df.shape[1]}")
print(f"Columns after dropping high-nulls: {df_cleaned.shape[1]}")

# Save the cleaned data for the next step
df_cleaned.to_csv('data/cleaned_data.csv', index=False)
print("Cleaned data saved to data/cleaned_data.csv")