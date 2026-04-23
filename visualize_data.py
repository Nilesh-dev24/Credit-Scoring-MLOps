import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load data
df = pd.read_csv('data/application_train.csv')

# Create a plot for the TARGET column
plt.figure(figsize=(8, 6))
sns.countplot(x='TARGET', data=df)
plt.title('Distribution of Loan Repayment (0 = Repaid, 1 = Defaulted)')
plt.show()