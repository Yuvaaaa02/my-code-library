# Set 1 -- Load Dataset, Gender Distribution and Performance Metrics

# A) Load dataset and display first 5 records
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("dataset.csv")
print(df.head())

# B) Gender distribution and gender across department
print("Gender Distribution:")
print(df['Gender'].value_counts())

sns.countplot(x='Gender', data=df)
plt.title("Gender Distribution")
plt.show()

print("Gender across Departments:")
print(pd.crosstab(df['Department'], df['Gender']))

sns.countplot(x='Department', hue='Gender', data=df)
plt.title("Gender Across Departments")
plt.xticks(rotation=45)
plt.show()

# C) Classification performance metrics (example)
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

y_true = [1, 1, 0, 0, 1]
y_pred = [1, 0, 0, 0, 1]

print("Accuracy:", accuracy_score(y_true, y_pred))
print("Precision:", precision_score(y_true, y_pred))
print("Recall:", recall_score(y_true, y_pred))
print("F1 Score:", f1_score(y_true, y_pred))
