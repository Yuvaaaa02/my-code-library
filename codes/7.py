# Set 7 -- K-Means Clustering (K = 2)
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Load dataset
df = pd.read_csv("Mall_Customers.csv")

# Select features
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

# K-Means clustering
kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(X)

# Display records in each cluster
print("Cluster 0:")
print(df[df['Cluster'] == 0])

print("Cluster 1:")
print(df[df['Cluster'] == 1])

# Scatter plot
plt.scatter(X.iloc[:, 0], X.iloc[:, 1], c=df['Cluster'])
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.title("K-Means Clustering (K=2)")
plt.show()
