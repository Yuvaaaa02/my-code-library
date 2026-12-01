# Set 8 -- Hierarchical Clustering
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import dendrogram, linkage

# Load dataset
df = pd.read_csv("Mall_Customers.csv")

# Select features
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

# Scale data
X_scaled = StandardScaler().fit_transform(X)

# Hierarchical Clustering
model = AgglomerativeClustering(n_clusters=2)
df['Cluster'] = model.fit_predict(X_scaled)

# Display records in each cluster
print("Cluster 0:")
print(df[df['Cluster'] == 0])

print("Cluster 1:")
print(df[df['Cluster'] == 1])

# Scatter plot
plt.scatter(X.iloc[:, 0], X.iloc[:, 1], c=df['Cluster'])
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.title("Hierarchical Clustering")
plt.show()

# Dendrogram
Z = linkage(X_scaled, method='ward')
dendrogram(Z)
plt.title("Dendrogram")
plt.xlabel("Customers")
plt.ylabel("Distance")
plt.show()
