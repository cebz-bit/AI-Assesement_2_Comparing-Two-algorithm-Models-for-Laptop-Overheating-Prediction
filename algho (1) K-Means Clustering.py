# kmeans_with_metrics.py
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

df = pd.read_csv(r"C:\Users\blessed\Downloads\battery health usage\laptop_battery_health_usage.csv")
df = df.head(20)

X = df[['battery_health_percent', 'charging_cycles']].values

#To apply the K-Means
kmeans = KMeans(n_clusters=3, random_state=42)
labels = kmeans.fit_predict(X)

# For the Calculation metrics
silhouette = silhouette_score(X, labels)
print(f"K-Means Results:")
print(f"Silhouette Score: {silhouette:.3f}")
print(f"WCSS: {kmeans.inertia_:.1f}")

# The plot
plt.figure(figsize=(8, 6))
plt.scatter(X[:, 0], X[:, 1], c=labels, s=100, alpha=0.7)
plt.title(f'K-Means (Silhouette: {silhouette:.3f})')
plt.xlabel('Battery Health (%)')
plt.ylabel('Charging Cycles')
plt.show()

# For the results
df['kmeans_cluster'] = labels
