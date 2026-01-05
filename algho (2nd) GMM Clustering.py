# gmm_with_metrics.py
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score
import numpy as np

df = pd.read_csv(r"C:\Users\blessed\Downloads\battery health usage\laptop_battery_health_usage.csv")
df = df.head(20)

X = df[['battery_health_percent', 'charging_cycles']].values

# To apply the GMM
gmm = GaussianMixture(n_components=3, random_state=42)
labels = gmm.fit_predict(X)
probs = gmm.predict_proba(X)
probabilities = np.max(probs, axis=1)

# for the metrics
silhouette = silhouette_score(X, labels)
bic = gmm.bic(X)
print(f"GMM Results:")
print(f"Silhouette Score: {silhouette:.3f}")
print(f"BIC Score: {bic:.1f}")
print(f"Avg Probability: {probabilities.mean():.3f}")

# for the "plot" 
plt.figure(figsize=(8, 6))
plt.scatter(X[:, 0], X[:, 1], c=labels, s=probabilities*200, alpha=0.7)
plt.title(f'GMM (Silhouette: {silhouette:.3f})')
plt.xlabel('Battery Health (%)')
plt.ylabel('Charging Cycles')
plt.show()

# Save results
df['gmm_cluster'] = labels
df['gmm_probability'] = probabilities
