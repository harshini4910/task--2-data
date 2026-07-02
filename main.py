import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns


data = {
    'CustomerID': range(1, 11),
    'Age': [25, 45, 35, 23, 52, 40, 60, 30, 27, 50],
    'AnnualIncome': [30000, 60000, 50000, 25000, 80000, 55000, 90000, 40000, 35000, 70000],
    'SpendingScore': [60, 40, 50, 70, 30, 45, 20, 55, 65, 35]
}
df = pd.DataFrame(data)


X = df[['Age', 'AnnualIncome', 'SpendingScore']]

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


inertia = []
for k in range(1, 10):
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)

plt.plot(range(1, 10), inertia, marker='o')
plt.title('Elbow Method')
plt.xlabel('Number of clusters')
plt.ylabel('Inertia')
plt.show()


kmeans = KMeans(n_clusters=3, random_state=42)
df['Cluster'] = kmeans.fit_predict(X_scaled)

print(df.groupby('Cluster').mean())


plt.figure(figsize=(8,6))
sns.scatterplot(x='AnnualIncome', y='SpendingScore', hue='Cluster', data=df, palette='Set2', s=100)
plt.title('Customer Segments')
plt.show()

