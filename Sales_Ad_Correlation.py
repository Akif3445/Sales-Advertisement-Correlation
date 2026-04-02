"""
Sales & Advertisement Correlation Analysis

In this project, we employ K-Means clustering to analyze the correlation between sales and advertisements (radio, TV, newspapers).
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler



df = pd.read_csv('advertising_sales.csv')
df.head()


df.describe()




sns.pairplot(df)
plt.show()



#K-Means Clustering
#We want to find natural clusters in the Advertising spending and see how they relate to Sales.



features = df[['TV', 'Radio', 'Newspaper']]

# Scale the data before clustering
scaler = StandardScaler()
features_scaled = scaler.fit_transform(features)


# Elbow Method to find optimal K
inertias = []
K_range = range(1, 10)
for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(features_scaled)
    inertias.append(kmeans.inertia_)

plt.plot(K_range, inertias, marker='o')
plt.title('Elbow Method for Optimal K')
plt.xlabel('Number of clusters')
plt.ylabel('Inertia')
plt.show()



optimal_k = 3
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(features_scaled)



#Correlation Analysis


cluster_means = df.groupby('Cluster').mean()
display(cluster_means)


# Visaulize the clusters based on TV budget vs Sales
plt.figure(figsize=(8,5))
sns.scatterplot(data=df, x='TV', y='Sales', hue='Cluster', palette='viridis', s=100)
plt.title('Sales vs TV Ad Spend grouped by K-Means Clusters')
plt.show()




