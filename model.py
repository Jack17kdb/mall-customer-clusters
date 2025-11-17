import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

csv = "https://raw.githubusercontent.com/SteffiPeTaffy/machineLearningAZ/master/Machine%20Learning%20A-Z%20Template%20Folder/Part%204%20-%20Clustering/Section%2025%20-%20Hierarchical%20Clustering/Mall_Customers.csv"
df = pd.read_csv(csv).dropna()
print(df.head(), "\n")

x = df.drop(['CustomerID', 'Age', 'Genre'], axis=1)

scaler = StandardScaler()
x_scaled = scaler.fit_transform(x)

inertia = []

for k in range(1, 11):
	kmeans = KMeans(n_clusters=k, random_state=42)
	kmeans.fit(x_scaled)
	inertia.append(kmeans.inertia_)

plt.figure(figsize=(10, 6))
plt.plot(range(1, 11), inertia, 'bo-')
plt.title("Elbow method")
plt.xlabel("No of Clusters")
plt.ylabel("Inertia")
plt.grid()
plt.show()

kmeans = KMeans(n_clusters=3, random_state=42)
df['Cluster'] = kmeans.fit_predict(x_scaled)

plt.figure(figsize=(10, 8))
sns.scatterplot(data=df, x='Annual Income (k$)', y='Spending Score (1-100)', hue='Cluster', palette='deep', s=100, alpha=0.8)
plt.title('Customer Segments - K-Means (k=5)', fontsize=16)
plt.legend(title='Cluster')
plt.show()
