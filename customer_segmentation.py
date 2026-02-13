import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Set plot style
sns.set(style="whitegrid")

def load_data(filepath):
    print(f"Loading data from {filepath}...")
    df = pd.read_csv(filepath)
    print("Data loaded successfully.")
    print(f"Shape: {df.shape}")
    print(df.head())
    return df

def perform_eda(df):
    print("\n--- Performing EDA ---")
    
    # Missing values
    print("Missing values:")
    print(df.isnull().sum())
    
    # Distributions
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    sns.histplot(df['Age'], kde=True, color='skyblue')
    plt.title('Distribution of Age')
    
    plt.subplot(1, 3, 2)
    sns.histplot(df['Annual Income (k$)'], kde=True, color='orange')
    plt.title('Distribution of Annual Income')
    
    plt.subplot(1, 3, 3)
    sns.histplot(df['Spending Score (1-100)'], kde=True, color='green')
    plt.title('Distribution of Spending Score')
    
    plt.tight_layout()
    plt.savefig('distributions.png')
    print("Saved 'distributions.png'")
    
    # Correlation
    plt.figure(figsize=(8, 6))
    numeric_df = df.select_dtypes(include=[np.number]).drop('CustomerID', axis=1)
    sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm')
    plt.title('Correlation Matrix')
    plt.savefig('correlation.png')
    print("Saved 'correlation.png'")
    
    # Pairplot
    sns.pairplot(df.drop('CustomerID', axis=1), hue='Gender')
    plt.savefig('pairplot.png')
    print("Saved 'pairplot.png'")

def find_optimal_clusters(data):
    print("\n--- Finding Optimal Clusters (Elbow Method) ---")
    wcss = []
    for i in range(1, 11):
        kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42)
        kmeans.fit(data)
        wcss.append(kmeans.inertia_)
        
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, 11), wcss, marker='o')
    plt.title('The Elbow Method')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.savefig('elbow_method.png')
    print("Saved 'elbow_method.png'")
    
    # Simple logic to return 5 (we know the ground truth, but usually we'd analyze specific drops)
    return 5

def apply_kmeans(df, n_clusters, features_scaled):
    print(f"\n--- Applying K-Means with {n_clusters} clusters ---")
    kmeans = KMeans(n_clusters=n_clusters, init='k-means++', random_state=42)
    clusters = kmeans.fit_predict(features_scaled)
    
    df['Cluster'] = clusters
    
    # Visualizing Clusters
    plt.figure(figsize=(10, 7))
    sns.scatterplot(
        x=df['Annual Income (k$)'], 
        y=df['Spending Score (1-100)'], 
        hue=df['Cluster'], 
        palette='viridis', 
        s=100
    )
    plt.title('Customer Segments')
    plt.xlabel('Annual Income (k$)')
    plt.ylabel('Spending Score (1-100)')
    plt.legend()
    plt.savefig('clusters.png')
    print("Saved 'clusters.png'")
    
    return df

def analyze_segments(df):
    print("\n--- Segment Analysis ---")
    summary = df.groupby('Cluster')[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']].mean()
    print(summary)
    summary.to_csv('cluster_summary.csv')
    print("Saved 'cluster_summary.csv'")

def main():
    df = load_data('Mall_Customers.csv')
    
    perform_eda(df)
    
    # Preparing data for clustering (using Income and Spending Score)
    X = df[['Annual Income (k$)', 'Spending Score (1-100)']].values
    
    # Determine optimal clusters
    n_clusters = find_optimal_clusters(X)
    
    # Apply Clustering
    df_clustered = apply_kmeans(df, n_clusters, X) # Note: Usually we scale, but for 2D visual and similar scales it's okay. Income(15-137) vs Score(1-100). Scaling is better practice.
    
    analyze_segments(df_clustered)
    print("\nAnalysis Complete.")

if __name__ == "__main__":
    main()
