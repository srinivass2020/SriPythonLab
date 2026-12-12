import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import warnings

# Suppress warnings and set visualization style
warnings.filterwarnings('ignore')
sns.set_theme(style="whitegrid")

def main():
    # =========================================================================
    # TASK 1: Initial data inspection and data cleaning
    # - Examine the data initially to identify duplicates, missing values,
    #   irrelevant entries, or outliers.
    # - Check for any instances of erroneous entries and rectify them as needed.
    # - Refine the data for further processing based on your findings.
    # =========================================================================
    print("--- TASK 1: Data Inspection & Cleaning ---")

    # Load data
    try:
        df = pd.read_csv(r'D:\Workspace\Python\SriPythonWorkshop\Simplilearn\resources\rolling_stones_spotify.csv')
    except FileNotFoundError:
        print("Error: Dataset not found.")
        return

    print(f"Initial Data Shape: {df.shape}")
    print("Missing Values:\n", df.isnull().sum().loc[lambda x: x > 0])
    print("Duplicate Rows:", df.duplicated().sum())

    # Rectify and refine data
    # Drop the irrelevant 'Unnamed: 0' index column if it exists
    if 'Unnamed: 0' in df.columns:
        df = df.drop(columns=['Unnamed: 0'])

    # Drop duplicates and rows with missing values
    df = df.drop_duplicates().dropna()
    print(f"Refined Data Shape: {df.shape}\n")


    # =========================================================================
    # TASK 2: Perform exploratory data analysis and feature engineering
    # =========================================================================
    print("--- TASK 2: Feature Engineering ---")

    # Feature Engineering: Extracting the release year from the release date
    df['release_year'] = pd.to_datetime(df['release_date']).dt.year
    print("Engineered 'release_year' from 'release_date'.\n")


    # =========================================================================
    # TASK 3: Utilize suitable visualizations to identify the two albums that
    # should be recommended to anyone based on the number of popular songs
    # in each album
    # =========================================================================
    print("--- TASK 3: Album Recommendations ---")

    # Define "Popular" as being in the top 25% (75th percentile) of popularity
    popular_threshold = df['popularity'].quantile(0.75)
    popular_songs = df[df['popularity'] > popular_threshold]

    # Count popular songs per album
    album_pop_counts = popular_songs.groupby('album')['name'].count().sort_values(ascending=False)

    print("Top 2 Albums to Recommend:")
    print(album_pop_counts.head(2).to_string(), "\n")

    # Visualization for Task 3
    plt.figure(figsize=(10, 5))
    sns.barplot(x=album_pop_counts.head(5).values, y=album_pop_counts.head(5).index, palette='viridis')
    plt.title('Top 5 Albums by Number of Popular Songs', fontsize=14)
    plt.xlabel('Number of Popular Songs')
    plt.ylabel('Album Name')
    plt.tight_layout()
    plt.show()


    # =========================================================================
    # TASK 4: Examine the relationship between a song's popularity and various
    # factors, exploring how this correlation has evolved
    # =========================================================================
    print("--- TASK 4: Popularity Correlations ---")

    # Select only numeric columns for correlation
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    corr = df[numeric_cols].corr()

    print("Correlation with Popularity:")
    print(corr['popularity'].sort_values(ascending=False).drop('popularity').to_string(), "\n")

    # Visualization for Task 4
    plt.figure(figsize=(12, 8))
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
    plt.title('Feature Correlation Heatmap (Including Popularity)', fontsize=16)
    plt.tight_layout()
    plt.show()


    # =========================================================================
    # TASK 5: Provide insights on the significance of dimensionality reduction
    # techniques. Share your ideas and elucidate your observations.
    # =========================================================================
    print("--- TASK 5: Dimensionality Reduction (PCA) ---")

    # Selecting the audio features for reduction
    audio_features = ['acousticness', 'danceability', 'energy', 'instrumentalness',
                      'liveness', 'loudness', 'speechiness', 'tempo', 'valence', 'duration_ms']

    X = df[audio_features]

    # Standardize features before applying PCA
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Apply PCA to retain 95% of the variance
    pca = PCA(n_components=0.95)
    X_pca = pca.fit_transform(X_scaled)

    print("INSIGHTS ON DIMENSIONALITY REDUCTION:")
    print(f"1. Original number of audio features: {X_scaled.shape[1]}")
    print(f"2. Reduced number of principal components: {X_pca.shape[1]}")
    print("3. Observation: Because musical features naturally correlate (e.g., energy and loudness), "
          "PCA successfully removed multicollinearity. By retaining 95% of the variance, we reduced "
          "the dataset's dimensionality, which streamlines the clustering algorithm while discarding "
          "unnecessary noise.\n")


    # =========================================================================
    # TASK 6: Perform cluster analysis
    # - Identify the right number of clusters
    # - Use appropriate clustering algorithms
    # - Define each cluster based on the features
    # =========================================================================
    print("--- TASK 6: Cluster Analysis ---")

    # Sub-task: Identify the right number of clusters
    sil_scores = {}
    for k in range(2, 8):
        # Sub-task: Use appropriate clustering algorithms (K-Means)
        kmeans = KMeans(n_clusters=k, random_state=42)
        kmeans.fit(X_pca)
        sil_scores[k] = silhouette_score(X_pca, kmeans.labels_)

    # Select the K with the highest Silhouette Score
    best_k = max(sil_scores, key=sil_scores.get)
    print(f"Identified optimal number of clusters: {best_k} (Based on max Silhouette Score)\n")

    # Final KMeans Model with optimal K
    kmeans_final = KMeans(n_clusters=best_k, random_state=42)
    df['cluster'] = kmeans_final.fit_predict(X_pca)

    # Sub-task: Define each cluster based on the features
    print("Defining each cluster based on mean feature values:")
    cluster_definitions = df.groupby('cluster')[audio_features + ['popularity']].mean()
    print(cluster_definitions.to_string())

    # Visualizing the Cohorts (Clusters)
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=df['cluster'], palette='Set1', alpha=0.7)
    plt.title(f'Song Cohorts Visualized in 2D PCA Space (K={best_k})', fontsize=14)
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.legend(title='Cohort')
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()