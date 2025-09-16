# Import libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
import numpy as np

# Set style for better looking plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Task 1: Load and Explore the Dataset
try:
    # Load the Iris dataset
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df['species'] = iris.target
    df['species'] = df['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})
    
    print("Dataset loaded successfully!")
    print(f"Dataset shape: {df.shape}")
    
except Exception as e:
    print(f"Error loading dataset: {e}")

# Display first few rows
print("\nFirst 5 rows of the dataset:")
print(df.head())

# Explore dataset structure
print("\nDataset information:")
print(df.info())

print("\nChecking for missing values:")
print(df.isnull().sum())

# Clean dataset (though Iris dataset typically has no missing values)
df_clean = df.dropna()  # Drop any missing values if they exist
print(f"\nDataset shape after cleaning: {df_clean.shape}")

# Task 2: Basic Data Analysis
print("\nBasic statistics of numerical columns:")
print(df_clean.describe())

# Group by species and compute mean of numerical columns
print("\nMean values by species:")
species_stats = df_clean.groupby('species').mean()
print(species_stats)

# Additional analysis - find correlations
print("\nCorrelation matrix:")
correlation_matrix = df_clean.select_dtypes(include=[np.number]).corr()
print(correlation_matrix)

# Interesting findings
print("\nInteresting findings:")
print("- Setosa species has significantly smaller petal measurements")
print("- Virginica has the largest sepal length on average")
print("- Strong positive correlation between petal length and petal width")

# Task 3: Data Visualization
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('Iris Dataset Analysis Visualizations', fontsize=16, fontweight='bold')

# 1. Line chart (simulating trends by index order)
axes[0, 0].plot(df_clean.index[:50], df_clean['sepal length (cm)'][:50], 
                label='Sepal Length', marker='o', linewidth=2)
axes[0, 0].plot(df_clean.index[:50], df_clean['petal length (cm)'][:50], 
                label='Petal Length', marker='s', linewidth=2)
axes[0, 0].set_title('Trend of Sepal and Petal Length (First 50 Samples)')
axes[0, 0].set_xlabel('Sample Index')
axes[0, 0].set_ylabel('Length (cm)')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# 2. Bar chart - average measurements by species
species_means = df_clean.groupby('species').mean()
x = np.arange(len(species_means.index))
width = 0.2

axes[0, 1].bar(x - width, species_means['sepal length (cm)'], width, 
               label='Sepal Length', alpha=0.8)
axes[0, 1].bar(x, species_means['sepal width (cm)'], width, 
               label='Sepal Width', alpha=0.8)
axes[0, 1].bar(x + width, species_means['petal length (cm)'], width, 
               label='Petal Length', alpha=0.8)

axes[0, 1].set_title('Average Measurements by Species')
axes[0, 1].set_xlabel('Species')
axes[0, 1].set_ylabel('Measurement (cm)')
axes[0, 1].set_xticks(x)
axes[0, 1].set_xticklabels(species_means.index)
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3, axis='y')

# 3. Histogram - distribution of sepal length
axes[1, 0].hist(df_clean['sepal length (cm)'], bins=15, alpha=0.7, 
                color='skyblue', edgecolor='black')
axes[1, 0].set_title('Distribution of Sepal Length')
axes[1, 0].set_xlabel('Sepal Length (cm)')
axes[1, 0].set_ylabel('Frequency')
axes[1, 0].grid(True, alpha=0.3)

# Add mean line
mean_sepal = df_clean['sepal length (cm)'].mean()
axes[1, 0].axvline(mean_sepal, color='red', linestyle='--', 
                   label=f'Mean: {mean_sepal:.2f}cm')
axes[1, 0].legend()

# 4. Scatter plot - sepal length vs petal length
colors = {'setosa': 'red', 'versicolor': 'green', 'virginica': 'blue'}

for species in df_clean['species'].unique():
    species_data = df_clean[df_clean['species'] == species]
    axes[1, 1].scatter(species_data['sepal length (cm)'], 
                      species_data['petal length (cm)'],
                      label=species, alpha=0.7, s=50, c=colors[species])

axes[1, 1].set_title('Sepal Length vs Petal Length by Species')
axes[1, 1].set_xlabel('Sepal Length (cm)')
axes[1, 1].set_ylabel('Petal Length (cm)')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Additional visualization: Correlation heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
            square=True, fmt='.2f')
plt.title('Correlation Heatmap of Numerical Features')
plt.tight_layout()
plt.show()

# Box plot for additional insights
plt.figure(figsize=(12, 6))
df_melted = pd.melt(df_clean, id_vars=['species'], 
                   value_vars=['sepal length (cm)', 'sepal width (cm)', 
                              'petal length (cm)', 'petal width (cm)'])
sns.boxplot(x='variable', y='value', hue='species', data=df_melted)
plt.title('Distribution of Measurements by Species')
plt.xlabel('Measurement Type')
plt.ylabel('Value (cm)')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

print("\nAnalysis Summary:")
print("1. The Iris dataset contains measurements from three different species")
print("2. Setosa species is clearly distinguishable with smaller petal measurements")
print("3. Strong positive correlation exists between petal length and petal width")
print("4. Virginica tends to have the largest measurements overall")
print("5. The data shows good separation between species, making it suitable for classification tasks")