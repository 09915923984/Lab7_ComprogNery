import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Global Identity Setup
student_name = "Cricylus Garrell Nery"
student_id = "TUPM-25-0900"
color1 = "#ec6424"
color2 = "#082490"

# --- CORE DATASET FOR SNIPPETS ---
# Using your specific songs and durations
data = {
    'track_name': ['Fine line', 'Muli', 'Emerald', 'blue', 'magnolia'],
    'artist': ['Harry Styles', 'Ace Banzuelo', 'RINI', 'keshi', 'keshi'],
    'duration_min': [6.28, 4.83, 3.53, 2.97, 2.33],
    'popularity': [98, 92, 85, 88, 75],
    'release_year': [2019, 2023, 2021, 2022, 2022],
    'decade': [2010, 2020, 2020, 2020, 2020],
    'album': ['Fine Line', 'Muli - Single', 'Constellations', 'Gabriel', 'Gabriel']
}
df = pd.DataFrame(data)

# ---------------------------------------------------------
# SNIPPET 1: Histogram
# ---------------------------------------------------------
plt.hist(df['duration_min'], bins=5, color=color1, edgecolor='black')
plt.title(f"{student_name} ({student_id})\nDistribution of Song Durations")
plt.xlabel('Duration (min)')
plt.ylabel('Frequency')
plt.show()

# ---------------------------------------------------------
# SNIPPET 2: Boxplot
# ---------------------------------------------------------
sns.boxplot(x='decade', y='popularity', data=df, palette='coolwarm')
plt.title(f"{student_name} ({student_id})\nPopularity Distribution per Decade")
plt.show()

# ---------------------------------------------------------
# SNIPPET 3: Countplot
# ---------------------------------------------------------
sns.countplot(y='artist', data=df, order=df['artist'].value_counts().index, palette='viridis')
plt.title(f"{student_name} ({student_id})\nTop Artists by Song Count")
plt.show()

# ---------------------------------------------------------
# SNIPPET 4: Violin Plot
# ---------------------------------------------------------
sns.violinplot(data=df, x='duration_min', y='decade', palette='coolwarm', hue='decade', legend=False)
plt.title(f"{student_name} ({student_id})\nRidge Style Plot by Decade")
plt.show()

# ---------------------------------------------------------
# SNIPPET 5: Line Graph
# ---------------------------------------------------------
avg_pop = df.groupby('decade')['popularity'].mean()
avg_pop.plot(kind='line', color=color1, marker='o')
plt.title(f"{student_name} ({student_id})\nAverage Popularity per Decade")
plt.xlabel('Decade')
plt.ylabel('Average Popularity')
plt.grid(True)
plt.show()

# ---------------------------------------------------------
# SNIPPET 6: Area Plot
# ---------------------------------------------------------
count_by_year = df['release_year'].value_counts().sort_index()
count_by_year.plot(kind='area', color=color2, alpha=0.7)
plt.title(f"{student_name} ({student_id})\nNumber of Songs Over Time")
plt.xlabel('Year')
plt.ylabel('Count')
plt.show()

# ---------------------------------------------------------
# SNIPPET 7: FacetGrid
# ---------------------------------------------------------
g = sns.FacetGrid(df, col='decade', col_wrap=4, height=3)
g.map_dataframe(sns.scatterplot, x='duration_min', y='popularity', color=color1)
g.fig.suptitle(f"{student_name} ({student_id})\nPopularity vs Duration per Decade", y=1.02)
plt.show()

# ---------------------------------------------------------
# SNIPPET 8: Lollipop Plot
# ---------------------------------------------------------
longest = df.nlargest(10, 'duration_min')
plt.stem(longest['track_name'], longest['duration_min'], linefmt='#888888', markerfmt='o', basefmt=" ")
plt.xticks(rotation=45)
plt.title(f"{student_name} ({student_id})\nTop 10 Longest Songs")
plt.ylabel('Duration (min)')
plt.tight_layout()
plt.show()

# ---------------------------------------------------------
# SNIPPET 9: Dot Chart
# ---------------------------------------------------------
avg_duration = df.groupby('artist')['duration_min'].mean().sort_values(ascending=False)
plt.plot(avg_duration.values, avg_duration.index, 'o', color=color2, markersize=10)
plt.title(f"{student_name} ({student_id})\nAverage Duration: Top Artists")
plt.xlabel('Duration (min)')
plt.grid(True, linestyle='--')
plt.show()

# ---------------------------------------------------------
# SNIPPET 10: Stacked Bar
# ---------------------------------------------------------
crosstab = pd.crosstab(df['decade'], df['artist'])
top3 = df['artist'].value_counts().head(3).index
crosstab[top3].plot(kind='bar', stacked=True, colormap='coolwarm')
plt.title(f"{student_name} ({student_id})\nTop 3 Artists by Decade")
plt.ylabel('Number of Songs')
plt.xticks(rotation=0)
plt.show()

# ---------------------------------------------------------
# SNIPPET 11: Horizontal Bar
# ---------------------------------------------------------
top_tracks = df.nlargest(10, 'popularity')
plt.barh(top_tracks['track_name'], top_tracks['popularity'], color=color1)
plt.title(f"{student_name} ({student_id})\nTop 10 Tracks by Popularity")
plt.gca().invert_yaxis()
plt.show()

# ---------------------------------------------------------
# SNIPPET 12: Strip Plot
# ---------------------------------------------------------
top_artists_list = df['artist'].value_counts().head(3).index
sns.stripplot(data=df[df['artist'].isin(top_artists_list)], x='artist', y='duration_min', palette=['#8C1515', '#888888'], hue='artist', legend=False)
plt.title(f"{student_name} ({student_id})\nDuration of Top Artists")
plt.show()

# ---------------------------------------------------------
# SNIPPET 13: Pie Chart
# ---------------------------------------------------------
top_albums = df['album'].value_counts().head(5)
plt.pie(top_albums, labels=top_albums.index, autopct='%1.1f%%', colors=['#8C1515', color1, '#888888', color2])
plt.title(f"{student_name} ({student_id})\nTop 5 Albums Distribution")
plt.show()

# ---------------------------------------------------------
# SNIPPET 14: Clustermap
# ---------------------------------------------------------
numerical_cols = ['popularity', 'duration_min']
df_numeric = df[numerical_cols].dropna()
sns.clustermap(df_numeric.corr(), annot=True, cmap='viridis', linewidths=.75, figsize=(6, 6))
plt.suptitle(f"{student_name} ({student_id})\nHierarchical Clustering of Features")
plt.show()

# ---------------------------------------------------------
# SNIPPET 15: Pair Plot
# ---------------------------------------------------------
sns.pairplot(df[['duration_min', 'popularity', 'release_year']], diag_kind='kde')
plt.suptitle(f"{student_name} ({student_id})\nPair Plot of Key Attributes", y=1.02)
plt.show()

# ---------------------------------------------------------
# SNIPPET 16: Bar Plot (Yearly)
# ---------------------------------------------------------
df['release_year'].value_counts().sort_index().plot(kind='bar', color=color2)
plt.title(f"{student_name} ({student_id})\nSongs Released per Year")
plt.xlabel('Year')
plt.ylabel('Count')
plt.xticks(rotation=0)
plt.show()

# ---------------------------------------------------------
# SNIPPET 17: Swarm Plot
# ---------------------------------------------------------
plt.figure(figsize=(8, 5))
sns.swarmplot(data=df, x='artist', y='popularity', palette='coolwarm', size=10, hue='artist', legend=False)
plt.title(f"{student_name} ({student_id})\nSwarm Plot of Artist Popularity")
plt.xticks(rotation=45)
plt.show()

# ---------------------------------------------------------
# SNIPPET 18: Hexbin Plot
# ---------------------------------------------------------
plt.hexbin(df['duration_min'], df['popularity'], gridsize=5, cmap='coolwarm', alpha=0.7)
plt.xlabel('Duration (min)')
plt.ylabel('Popularity')
plt.title(f"{student_name} ({student_id})\nHexbin Plot of Duration vs Popularity")
plt.colorbar(label='Count in Bin')
plt.show()

# ---------------------------------------------------------
# SNIPPET 19: ECDF Plot
# ---------------------------------------------------------
sns.ecdfplot(data=df, x='duration_min', color=color1)
plt.title(f"{student_name} ({student_id})\nECDF of Song Duration")
plt.xlabel('Duration (min)')
plt.ylabel('Cumulative Probability')
plt.show()

# ---------------------------------------------------------
# SNIPPET 20: Grouped Bar
# ---------------------------------------------------------
top3_names = ['keshi', 'Harry Styles', 'RINI']
avg_artist_decade = df.groupby(['decade', 'artist'])['popularity'].mean().unstack().fillna(0)
avg_artist_decade[top3_names].plot(kind='bar', figsize=(8, 4))
plt.title(f"{student_name} ({student_id})\nAverage Popularity by Decade and Top Artists")
plt.ylabel('Average Popularity')
plt.xlabel('Decade')
plt.xticks(rotation=0)
plt.legend(title='Artist')
plt.tight_layout()
plt.show()