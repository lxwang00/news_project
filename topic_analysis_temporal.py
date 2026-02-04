"""
Topic Analysis - Temporal Trend Heatmap Module
Analyzes word frequency trends over time.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import os

def analyze_temporal_trends(input_file='output/cleaned_data.csv', output_dir='output', top_n_words=20):
    """
    Analyze word frequency trends over time and create heatmap.
    """
    print("Starting temporal trend analysis...")

    # Read cleaned data
    df = pd.read_csv(input_file)
    print(f"Loaded {len(df):,} cleaned headlines")

    # Parse dates
    df['published_at'] = pd.to_datetime(df['published_at'], errors='coerce')

    # Remove rows with invalid dates
    df = df.dropna(subset=['published_at', 'title_cleaned'])
    df = df[df['title_cleaned'].str.len() > 0]

    print(f"Headlines with valid dates: {len(df):,}")
    print(f"Date range: {df['published_at'].min()} to {df['published_at'].max()}")

    # Get overall top N words first
    print("\nIdentifying top words across all time periods...")
    all_words = []
    for text in df['title_cleaned']:
        if pd.notna(text):
            all_words.extend(text.split())

    word_counts = Counter(all_words)
    top_words = [word for word, count in word_counts.most_common(top_n_words)]
    print(f"Tracking {len(top_words)} top words over time")

    # Group by week for more granular analysis
    df['week'] = df['published_at'].dt.to_period('W')

    # Get unique weeks sorted
    weeks = sorted(df['week'].unique())
    print(f"Time periods: {len(weeks)} weeks")

    # Calculate word frequencies per week
    print("\nCalculating word frequencies per time period...")
    freq_matrix = []

    for week in weeks:
        week_df = df[df['week'] == week]
        week_words = []
        for text in week_df['title_cleaned']:
            if pd.notna(text):
                week_words.extend(text.split())

        week_counter = Counter(week_words)

        # Get frequencies for top words
        week_freqs = [week_counter.get(word, 0) for word in top_words]
        freq_matrix.append(week_freqs)

    # Convert to DataFrame
    freq_df = pd.DataFrame(
        freq_matrix,
        index=[str(w) for w in weeks],
        columns=top_words
    )

    # Transpose first (words on Y-axis, time on X-axis)
    freq_df_T = freq_df.T

    # Apply Z-score normalization per word (row-wise) to highlight changes over time
    # This shows how each word's frequency deviates from its mean across time periods
    heatmap_data = freq_df_T.apply(lambda x: (x - x.mean()) / x.std() if x.std() > 0 else x, axis=1)

    # Create figure with larger size for better visibility
    fig, ax = plt.subplots(figsize=(18, 10))

    # Create heatmap with better color scheme
    sns.heatmap(
        heatmap_data,
        cmap='RdYlGn_r',  # Red (high) -> Yellow (medium) -> Green (low)
        center=0,  # Center at 0 for Z-scores
        linewidths=0.5,
        cbar_kws={'label': 'Z-score (Deviation from Mean)'},
        ax=ax,
        vmin=-2,  # Limit color range for better contrast
        vmax=2,
        annot=False  # Remove annotations for cleaner look
    )

    plt.title('Temporal Trend Analysis\nWord Frequency Changes Over Time',
              fontsize=14, fontweight='bold', pad=20)
    plt.xlabel('Time Period (Week)', fontsize=12, fontweight='bold')
    plt.ylabel('Top Words', fontsize=12, fontweight='bold')

    # Rotate x-axis labels for readability
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)

    plt.tight_layout()

    # Save figure
    output_file = os.path.join(output_dir, 'temporal_trend_heatmap.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"\nTemporal trend heatmap saved to: {output_file}")
    plt.close()

    # Print trending words analysis
    print(f"\n{'='*60}")
    print("Temporal Trend Insights")
    print(f"{'='*60}")

    # Find words with highest variance (most dynamic)
    word_variance = heatmap_data.var(axis=1).sort_values(ascending=False)
    print("\nMost Dynamic Words (highest variance over time):")
    for i, (word, var) in enumerate(word_variance.head(5).items(), 1):
        print(f"  {i}. {word} (variance: {var:.2f})")

    # Find words with increasing trend
    word_trends = heatmap_data.iloc[:, -3:].mean(axis=1) - heatmap_data.iloc[:, :3].mean(axis=1)
    increasing = word_trends.sort_values(ascending=False)
    print("\nWords with Increasing Trend (recent vs. early):")
    for i, (word, trend) in enumerate(increasing.head(5).items(), 1):
        print(f"  {i}. {word} (change: +{trend:.2f}%)")

    print(f"{'='*60}\n")

    print("Temporal trend analysis complete!\n")

if __name__ == "__main__":
    analyze_temporal_trends()
