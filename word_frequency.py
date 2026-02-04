"""
Word Frequency Analysis Module
Counts word frequencies and generates visualizations.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from collections import Counter
import os

def analyze_word_frequency(input_file='output/cleaned_data.csv', output_dir='output'):
    """
    Analyze word frequencies from cleaned data.
    Returns top 20 words and generates visualizations.
    """
    print("Starting word frequency analysis...")

    # Read cleaned data
    df = pd.read_csv(input_file)
    print(f"Loaded {len(df):,} cleaned headlines")

    # Combine all words
    all_words = []
    for text in df['title_cleaned']:
        if pd.notna(text):
            words = text.split()
            all_words.extend(words)

    print(f"Total words: {len(all_words):,}")

    # Count frequencies
    word_counts = Counter(all_words)
    print(f"Unique words: {len(word_counts):,}")

    # Get top 20
    top_20 = word_counts.most_common(20)

    # Save all frequencies to CSV
    freq_df = pd.DataFrame(word_counts.most_common(), columns=['word', 'frequency'])
    freq_file = os.path.join(output_dir, 'word_frequencies.csv')
    freq_df.to_csv(freq_file, index=False)
    print(f"Saved all word frequencies to: {freq_file}")

    # Display top 20
    print(f"\n{'='*60}")
    print("Top 20 Most Frequent Words")
    print(f"{'='*60}")
    print(f"{'Rank':<6} {'Word':<20} {'Frequency':>10}")
    print(f"{'-'*60}")
    for i, (word, count) in enumerate(top_20, 1):
        print(f"{i:<6} {word:<20} {count:>10,}")
    print(f"{'='*60}\n")

    # Create bar chart
    words, counts = zip(*top_20)

    plt.figure(figsize=(12, 8))
    plt.barh(range(len(words)), counts, color='steelblue')
    plt.yticks(range(len(words)), words)
    plt.xlabel('Frequency', fontsize=12)
    plt.ylabel('Words', fontsize=12)
    plt.title('Top 20 Most Frequent Words in News Headlines', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()  # Highest at top

    # Add value labels
    for i, count in enumerate(counts):
        plt.text(count, i, f' {count:,}', va='center', fontsize=10)

    plt.tight_layout()

    # Save figure
    chart_file = os.path.join(output_dir, 'top20_words.png')
    plt.savefig(chart_file, dpi=300, bbox_inches='tight')
    print(f"Saved bar chart to: {chart_file}")
    plt.close()

    # Create heatmap visualization
    print("\nGenerating frequency heatmap...")

    # Prepare data for heatmap (reshape into grid)
    # Create a 4x5 grid for 20 words
    words_array = list(words)
    counts_array = list(counts)

    # Normalize counts for better color visualization
    counts_normalized = np.array(counts_array)

    # Create 4x5 grid
    grid_data = np.array(counts_array).reshape(4, 5)
    word_grid = np.array(words_array).reshape(4, 5)

    # Create heatmap
    fig, ax = plt.subplots(figsize=(14, 10))

    # Use log scale for better color distribution
    sns.heatmap(
        grid_data,
        annot=word_grid,
        fmt='',
        cmap='YlOrRd',
        cbar_kws={'label': 'Frequency'},
        linewidths=2,
        linecolor='white',
        ax=ax,
        annot_kws={'size': 14, 'weight': 'bold'}
    )

    # Add frequency values as text
    for i in range(4):
        for j in range(5):
            text = ax.text(j + 0.5, i + 0.75, f'{grid_data[i, j]:,}',
                          ha='center', va='center',
                          color='black', fontsize=10, style='italic')

    plt.title('Top 20 Word Frequencies - Heatmap View',
              fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('')
    plt.ylabel('')
    plt.xticks([])
    plt.yticks([])
    plt.tight_layout()

    # Save heatmap
    heatmap_file = os.path.join(output_dir, 'word_frequency_heatmap.png')
    plt.savefig(heatmap_file, dpi=300, bbox_inches='tight')
    print(f"Saved frequency heatmap to: {heatmap_file}")
    plt.close()

    return top_20

if __name__ == "__main__":
    analyze_word_frequency()
