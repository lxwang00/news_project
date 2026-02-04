"""
Word Co-occurrence Matrix Analysis Module
Analyzes which words frequently appear together in headlines.
"""

import pandas as pd
import numpy as np
from collections import Counter
from itertools import combinations
import matplotlib.pyplot as plt
import seaborn as sns
import os

def analyze_word_cooccurrence(input_file='output/cleaned_data.csv', output_dir='output', top_n_words=20):
    """
    Analyze word co-occurrence patterns and create heatmap.
    Shows which words frequently appear together in headlines.
    """
    print("Starting word co-occurrence analysis...")

    # Read cleaned data
    df = pd.read_csv(input_file)
    print(f"Loaded {len(df):,} cleaned headlines")

    # Get overall top N words first
    print("\nIdentifying top words for co-occurrence analysis...")
    all_words = []
    for text in df['title_cleaned']:
        if pd.notna(text):
            words = text.split()
            all_words.extend(words)

    word_counts = Counter(all_words)
    top_words = [word for word, count in word_counts.most_common(top_n_words)]
    print(f"Analyzing co-occurrence for top {len(top_words)} words")

    # Build co-occurrence matrix
    print("\nBuilding co-occurrence matrix...")
    cooccurrence_matrix = np.zeros((top_n_words, top_n_words))

    for text in df['title_cleaned']:
        if pd.notna(text):
            words = text.split()
            # Filter to only include top words
            words_in_top = [w for w in words if w in top_words]

            # Count co-occurrences (words appearing in same headline)
            for word1, word2 in combinations(words_in_top, 2):
                idx1 = top_words.index(word1)
                idx2 = top_words.index(word2)
                cooccurrence_matrix[idx1, idx2] += 1
                cooccurrence_matrix[idx2, idx1] += 1  # Symmetric matrix

    # Convert to DataFrame
    cooccurrence_df = pd.DataFrame(
        cooccurrence_matrix,
        index=top_words,
        columns=top_words
    )

    # Normalize by row maximum for better visualization
    # This shows relative co-occurrence strength
    cooccurrence_normalized = cooccurrence_df.div(cooccurrence_df.max(axis=1), axis=0)

    print(f"Total co-occurrences found: {int(cooccurrence_matrix.sum() / 2):,}")

    # Find strongest co-occurrences
    print(f"\n{'='*60}")
    print("Top 10 Word Pairs (Strongest Co-occurrences)")
    print(f"{'='*60}")

    # Get upper triangle to avoid duplicates
    pairs = []
    for i in range(len(top_words)):
        for j in range(i+1, len(top_words)):
            if cooccurrence_matrix[i, j] > 0:
                pairs.append((top_words[i], top_words[j], int(cooccurrence_matrix[i, j])))

    pairs.sort(key=lambda x: x[2], reverse=True)
    for i, (word1, word2, count) in enumerate(pairs[:10], 1):
        print(f"{i:2}. {word1:<15} + {word2:<15} = {count:>5,} times")
    print(f"{'='*60}\n")

    # Create heatmap
    fig, ax = plt.subplots(figsize=(16, 14))

    # Create heatmap with better color scheme
    sns.heatmap(
        cooccurrence_normalized,
        cmap='YlOrRd',  # Yellow to Orange to Red
        annot=False,
        linewidths=0.5,
        linecolor='lightgray',
        cbar_kws={'label': 'Normalized Co-occurrence Strength (0-1)'},
        vmin=0,
        vmax=1,
        square=True,
        ax=ax
    )

    plt.title('Word Co-occurrence Matrix\nWhich Words Appear Together in Headlines',
              fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Words', fontsize=13, fontweight='bold')
    plt.ylabel('Words', fontsize=13, fontweight='bold')
    plt.xticks(rotation=45, ha='right', fontsize=10)
    plt.yticks(rotation=0, fontsize=10)
    plt.tight_layout()

    # Save figure
    output_file = os.path.join(output_dir, 'cooccurrence_heatmap.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Co-occurrence heatmap saved to: {output_file}")
    plt.close()

    print("Word co-occurrence analysis complete!\n")

    return cooccurrence_df

if __name__ == "__main__":
    analyze_word_cooccurrence()
