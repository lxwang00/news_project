"""
Topic Analysis - TF-IDF Heatmap Module
Analyzes distinctive words per category using TF-IDF.
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import matplotlib.pyplot as plt
import seaborn as sns
import os

def analyze_tfidf_by_category(input_file='output/cleaned_data.csv', output_dir='output', top_n_words=20, top_n_categories=15):
    """
    Perform TF-IDF analysis by category and create heatmap.
    """
    print("Starting TF-IDF topic analysis by category...")

    # Read cleaned data
    df = pd.read_csv(input_file)
    print(f"Loaded {len(df):,} cleaned headlines")

    # Remove rows with missing category or text
    df = df.dropna(subset=['category', 'title_cleaned'])
    df = df[df['title_cleaned'].str.len() > 0]

    # Get category counts
    category_counts = df['category'].value_counts()
    print(f"\nCategories found: {len(category_counts)}")
    print(category_counts.head(10))

    # Select top N categories by headline count for clearer visualization
    top_categories = category_counts.head(top_n_categories).index.tolist()
    df = df[df['category'].isin(top_categories)]

    print(f"\nUsing top {len(top_categories)} categories for clear visualization")
    print(f"Total headlines for analysis: {len(df):,}")

    # Group by category
    category_texts = df.groupby('category')['title_cleaned'].apply(lambda x: ' '.join(x)).to_dict()

    # Prepare data for TF-IDF
    categories = list(category_texts.keys())
    texts = [category_texts[cat] for cat in categories]

    # Calculate TF-IDF
    print("\nCalculating TF-IDF scores...")
    vectorizer = TfidfVectorizer(
        max_features=100,
        min_df=2,
        max_df=0.8,
        ngram_range=(1, 1)
    )

    tfidf_matrix = vectorizer.fit_transform(texts)
    feature_names = vectorizer.get_feature_names_out()

    # Convert to DataFrame
    tfidf_df = pd.DataFrame(
        tfidf_matrix.toarray(),
        index=categories,
        columns=feature_names
    )

    # Get top N words per category
    top_words_per_category = {}
    for category in categories:
        top_words = tfidf_df.loc[category].nlargest(top_n_words)
        top_words_per_category[category] = top_words.index.tolist()

    # Get union of all top words
    all_top_words = set()
    for words in top_words_per_category.values():
        all_top_words.update(words)

    # Select most distinctive words
    selected_words = sorted(list(all_top_words))[:top_n_words]

    # Create heatmap data
    heatmap_data = tfidf_df[selected_words].T

    # Normalize each row (word) to highlight relative differences across categories
    # This makes each word's pattern more visible
    heatmap_normalized = heatmap_data.div(heatmap_data.max(axis=1), axis=0)

    # Create figure with better size
    fig, ax = plt.subplots(figsize=(16, 12))

    # Create heatmap with better contrast
    sns.heatmap(
        heatmap_normalized,
        cmap='RdYlBu_r',  # Red (high) -> Yellow (medium) -> Blue (low) - better contrast
        annot=False,
        linewidths=0.5,
        linecolor='lightgray',
        cbar_kws={'label': 'Normalized TF-IDF Score (0-1)'},
        vmin=0,
        vmax=1,
        square=False
    )

    plt.title('Category-based TF-IDF Analysis\nDistinctive Words per News Category',
              fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('News Category', fontsize=13, fontweight='bold')
    plt.ylabel('Distinctive Words', fontsize=13, fontweight='bold')
    plt.xticks(rotation=45, ha='right', fontsize=11)
    plt.yticks(rotation=0, fontsize=11)
    plt.tight_layout()

    # Save figure
    output_file = os.path.join(output_dir, 'tfidf_heatmap.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"\nTF-IDF heatmap saved to: {output_file}")
    plt.close()

    # Print top words per category
    print(f"\n{'='*60}")
    print("Top Distinctive Words per Category")
    print(f"{'='*60}")
    for category in categories[:5]:  # Show first 5 categories
        words = ', '.join(top_words_per_category[category][:10])
        print(f"\n{category}:")
        print(f"  {words}")
    print(f"{'='*60}\n")

    print("TF-IDF analysis complete!\n")

if __name__ == "__main__":
    analyze_tfidf_by_category()
