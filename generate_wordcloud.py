"""
Word Cloud Generation Module
Creates a word cloud visualization from cleaned headlines.
"""

import pandas as pd
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import os

def generate_wordcloud(input_file='output/cleaned_data.csv', output_dir='output'):
    """
    Generate and save a word cloud from cleaned headlines.
    """
    print("Starting word cloud generation...")

    # Read cleaned data
    df = pd.read_csv(input_file)
    print(f"Loaded {len(df):,} cleaned headlines")

    # Combine all text into single corpus
    text_corpus = ' '.join(df['title_cleaned'].dropna())
    print(f"Total characters in corpus: {len(text_corpus):,}")

    # Configure WordCloud
    wordcloud = WordCloud(
        width=1600,
        height=800,
        background_color='white',
        colormap='viridis',
        max_words=200,
        relative_scaling=0.5,
        min_font_size=10,
        collocations=False  # Avoid repeated phrases
    )

    # Generate word cloud
    print("Generating word cloud...")
    wordcloud.generate(text_corpus)

    # Create figure
    plt.figure(figsize=(20, 10))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')
    plt.title('News Headlines Word Cloud', fontsize=20, fontweight='bold', pad=20)
    plt.tight_layout(pad=0)

    # Save figure
    output_file = os.path.join(output_dir, 'wordcloud.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"Word cloud saved to: {output_file}")
    plt.close()

    print("Word cloud generation complete!\n")

if __name__ == "__main__":
    generate_wordcloud()
