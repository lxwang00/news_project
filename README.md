# News Headline Analysis Project

This project analyzes news headlines from a large dataset (267K+ articles) to generate word clouds and perform topic analysis.

## Features

1. **Data Preprocessing** - Cleans text by removing stopwords, punctuation, and numbers
2. **Word Frequency Analysis** - Identifies top 20 most frequent words
3. **Word Cloud Generation** - Creates visual word cloud representation
4. **TF-IDF Topic Analysis** - Shows distinctive words per news category
5. **Temporal Trend Analysis** - Tracks word frequency changes over time

## Installation

Install required dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Run the complete analysis pipeline:

```bash
python main.py
```

Or run individual modules:

```bash
python preprocess.py                    # Step 1: Data preprocessing
python word_frequency.py                # Step 2: Word frequency analysis
python generate_wordcloud.py            # Step 3: Word cloud generation
python topic_analysis_tfidf.py          # Step 4: TF-IDF analysis
python topic_analysis_temporal.py       # Step 5: Temporal trend analysis
```

## Output Files

All outputs are saved in the `output/` directory:

- `cleaned_data.csv` - Preprocessed headlines
- `word_frequencies.csv` - Complete word frequency list
- `top20_words.png` - Bar chart of top 20 words
- `wordcloud.png` - Word cloud visualization
- `tfidf_heatmap.png` - Category-based TF-IDF heatmap
- `temporal_trend_heatmap.png` - Temporal trend heatmap

## Requirements

- Python 3.7+
- pandas
- numpy
- matplotlib
- seaborn
- wordcloud
- nltk
- scikit-learn
- langdetect

## Data

The analysis expects a `data.csv` file with the following columns:
- `title` - News headline text
- `category` - News category
- `published_at` - Publication date
