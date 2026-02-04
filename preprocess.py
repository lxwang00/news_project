"""
Data Preprocessing Module
Cleans news headlines by removing stopwords, punctuation, and numbers.
Filters for English-only content.
"""

import pandas as pd
import re
import nltk
from langdetect import detect, LangDetectException
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import os

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

# Custom stopwords to add
CUSTOM_STOPWORDS = ['said', 'new', 'year', 'day', 'time', 'says', 'one', 'two', 'three']

def is_english(text):
    """
    Detect if text is English using langdetect.
    Returns True if English, False otherwise.
    """
    if not text or not isinstance(text, str):
        return False

    # Quick check: if mostly ASCII, likely English
    ascii_ratio = sum(ord(c) < 128 for c in text) / len(text) if text else 0
    if ascii_ratio < 0.7:
        return False

    try:
        # Use first 100 chars for speed
        sample = text[:100]
        lang = detect(sample)
        return lang == 'en'
    except LangDetectException:
        # If detection fails, use ASCII ratio
        return ascii_ratio > 0.9

def clean_text(text):
    """
    Clean text by removing punctuation, numbers, and extra whitespace.
    """
    if not text or not isinstance(text, str):
        return ""

    # Convert to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r'http\S+|www\S+', '', text)

    # Remove punctuation
    text = re.sub(r'[^\w\s]', ' ', text)

    # Remove numbers
    text = re.sub(r'\d+', '', text)

    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    return text

def remove_stopwords(text):
    """
    Tokenize text and remove stopwords.
    """
    if not text:
        return ""

    # Get English stopwords
    stop_words = set(stopwords.words('english'))
    stop_words.update(CUSTOM_STOPWORDS)

    # Tokenize
    tokens = word_tokenize(text)

    # Remove stopwords and short words (< 3 chars)
    filtered_tokens = [
        word for word in tokens
        if word not in stop_words and len(word) >= 3
    ]

    return ' '.join(filtered_tokens)

def preprocess_data(input_file='data.csv', output_file='output/cleaned_data.csv', chunk_size=10000):
    """
    Main preprocessing function.
    Reads CSV in chunks, filters English headlines, and cleans text.
    """
    print("Starting data preprocessing...")
    print(f"Reading from: {input_file}")
    print(f"Output will be saved to: {output_file}")

    # Create output directory if it doesn't exist
    os.makedirs('output', exist_ok=True)

    # Initialize counters
    total_rows = 0
    english_rows = 0
    processed_chunks = 0

    # Process in chunks
    cleaned_data = []

    for chunk in pd.read_csv(input_file, chunksize=chunk_size):
        processed_chunks += 1
        total_rows += len(chunk)

        print(f"Processing chunk {processed_chunks} ({len(chunk)} rows)...")

        # Filter for rows with valid titles
        chunk = chunk[chunk['title'].notna()].copy()

        # Filter English headlines
        chunk['is_english'] = chunk['title'].apply(is_english)
        chunk = chunk[chunk['is_english']].copy()
        english_rows += len(chunk)

        # Clean text
        chunk['title_cleaned'] = chunk['title'].apply(clean_text)

        # Remove stopwords
        chunk['title_cleaned'] = chunk['title_cleaned'].apply(remove_stopwords)

        # Filter out empty cleaned titles
        chunk = chunk[chunk['title_cleaned'].str.len() > 0].copy()

        # Keep only necessary columns
        chunk_cleaned = chunk[['title_cleaned', 'category', 'published_at']].copy()

        cleaned_data.append(chunk_cleaned)

        print(f"  English headlines in chunk: {len(chunk)}")

    # Combine all chunks
    print("\nCombining all chunks...")
    final_data = pd.concat(cleaned_data, ignore_index=True)

    # Save to CSV
    final_data.to_csv(output_file, index=False)

    print(f"\n{'='*60}")
    print("Preprocessing Complete!")
    print(f"{'='*60}")
    print(f"Total rows processed: {total_rows:,}")
    print(f"English headlines found: {english_rows:,}")
    print(f"Final cleaned headlines: {len(final_data):,}")
    print(f"Output saved to: {output_file}")
    print(f"{'='*60}\n")

    return final_data

if __name__ == "__main__":
    preprocess_data()
