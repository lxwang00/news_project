"""
Main Orchestration Script
Runs the complete news headline analysis pipeline.
"""

import os
import sys
from datetime import datetime

def print_header(title):
    """Print a formatted header."""
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}\n")

def print_step(step_num, total_steps, description):
    """Print step progress."""
    print(f"\n[Step {step_num}/{total_steps}] {description}")
    print("-" * 70)

def main():
    """
    Main function to run the complete analysis pipeline.
    """
    start_time = datetime.now()

    print_header("NEWS HEADLINE ANALYSIS PIPELINE")
    print(f"Start time: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Working directory: {os.getcwd()}")

    total_steps = 6

    try:
        # Step 1: Data Preprocessing
        print_step(1, total_steps, "Data Preprocessing")
        print("Cleaning headlines, removing stopwords, filtering English text...")
        import preprocess
        preprocess.preprocess_data()

        # Step 2: Word Frequency Analysis
        print_step(2, total_steps, "Word Frequency Analysis")
        print("Counting word frequencies and generating top 20 visualization...")
        import word_frequency
        word_frequency.analyze_word_frequency()

        # Step 3: Word Cloud Generation
        print_step(3, total_steps, "Word Cloud Generation")
        print("Creating word cloud visualization...")
        import generate_wordcloud
        generate_wordcloud.generate_wordcloud()

        # Step 4: TF-IDF Topic Analysis
        print_step(4, total_steps, "Category-based TF-IDF Analysis")
        print("Analyzing distinctive words per category...")
        import topic_analysis_tfidf
        topic_analysis_tfidf.analyze_tfidf_by_category()

        # Step 5: Temporal Trend Analysis
        print_step(5, total_steps, "Temporal Trend Analysis")
        print("Analyzing word frequency trends over time...")
        import topic_analysis_temporal
        topic_analysis_temporal.analyze_temporal_trends()

        # Step 6: Word Co-occurrence Analysis
        print_step(6, total_steps, "Word Co-occurrence Analysis")
        print("Analyzing which words appear together in headlines...")
        import word_cooccurrence
        word_cooccurrence.analyze_word_cooccurrence()

        # Summary
        end_time = datetime.now()
        duration = end_time - start_time

        print_header("ANALYSIS COMPLETE!")
        print(f"End time: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Total duration: {duration}")

        print("\nGenerated outputs in 'output/' directory:")
        print("  1. cleaned_data.csv              - Preprocessed headlines")
        print("  2. word_frequencies.csv          - All word frequencies")
        print("  3. top20_words.png               - Top 20 words bar chart")
        print("  4. word_frequency_heatmap.png    - Word frequency heatmap")
        print("  5. wordcloud.png                 - Word cloud visualization")
        print("  6. tfidf_heatmap.png             - Category-based TF-IDF heatmap")
        print("  7. temporal_trend_heatmap.png    - Temporal trend heatmap")
        print("  8. cooccurrence_heatmap.png      - Word co-occurrence matrix")

        print("\nAll analysis tasks completed successfully!")
        print(f"{'='*70}\n")

        return 0

    except Exception as e:
        print(f"\n{'!'*70}")
        print(f"ERROR: Analysis pipeline failed!")
        print(f"{'!'*70}")
        print(f"Error message: {str(e)}")
        print(f"\nPlease check the error above and try again.")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    sys.exit(main())
