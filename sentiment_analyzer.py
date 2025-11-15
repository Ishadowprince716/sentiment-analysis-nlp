"""sentiment_analyzer.py
Core sentiment analysis implementation using NLTK and TextBlob
"""

import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
from textblob import TextBlob
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import re

# Download required NLTK data
try:
    nltk.data.find('vader_lexicon')
except LookupError:
    nltk.download('vader_lexicon')
    nltk.download('punkt')
    nltk.download('stopwords')

class SentimentAnalyzer:
    """
    A comprehensive sentiment analysis class using multiple approaches
    """
    
    def __init__(self):
        self.sia = SentimentIntensityAnalyzer()
        self.stopwords = set(nltk.corpus.stopwords.words('english'))
    
    def clean_text(self, text):
        """
        Clean and preprocess text
        """
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove mentions and hashtags
        text = re.sub(r'\@\w+|\#', '', text)
        
        # Remove special characters and numbers
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        return text
    
    def analyze_vader(self, text):
        """
        Analyze sentiment using VADER (Valence Aware Dictionary and sEntiment Reasoner)
        Returns: dict with neg, neu, pos, compound scores
        """
        cleaned_text = self.clean_text(text)
        scores = self.sia.polarity_scores(cleaned_text)
        
        # Determine sentiment category
        if scores['compound'] >= 0.05:
            sentiment = 'Positive'
        elif scores['compound'] <= -0.05:
            sentiment = 'Negative'
        else:
            sentiment = 'Neutral'
        
        return {
            'sentiment': sentiment,
            'scores': scores,
            'method': 'VADER'
        }
    
    def analyze_textblob(self, text):
        """
        Analyze sentiment using TextBlob
        Returns: dict with polarity and subjectivity
        """
        cleaned_text = self.clean_text(text)
        blob = TextBlob(cleaned_text)
        polarity = blob.sentiment.polarity
        subjectivity = blob.sentiment.subjectivity
        
        # Determine sentiment category
        if polarity > 0:
            sentiment = 'Positive'
        elif polarity < 0:
            sentiment = 'Negative'
        else:
            sentiment = 'Neutral'
        
        return {
            'sentiment': sentiment,
            'polarity': polarity,
            'subjectivity': subjectivity,
            'method': 'TextBlob'
        }
    
    def analyze_combined(self, text):
        """
        Combine both VADER and TextBlob for more robust analysis
        """
        vader_result = self.analyze_vader(text)
        textblob_result = self.analyze_textblob(text)
        
        # Weighted average (VADER is more reliable for short texts)
        vader_score = vader_result['scores']['compound']
        textblob_score = textblob_result['polarity']
        
        combined_score = (vader_score * 0.6) + (textblob_score * 0.4)
        
        if combined_score >= 0.05:
            final_sentiment = 'Positive'
        elif combined_score <= -0.05:
            final_sentiment = 'Negative'
        else:
            final_sentiment = 'Neutral'
        
        return {
            'sentiment': final_sentiment,
            'combined_score': combined_score,
            'vader': vader_result,
            'textblob': textblob_result,
            'method': 'Combined'
        }
    
    def analyze_batch(self, texts, method='combined'):
        """
        Analyze multiple texts at once
        Returns: list of results
        """
        results = []
        
        for text in texts:
            if method == 'vader':
                result = self.analyze_vader(text)
            elif method == 'textblob':
                result = self.analyze_textblob(text)
            else:
                result = self.analyze_combined(text)
            
            results.append({
                'text': text[:100] + '...' if len(text) > 100 else text,
                'result': result
            })
        
        return results
    
    def visualize_results(self, results, save_path='sentiment_distribution.png'):
        """
        Create visualizations of sentiment analysis results
        """
        sentiments = [r['result']['sentiment'] for r in results]
        sentiment_counts = Counter(sentiments)
        
        # Create figure with subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Pie chart
        colors = ['#2ecc71', '#e74c3c', '#95a5a6']
        ax1.pie(sentiment_counts.values(), 
                labels=sentiment_counts.keys(),
                autopct='%1.1f%%',
                colors=colors,
                startangle=90)
        ax1.set_title('Sentiment Distribution', fontsize=14, fontweight='bold')
        
        # Bar chart
        ax2.bar(sentiment_counts.keys(), 
                sentiment_counts.values(),
                color=colors)
        ax2.set_title('Sentiment Counts', fontsize=14, fontweight='bold')
        ax2.set_ylabel('Count')
        ax2.set_xlabel('Sentiment')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Visualization saved to {save_path}")
        
        return fig
    
    def get_statistics(self, results):
        """
        Calculate statistics from analysis results
        """
        sentiments = [r['result']['sentiment'] for r in results]
        sentiment_counts = Counter(sentiments)
        total = len(sentiments)
        
        stats = {
            'total_analyzed': total,
            'positive_count': sentiment_counts.get('Positive', 0),
            'negative_count': sentiment_counts.get('Negative', 0),
            'neutral_count': sentiment_counts.get('Neutral', 0),
            'positive_percentage': (sentiment_counts.get('Positive', 0) / total) * 100,
            'negative_percentage': (sentiment_counts.get('Negative', 0) / total) * 100,
            'neutral_percentage': (sentiment_counts.get('Neutral', 0) / total) * 100
        }
        
        return stats


def main():
    """
    Example usage of SentimentAnalyzer
    """
    # Initialize analyzer
    analyzer = SentimentAnalyzer()
    
    # Sample texts
    sample_texts = [
        "I love this product! It's amazing and works perfectly.",
        "This is the worst experience I've ever had. Terrible service.",
        "The product is okay. Nothing special but not bad either.",
        "Absolutely fantastic! Highly recommend to everyone!",
        "Disappointed with the quality. Would not buy again.",
        "It's decent for the price. Does what it's supposed to do."
    ]
    
    print("\n" + "="*60)
    print("SENTIMENT ANALYSIS DEMONSTRATION")
    print("="*60 + "\n")
    
    # Analyze each text
    for i, text in enumerate(sample_texts, 1):
        print(f"\nText {i}: {text}")
        result = analyzer.analyze_combined(text)
        print(f"Sentiment: {result['sentiment']}")
        print(f"Combined Score: {result['combined_score']:.4f}")
        print(f"VADER Compound: {result['vader']['scores']['compound']:.4f}")
        print(f"TextBlob Polarity: {result['textblob']['polarity']:.4f}")
    
    # Batch analysis
    print("\n" + "="*60)
    print("BATCH ANALYSIS RESULTS")
    print("="*60 + "\n")
    
    results = analyzer.analyze_batch(sample_texts)
    stats = analyzer.get_statistics(results)
    
    print(f"Total Texts Analyzed: {stats['total_analyzed']}")
    print(f"Positive: {stats['positive_count']} ({stats['positive_percentage']:.1f}%)")
    print(f"Negative: {stats['negative_count']} ({stats['negative_percentage']:.1f}%)")
    print(f"Neutral: {stats['neutral_count']} ({stats['neutral_percentage']:.1f}%)")
    
    # Create visualization
    analyzer.visualize_results(results)
    
    print("\n✓ Analysis complete!")


if __name__ == "__main__":
    main()