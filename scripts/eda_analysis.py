import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from collections import Counter
import re
import os

# Set style
sns.set(style="whitegrid")

# Path to data
news_path = 'data/raw/newsData/raw_analyst_ratings.csv'
stock_data_dir = 'data/raw/yfinance_data/Data/'

def run_eda():
    print("Loading news data...")
    # Load news data - only first 1,000,000 rows if too big, or use chunking
    # But 327MB should fit in memory (approx 1-2M rows)
    try:
        df_news = pd.read_csv(news_path)
    except Exception as e:
        print(f"Error loading news data: {e}")
        return

    print(f"News data shape: {df_news.shape}")
    print(df_news.head())

    # 1. Descriptive Statistics
    df_news['headline_len'] = df_news['headline'].apply(len)
    print("\nHeadline Length Stats:")
    print(df_news['headline_len'].describe())

    # 2. Publisher Analysis
    publisher_counts = df_news['publisher'].value_counts()
    print("\nTop 10 Publishers:")
    print(publisher_counts.head(10))

    # 3. Date Analysis
    df_news['date'] = pd.to_datetime(df_news['date'], errors='coerce')
    df_news = df_news.dropna(subset=['date'])
    df_news['day_of_week'] = df_news['date'].dt.day_name()
    df_news['month'] = df_news['date'].dt.month
    df_news['hour'] = df_news['date'].dt.hour

    print("\nPublication Trends (by day of week):")
    print(df_news['day_of_week'].value_counts())

    # 4. Text Analysis (Keywords)
    def clean_text(text):
        text = text.lower()
        text = re.sub(r'[^a-z\s]', '', text)
        return text

    print("\nExtracting keywords...")
    stop_words = set(stopwords.words('english'))
    all_headlines = " ".join(df_news['headline'].astype(str).head(10000).apply(clean_text))
    words = word_tokenize(all_headlines)
    filtered_words = [w for w in words if w not in stop_words and len(w) > 3]
    word_freq = Counter(filtered_words)
    print("\nTop 20 Keywords:")
    print(word_freq.most_common(20))

    # Save summary to a file
    with open('data/eda_summary.txt', 'w') as f:
        f.write(f"News data shape: {df_news.shape}\n")
        f.write("\nHeadline Length Stats:\n")
        f.write(df_news['headline_len'].describe().to_string())
        f.write("\n\nTop 10 Publishers:\n")
        f.write(publisher_counts.head(10).to_string())
        f.write("\n\nTop 20 Keywords:\n")
        for word, count in word_freq.most_common(20):
            f.write(f"{word}: {count}\n")

if __name__ == "__main__":
    import nltk
    nltk.download('punkt')
    nltk.download('stopwords')
    nltk.download('punkt_tab')
    run_eda()
