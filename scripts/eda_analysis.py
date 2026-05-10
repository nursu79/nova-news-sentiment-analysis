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

    # 5. Visualization
    print("\nGenerating visualizations...")
    os.makedirs('data/processed/plots', exist_ok=True)

    # Headline Length Distribution
    plt.figure(figsize=(10, 6))
    plt.hist(df_news['headline_len'].values, bins=50, color='teal', alpha=0.7, edgecolor='black')
    plt.title('Headline Length Distribution', fontsize=15)
    plt.xlabel('Character Count', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.savefig('data/processed/plots/headline_length_dist.png')
    plt.close()

    # Publisher Analysis
    plt.figure(figsize=(12, 6))
    top_publishers = publisher_counts.head(10)
    plt.bar(top_publishers.index.astype(str).values, top_publishers.values, color='skyblue')
    plt.title('Top 10 Most Active Publishers', fontsize=15)
    plt.xlabel('Publisher', fontsize=12)
    plt.ylabel('Article Count', fontsize=12)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('data/processed/plots/top_publishers.png')
    plt.close()

    # Time Series Analysis
    # Daily trend
    df_news['date_only'] = df_news['date'].dt.date
    daily_counts = df_news['date_only'].value_counts().sort_index()
    plt.figure(figsize=(14, 7))
    plt.plot(daily_counts.index.values, daily_counts.values, color='orange')
    plt.title('Publication Volume Over Time (Daily)', fontsize=15)
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Number of Articles', fontsize=12)
    plt.savefig('data/processed/plots/publication_volume_daily.png')
    plt.close()

    # Hourly trend
    hourly_counts = df_news['hour'].value_counts().sort_index()
    plt.figure(figsize=(10, 6))
    plt.bar(hourly_counts.index.values.astype(str), hourly_counts.values, color='green', alpha=0.6)
    plt.title('Publication Volume by Hour of Day', fontsize=15)
    plt.xlabel('Hour (24h format)', fontsize=12)
    plt.ylabel('Article Count', fontsize=12)
    plt.savefig('data/processed/plots/publication_volume_hourly.png')
    plt.close()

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
    
    print("EDA completed and plots saved in data/processed/plots/")

if __name__ == "__main__":
    import nltk
    # Only download if not already present to avoid network calls if possible
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt')
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        nltk.download('stopwords')
    try:
        nltk.data.find('tokenizers/punkt_tab')
    except LookupError:
        nltk.download('punkt_tab')
        
    run_eda()
