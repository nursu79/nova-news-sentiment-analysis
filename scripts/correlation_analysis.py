import pandas as pd
import numpy as np
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import os
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr

# Initialize VADER
analyzer = SentimentIntensityAnalyzer()

def get_sentiment(text):
    if not isinstance(text, str):
        return 0
    return analyzer.polarity_scores(text)['compound']

def run_correlation_analysis():
    print("Loading data for correlation analysis...")
    news_path = 'data/raw/newsData/raw_analyst_ratings.csv'
    processed_stock_dir = 'data/processed/'
    
    # Load news data
    df_news = pd.read_csv(news_path)
    df_news['date'] = pd.to_datetime(df_news['date'], errors='coerce')
    df_news = df_news.dropna(subset=['date', 'stock'])
    
    # Standardize stock symbols in news
    df_news['stock'] = df_news['stock'].str.upper()
    
    # Add sentiment score - this might take a while on 2M rows
    # We'll samples or chunk if necessary, but let's try a subset for all 5 stocks
    target_stocks = ['AAPL', 'AMZN', 'GOOG', 'META', 'NVDA']
    df_news = df_news[df_news['stock'].isin(target_stocks)]
    
    print(f"Calculating sentiment for {len(df_news)} relevant news items...")
    df_news['sentiment'] = df_news['headline'].apply(get_sentiment)
    
    # Normalize news date to YYYY-MM-DD
    # Note: Financial news often impacts next trading day if after market
    # For now, we align by date
    df_news['date_only'] = df_news['date'].dt.date
    
    # Aggregate sentiment by stock and date
    daily_sentiment = df_news.groupby(['stock', 'date_only'])['sentiment'].mean().reset_index()
    
    results = []
    
    for symbol in target_stocks:
        stock_path = os.path.join(processed_stock_dir, f'{symbol}_indicators.csv')
        if not os.path.exists(stock_path):
            continue
            
        print(f"Analyzing correlation for {symbol}...")
        df_stock = pd.read_csv(stock_path)
        df_stock['Date'] = pd.to_datetime(df_stock['Date']).dt.date
        
        # Calculate daily returns
        df_stock['Return'] = df_stock['Close'].pct_change() * 100
        
        # Merge sentiment and returns
        symbol_sentiment = daily_sentiment[daily_sentiment['stock'] == symbol]
        merged = pd.merge(symbol_sentiment, df_stock[['Date', 'Return']], left_on='date_only', right_on='Date')
        merged = merged.dropna(subset=['sentiment', 'Return'])
        
        if len(merged) > 1:
            corr, p_value = pearsonr(merged['sentiment'], merged['Return'])
            results.append({'stock': symbol, 'correlation': corr, 'p_value': p_value, 'data_points': len(merged)})
            print(f"{symbol} Correlation: {corr:.4f} (p={p_value:.4f})")
            
            # Save merged data for visualization
            merged.to_csv(f'data/processed/{symbol}_sentiment_returns.csv', index=False)
        else:
            print(f"Not enough data points for {symbol}")

    results_df = pd.DataFrame(results)
    results_df.to_csv('data/processed/correlation_results.csv', index=False)
    print("\nOverall Correlation Results:")
    print(results_df)

if __name__ == "__main__":
    run_correlation_analysis()
