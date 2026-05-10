import pandas as pd
import numpy as np
import talib
import os
import matplotlib.pyplot as plt
import seaborn as sns

def load_stock_data(filepath):
    df = pd.read_csv(filepath)
    df['Date'] = pd.to_datetime(df['Date'])
    df.set_index('Date', inplace=True)
    return df

def compute_indicators(df):
    # Moving Averages
    df['SMA_20'] = talib.SMA(df['Close'], timeperiod=20)
    df['EMA_20'] = talib.EMA(df['Close'], timeperiod=20)
    
    # RSI
    df['RSI'] = talib.RSI(df['Close'], timeperiod=14)
    
    # MACD
    macd, macdsignal, macdhist = talib.MACD(df['Close'], fastperiod=12, slowperiod=26, signalperiod=9)
    df['MACD'] = macd
    df['MACD_signal'] = macdsignal
    df['MACD_hist'] = macdhist
    
    return df

def run_quantitative_analysis():
    stock_dir = 'data/raw/yfinance_data/Data/'
    stocks = ['AAPL', 'AMZN', 'GOOG', 'META', 'NVDA']
    
    for symbol in stocks:
        filepath = os.path.join(stock_dir, f'{symbol}.csv')
        if not os.path.exists(filepath):
            print(f"File not found: {filepath}")
            continue
            
        print(f"Processing {symbol}...")
        df = load_stock_data(filepath)
        df = compute_indicators(df)
        
        # Save results
        output_dir = 'data/processed/'
        os.makedirs(output_dir, exist_ok=True)
        df.to_csv(os.path.join(output_dir, f'{symbol}_indicators.csv'))
        
        print(f"Saved {symbol} indicators. Head:")
        print(df[['Close', 'SMA_20', 'RSI', 'MACD']].tail())

if __name__ == "__main__":
    run_quantitative_analysis()
