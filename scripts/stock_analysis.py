import pandas as pd
import talib
import matplotlib.pyplot as plt
import os
import seaborn as sns

# Set style
sns.set(style="whitegrid")

def generate_stock_indicators(symbol):
    print(f"Processing stock data for {symbol}...")
    file_path = f'data/raw/yfinance_data/Data/{symbol}.csv'
    
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        return

    df = pd.read_csv(file_path, index_col='Date', parse_dates=True)
    
    # Compute Indicators
    df['SMA_20'] = talib.SMA(df['Close'], timeperiod=20)
    df['EMA_20'] = talib.EMA(df['Close'], timeperiod=20)
    df['RSI'] = talib.RSI(df['Close'], timeperiod=14)
    df['MACD'], df['MACD_signal'], df['MACD_hist'] = talib.MACD(df['Close'], fastperiod=12, slowperiod=26, signalperiod=9)

    # Visualization
    os.makedirs('data/processed/plots', exist_ok=True)
    
    plt.figure(figsize=(14, 10))
    
    # Price and Moving Averages
    plt.subplot(3, 1, 1)
    df['Close'].plot(label='Close Price', alpha=0.8)
    df['SMA_20'].plot(label='SMA 20', linestyle='--')
    df['EMA_20'].plot(label='EMA 20', linestyle=':')
    plt.title(f'{symbol} Stock Price & Moving Averages', fontsize=15)
    plt.ylabel('Price (USD)')
    plt.legend()
    
    # RSI
    plt.subplot(3, 1, 2)
    df['RSI'].plot(label='RSI', color='purple')
    plt.axhline(70, color='red', linestyle='--', alpha=0.5)
    plt.axhline(30, color='green', linestyle='--', alpha=0.5)
    plt.title(f'{symbol} Relative Strength Index (RSI)', fontsize=15)
    plt.ylabel('RSI Score')
    plt.ylim(0, 100)
    
    # MACD
    plt.subplot(3, 1, 3)
    df['MACD'].plot(label='MACD', color='blue')
    df['MACD_signal'].plot(label='Signal Line', color='orange')
    plt.bar(df.index, df['MACD_hist'], label='MACD Histogram', color='gray', alpha=0.3)
    plt.title(f'{symbol} MACD', fontsize=15)
    plt.ylabel('MACD Value')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(f'data/processed/plots/{symbol}_technical_indicators.png')
    plt.close()
    print(f"Technical indicator plots saved for {symbol}")

if __name__ == "__main__":
    # Process a few examples
    for ticker in ['AAPL', 'AMZN', 'GOOG']:
        generate_stock_indicators(ticker)
