import nbformat as nbf
import os

def create_eda_notebook():
    nb = nbf.v4.new_notebook()
    
    nb.cells.append(nbf.v4.new_markdown_cell("# Task 1: Exploratory Data Analysis (EDA)\nThis notebook performs EDA on the financial news dataset."))
    
    code = """import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

news_path = '../data/raw/newsData/raw_analyst_ratings.csv'
df = pd.read_csv(news_path)
print(f"Data shape: {df.shape}")
df.head()"""
    nb.cells.append(nbf.v4.new_code_cell(code))
    
    nb.cells.append(nbf.v4.new_markdown_cell("## Headline Length Distribution"))
    code = """df['headline_len'] = df['headline'].apply(len)
plt.figure(figsize=(10, 6))
sns.histplot(df['headline_len'], bins=50)
plt.title('Headline Length Distribution')
plt.show()"""
    nb.cells.append(nbf.v4.new_code_cell(code))
    
    nb.cells.append(nbf.v4.new_markdown_cell("## Publisher Analysis"))
    code = """df['publisher'].value_counts().head(10).plot(kind='bar')
plt.title('Top 10 Publishers')
plt.show()"""
    nb.cells.append(nbf.v4.new_code_cell(code))
    
    os.makedirs('notebooks', exist_ok=True)
    with open('notebooks/eda_analysis.ipynb', 'w') as f:
        nbf.write(nb, f)

def create_quant_notebook():
    nb = nbf.v4.new_notebook()
    nb.cells.append(nbf.v4.new_markdown_cell("# Task 2: Quantitative Analysis\nTechnical indicators using TA-Lib."))
    
    code = """import pandas as pd
import talib
import matplotlib.pyplot as plt
import os

df = pd.read_csv('../data/raw/yfinance_data/Data/AAPL.csv', index_col='Date', parse_dates=True)
df['SMA_20'] = talib.SMA(df['Close'], timeperiod=20)
df['RSI'] = talib.RSI(df['Close'], timeperiod=14)

plt.figure(figsize=(12, 8))
plt.subplot(2, 1, 1)
df['Close'].plot(label='Close')
df['SMA_20'].plot(label='SMA 20')
plt.legend()
plt.subplot(2, 1, 2)
df['RSI'].plot(label='RSI')
plt.axhline(70, color='r', linestyle='--')
plt.axhline(30, color='g', linestyle='--')
plt.legend()
plt.show()"""
    nb.cells.append(nbf.v4.new_code_cell(code))
    
    with open('notebooks/quantitative_analysis.ipynb', 'w') as f:
        nbf.write(nb, f)

def create_corr_notebook():
    nb = nbf.v4.new_notebook()
    nb.cells.append(nbf.v4.new_markdown_cell("# Task 3: Correlation Analysis\nSentiment vs Stock Returns."))
    
    code = """import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv('../data/processed/NVDA_sentiment_returns.csv')
sns.scatterplot(data=df, x='sentiment', y='Return')
plt.title('NVDA: Sentiment vs Daily Return')
plt.show()

print(f"Correlation: {df['sentiment'].corr(df['Return']):.4f}")"""
    nb.cells.append(nbf.v4.new_code_cell(code))
    
    with open('notebooks/correlation_analysis.ipynb', 'w') as f:
        nbf.write(nb, f)

if __name__ == "__main__":
    create_eda_notebook()
    create_quant_notebook()
    create_corr_notebook()
    print("Notebooks created successfully.")
