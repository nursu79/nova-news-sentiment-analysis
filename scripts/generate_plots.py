import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set style
plt.style.use('ggplot')
sns.set_palette("viridis")

# Path to data
news_path = 'data/raw/newsData/raw_analyst_ratings.csv'
output_dir = '/home/sumeyaks/.gemini/antigravity/brain/a9c7ac87-d191-4800-9009-e9a1ecbbd4f9/plots/'
os.makedirs(output_dir, exist_ok=True)

def generate_plots():
    df = pd.read_csv(news_path)
    
    # 1. Headline Length Distribution
    df['headline_len'] = df['headline'].apply(len)
    plt.figure(figsize=(12, 6))
    sns.histplot(df['headline_len'], bins=50, kde=True, color='teal')
    plt.title('Headline Character Length Distribution', fontsize=15)
    plt.xlabel('Length (characters)')
    plt.ylabel('Frequency')
    plt.savefig(os.path.join(output_dir, 'headline_len_dist.png'))
    plt.close()

    # 2. Top Publishers
    plt.figure(figsize=(12, 6))
    df['publisher'].value_counts().head(10).plot(kind='barh', color='skyblue')
    plt.title('Top 10 Most Active Publishers', fontsize=15)
    plt.xlabel('Article Count')
    plt.gca().invert_yaxis()
    plt.savefig(os.path.join(output_dir, 'top_publishers.png'))
    plt.close()

    # 3. Publication Trends (Day of week)
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df = df.dropna(subset=['date'])
    df['day'] = df['date'].dt.day_name()
    day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    
    plt.figure(figsize=(12, 6))
    sns.countplot(data=df, x='day', order=day_order, palette='magma')
    plt.title('Published Article Volume by Day of Week', fontsize=15)
    plt.xlabel('Day of the Week')
    plt.ylabel('Number of Articles')
    plt.savefig(os.path.join(output_dir, 'daily_volume.png'))
    plt.close()

    print(f"Plots saved to {output_dir}")

if __name__ == "__main__":
    generate_plots()
