import unittest
import pandas as pd
import numpy as np
import talib
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

class TestAnalysis(unittest.TestCase):
    def setUp(self):
        self.analyzer = SentimentIntensityAnalyzer()
        self.data = pd.DataFrame({
            'Close': np.random.random(100) * 100
        })

    def test_sentiment(self):
        score = self.analyzer.polarity_scores("This is a great day!")['compound']
        self.assertGreater(score, 0)
        
    def test_sma(self):
        sma = talib.SMA(self.data['Close'], timeperiod=20)
        self.assertEqual(len(sma), 100)
        self.assertTrue(np.isnan(sma.iloc[0]))
        self.assertFalse(np.isnan(sma.iloc[-1]))

if __name__ == '__main__':
    unittest.main()
