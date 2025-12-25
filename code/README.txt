This project explores whether real-time market news sentiment can be used to generate profitable intraday trading signals. Using a combination of NLP models (FinBERT and VADER), high-frequency price data, and a custom strategy engine, the system produces BUY, SELL, and HOLD decisions and compares performance against a buy-and-hold baseline.
The full project includes:
Real-time news scraping
NLP sentiment scoring
Time-series merging and preprocessing
Dynamic-threshold trading strategy
Backtesting engine
Flask dashboard for visualization


HOW TO RUN:
conda create -n sentiment python=3.12
conda activate sentiment

install all required packages/lib
pip install -r requirements.txt


from code/, run: python main.py

open in : http://127.0.0.1:81
