# Library that fetches market data from Yahoo Finance
import yfinance as yf

# The companies we study
TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "JPM",
           "META", "AMD", "NFLX", "PLTR", "TSLA"]

# Download daily prices, seven years by default
def download_prices(tickers=TICKERS, period="7y"):
    # Keep only closing prices, adjusted for splits and dividends
    df = yf.download(tickers, period=period, auto_adjust=True, progress=False)["Close"]
    # Drop empty tickers, fill small gaps, keep shared dates
    df = df.dropna(axis=1, how="all").ffill().dropna()
    # Stop if fewer than two companies came through
    if df.empty or df.shape[1] < 2:
        # Explain the problem to the user
        raise RuntimeError("Download failed. Wait a minute and run again.")
    # Save the dataset so it can be checked or shared
    df.to_csv("prices.csv")
    # Hand the price table back
    return df
