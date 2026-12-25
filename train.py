# Hide TensorFlow's technical messages (must come before TensorFlow loads)
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
# Tables
import pandas as pd
# Draws tables with borders
from tabulate import tabulate
# Our download function and company list
from data import download_prices, TICKERS
# Our model
from model import train_one

# Run the whole training job
def run(tickers=TICKERS):
    # Get fresh prices
    prices = download_prices(tickers)
    # Places to collect results
    metrics, tests, fcs, losses = {}, [], [], []
    # Go through the companies one by one
    for t in prices.columns:
        # Show progress
        print("Training", t)
        # Train this company's model
        m, test, fc, loss = train_one(prices[t])
        # Keep its accuracy scores
        metrics[t] = m
        # Keep its test predictions
        tests.append(test.assign(Ticker=t))
        # Keep its forecast
        fcs.append(fc.assign(Ticker=t))
        # Keep its training history
        losses.append(loss.assign(Ticker=t, Epoch=range(1, len(loss) + 1)))

    # Save accuracy scores
    pd.DataFrame(metrics).T.to_csv("metrics.csv")
    # Save test predictions
    pd.concat(tests).to_csv("tests.csv", index=False)
    # Save forecasts
    pd.concat(fcs).to_csv("forecasts.csv", index=False)
    # Save training history
    pd.concat(losses).to_csv("losses.csv", index=False)
    # Print a summary
    summary = pd.DataFrame(metrics).T
    print("\nAccuracy summary (test data)")
    print(tabulate(summary, headers=["Company", *summary.columns],
                   tablefmt="fancy_outline", floatfmt=".2f"))

# Only when this file is run directly
if __name__ == "__main__":
    # Start training
    run()
