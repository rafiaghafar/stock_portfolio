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
from model import train_one, forecast_one, model_paths

# Read an earlier results file, without the companies being retrained
def keep(file, retrained):
    if not os.path.exists(file):
        return []
    old = pd.read_csv(file)
    return [old[~old.Ticker.isin(retrained)]]

# Train companies that have no saved model, then forecast all of them
def run(tickers=TICKERS):
    # Get fresh prices
    prices = download_prices(tickers)
    # Companies without a saved model
    new = [t for t in prices.columns if not all(map(os.path.exists, model_paths(t)))]
    # Scores saved by earlier training
    metrics = pd.read_csv("metrics.csv", index_col=0).to_dict("index") if os.path.exists("metrics.csv") else {}
    # Places to collect results
    tests, fcs, losses = keep("tests.csv", new), [], keep("losses.csv", new)
    # Go through the companies one by one
    for t in prices.columns:
        # No saved model yet
        if t in new:
            # Show progress
            print("Training", t)
            # Train and save this company's model
            m, test, fc, loss = train_one(prices[t])
            # Keep its accuracy scores
            metrics[t] = m
            # Keep its test predictions
            tests.append(test.assign(Ticker=t))
            # Keep its training history
            losses.append(loss.assign(Ticker=t, Epoch=range(1, len(loss) + 1)))
        # Otherwise only predict
        else:
            print("Predicting", t)
            fc = forecast_one(prices[t])
        # Keep its forecast
        fcs.append(fc.assign(Ticker=t))

    # Save accuracy scores; the time stamp lets the dashboard show the last update
    summary = pd.DataFrame(metrics).T
    summary.assign(Updated=pd.Timestamp.now(tz="UTC").isoformat()).to_csv("metrics.csv")
    # Save forecasts
    pd.concat(fcs).to_csv("forecasts.csv", index=False)
    # Test predictions and training history change only after training
    if new:
        pd.concat(tests).to_csv("tests.csv", index=False)
        pd.concat(losses).to_csv("losses.csv", index=False)
    # Print a summary
    summary = summary.drop(columns="Updated", errors="ignore")
    print("\nAccuracy summary (test data, from training)")
    print(tabulate(summary, headers=["Company", *summary.columns],
                   tablefmt="fancy_outline", floatfmt=".2f"))

# Only when this file is run directly
if __name__ == "__main__":
    # Start training
    run()
