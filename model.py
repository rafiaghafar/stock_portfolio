# File paths
import os
# Maths on arrays
import numpy as np
# Tables
import pandas as pd
# Neural network library
import tensorflow as tf
# Puts numbers on a common scale
from sklearn.preprocessing import StandardScaler
# Draws tables with borders
from tabulate import tabulate

# We look back 60 days and predict 30 days ahead
LOOKBACK, HORIZON = 60, 30
# Folder where trained models are kept
MODEL_DIR = "models"

# Where one company's model and scaling are saved
def model_paths(name):
    return os.path.join(MODEL_DIR, f"{name}.keras"), os.path.join(MODEL_DIR, f"{name}.npz")

# Turn predicted returns into a table of future prices
def forecast_table(price, returns):
    # Forecast prices from the latest price
    future = price.iloc[-1] * np.exp(returns)
    # The next 30 weekdays (market holidays are not removed)
    days = pd.bdate_range(price.index[-1], periods=HORIZON + 1)[1:]
    # Table of forecast prices
    return pd.DataFrame({"Date": days, "Forecast": future})

# Forecast with the saved model, without training
def forecast_one(price):
    # Files saved by train_one
    net_file, scale_file = model_paths(price.name)
    # Load the network and the scaling numbers
    net, s = tf.keras.models.load_model(net_file), np.load(scale_file)
    # Latest 60 daily log returns, scaled as in training
    x = (np.log(price).diff().values[-LOOKBACK:] - s["x_mean"]) / s["x_scale"]
    # Predict and undo the scaling
    pred = net.predict(x[None, :], verbose=0)[0] * s["y_scale"] + s["y_mean"]
    # Table of forecast prices
    return forecast_table(price, pred)

# Print the training history of one company as a table
def print_history(name, loss):
    # The epoch whose weights were kept (lowest validation loss)
    best = loss["val_loss"].idxmin()
    # One row per epoch
    rows = [[i + 1, r["loss"], r["mae"], r["val_loss"], r["val_mae"], "<-- best" if i == best else ""]
            for i, r in loss.iterrows()]
    # Title and table
    print(f"\n{name}: training results ({len(loss)} epochs)")
    print(tabulate(rows, headers=["Epoch", "Train Loss", "Train MAE", "Val Loss", "Val MAE", ""],
                   tablefmt="fancy_outline", floatfmt=".4f"))

# Train and test one model for one company
def train_one(price):
    """Feed-forward net: last 60 daily log returns -> next 30 cumulative returns."""
    # Fix the random seed so runs are repeatable
    tf.keras.utils.set_random_seed(42)
    # Turn prices into daily log returns
    r = np.log(price).diff().dropna().values
    # Empty lists for inputs and targets
    X, y = [], []
    # Slide a window along the history
    for i in range(LOOKBACK, len(r) - HORIZON + 1):
        # Input: the previous 60 returns
        X.append(r[i - LOOKBACK:i])
        # Target: the running total of the next 30 returns
        y.append(np.cumsum(r[i:i + HORIZON]))
    # Convert both to arrays
    X, y = np.array(X), np.array(y)

    # Number of samples
    n = len(X)
    # Cut points at 70% and 85%
    a, b = int(n * 0.7), int(n * 0.85)
    # HORIZON-sized gaps stop future data leaking between the splits
    # Train, validation and test periods, in time order
    tr, va, te = slice(0, a - HORIZON), slice(a, b - HORIZON), slice(b, n)

    # Learn the scaling from training data only
    xs, ys = StandardScaler().fit(X[tr]), StandardScaler().fit(y[tr])
    # Build the feed-forward network
    net = tf.keras.Sequential([
        # Input layer
        tf.keras.layers.Input((LOOKBACK,)),
        # First hidden layer
        tf.keras.layers.Dense(64, activation="relu"),
        # Switch off 30% of neurons while training to limit overfitting
        tf.keras.layers.Dropout(0.3),
        # Second hidden layer
        tf.keras.layers.Dense(32, activation="relu"),
        # One output for each future day
        tf.keras.layers.Dense(HORIZON),
    ])
    # Adam optimiser, with a loss that tolerates outliers
    net.compile(optimizer=tf.keras.optimizers.Adam(5e-4), loss="huber", metrics=["mae"])
    # Train the network
    hist = net.fit(
        # Training data
        xs.transform(X[tr]), ys.transform(y[tr]),
        # Data used to watch for overfitting
        validation_data=(xs.transform(X[va]), ys.transform(y[va])),
        # At most 100 passes, 32 samples at a time
        epochs=100, batch_size=32, verbose=0,
        # Stop early and keep the best weights
        callbacks=[tf.keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)],
    )
    # Helper that predicts and undoes the scaling
    predict = lambda x: ys.inverse_transform(net.predict(xs.transform(x), verbose=0))

    # Test on unseen data (next-day price)
    # Predict the unseen test period
    pred = predict(X[te])
    # Price on the day before each prediction
    prev = price.values[LOOKBACK + b : LOOKBACK + n]
    # What the price really did
    actual = prev * np.exp(y[te][:, 0])
    # What the model expected
    guess = prev * np.exp(pred[:, 0])
    # Accuracy measures
    metrics = {
        # Typical size of the model's error
        "Model RMSE": np.sqrt(np.mean((actual - guess) ** 2)),
        # Average percentage error
        "MAPE %": np.mean(np.abs(actual - guess) / actual) * 100,
        # How often up or down was right
        "Direction %": np.mean(np.sign(pred[:, 0]) == np.sign(y[te][:, 0])) * 100,
    }
    # Dates that the test predictions refer to
    dates = price.index[LOOKBACK + b + 1 : LOOKBACK + n + 1]
    # Table of actual and predicted prices
    test = pd.DataFrame({"Date": dates, "Actual": actual, "Predicted": guess})

    # Forecast forward from the latest 60 days
    fc = forecast_table(price, predict(r[-LOOKBACK:][None, :])[0])
    # Save the model and scaling so it is not trained again
    os.makedirs(MODEL_DIR, exist_ok=True)
    net_file, scale_file = model_paths(price.name)
    net.save(net_file)
    np.savez(scale_file, x_mean=xs.mean_, x_scale=xs.scale_, y_mean=ys.mean_, y_scale=ys.scale_)
    # Record of the training loss
    loss = pd.DataFrame(hist.history)
    # Show it as a table
    print_history(price.name, loss)
    # Return all results
    return metrics, test, fc, loss
