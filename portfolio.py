# Maths on arrays
import numpy as np
# Optimiser
from scipy.optimize import minimize

# Measure a portfolio
def stats(w, mu, cov, rf):
    # Expected return and risk
    ret, vol = w @ mu, np.sqrt(w @ cov @ w)
    # Sharpe ratio is return above the safe rate per unit of risk
    return ret, vol, (ret - rf) / vol

# Find the best weights
def optimise(mu, cov, rf=0.04, cap=0.35, goal="Max Sharpe"):
    # Number of companies
    n = len(mu)
    # Make sure the limit still allows 100% to be invested
    cap = max(cap, 1 / n)
    # Choose what to optimise
    if goal == "Max Sharpe":
        # Highest Sharpe ratio (negated because we minimise)
        f = lambda w: -stats(w, mu, cov, rf)[2]
    # Otherwise
    else:
        # Lowest risk
        f = lambda w: stats(w, mu, cov, rf)[1]
    # Start from equal weights, no short selling
    res = minimize(f, np.full(n, 1 / n), method="SLSQP", bounds=[(0, cap)] * n,
                   # All weights must add up to 100%
                   constraints={"type": "eq", "fun": lambda w: w.sum() - 1})
    # Return the best weights
    return res.x
