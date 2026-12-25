# File information
import os
# Clock
import time
# Maths
import numpy as np
# Tables
import pandas as pd
# Quick charts
import plotly.express as px
# Detailed charts
import plotly.graph_objects as go
# Web dashboard
import streamlit as st
# Our portfolio maths
from portfolio import optimise, stats

# Page title and wide layout
st.set_page_config(page_title="Portfolio Intelligence", layout="wide")
# Styling for the figure cards and headings
st.markdown("""<style>
[data-testid="stMetric"]{border-left:3px solid #D6638F;background:#FDF0F5;border-radius:6px;padding:14px 18px}
h1{letter-spacing:-.02em}
</style>""", unsafe_allow_html=True)

# Remember loaded files so pages open quickly
@st.cache_data(ttl=3600)
# Read the saved results
def load():
    # Prices
    p = pd.read_csv("prices.csv", index_col=0, parse_dates=True)
    # Scores
    m = pd.read_csv("metrics.csv", index_col=0)
    # Test results and forecasts
    rest = [pd.read_csv(f, parse_dates=["Date"]) for f in ("tests.csv", "forecasts.csv")]
    # Return everything
    return p, m, *rest, pd.read_csv("losses.csv")

# Load once
prices, metrics, tests, fcs, losses = load()
# Daily percentage returns
rets = prices.pct_change().dropna()

# Pink colour palette
PINKS = ["#B83268", "#E27AA0", "#F2AFC6", "#7A2E4D", "#D9899F", "#5E5A66", "#A9A4B0"]
# Use it for quick charts
px.defaults.color_discrete_sequence = PINKS

# Draw a chart in the house style
def show(fig):
    # Colours and text
    fig.update_layout(colorway=PINKS, font_color="#33242B")
    # Clean white background
    fig.update_layout(template="plotly_white", paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=0, r=0, t=40, b=0))
    # Put it on the page
    st.plotly_chart(fig, use_container_width=True)

# Sidebar heading
st.sidebar.title("Portfolio Intelligence")
# Menu to select the dashboard
page = st.sidebar.radio("Select dashboard",
    ["Market overview", "Price forecast", "Portfolio allocation",
     "Risk analysis"])
# Pick which companies to include
chosen = st.sidebar.multiselect("Companies", list(prices.columns), list(prices.columns))
# Show how recent the data is
st.sidebar.caption(f"Data to {prices.index[-1]:%d %b %Y}")
# Switch for automatic refresh
auto = st.sidebar.toggle("Auto update")
# How often to refresh
hours = st.sidebar.selectbox("Update every (hours)", [6, 12, 24], index=2)

# Check every ten minutes when switched on
@st.fragment(run_every=600 if auto else None)
# Refresh the data when it is old
def updater():
    # When the results were last saved
    updated = os.path.getmtime("metrics.csv")
    # Show that time
    st.caption(f"Last updated {time.strftime('%d %b %H:%M UTC', time.gmtime(updated))}")
    # Is a refresh due?
    if auto and time.time() - updated > hours * 3600:
        # Try it
        try:
            # Load the training job
            from train import run
            # Show a spinner meanwhile
            with st.spinner("Refreshing market data"):
                # Download and retrain
                run(list(prices.columns))
        # If anything fails
        except Exception as e:
            # Say so
            st.warning(f"Update failed, will retry: {e}")
            # Try again later
            return
        # Forget the old data
        st.cache_data.clear()
        # Reload the page
        st.rerun(scope="app")

# Place the updater
with st.sidebar:
    # in the sidebar
    updater()
# A portfolio needs two or more companies
if len(chosen) < 2:
    # Ask for more
    st.warning("Select at least two companies.")
    # Stop here
    st.stop()
# Page heading
st.title(page)

# First page: market overview
if page == "Market overview":
    # Four cards per row
    cols = st.columns(4)
    # One card per company
    for i, t in enumerate(chosen):
        # Its price history
        s = prices[t]
        # Latest price and daily change
        cols[i % 4].metric(t, f"${s.iloc[-1]:,.2f}", f"{s.iloc[-1] / s.iloc[-2] - 1:+.2%}")
    # Compare growth of 100 dollars
    show(px.line(prices[chosen] / prices[chosen].iloc[0] * 100, title="Growth of $100"))
# Second page: risk
elif page == "Risk analysis":
    # Returns of the chosen companies
    R = rets[chosen]
    # Growth over time
    wealth = (1 + R).cumprod()
    # Fall from the highest point so far
    dd = wealth / wealth.cummax() - 1
    # The worst 5% daily return threshold
    var = R.quantile(0.05)
    # Risk summary table
    table = pd.DataFrame({"Annual volatility %": R.std() * np.sqrt(252) * 100,
                          # Loss level for a bad day
                          "1-day VaR 95% (loss %)": -var * 100,
                          # Average loss on the worst days
                          "Average loss beyond VaR %": -R[R <= var].mean() * 100,
                          # Largest fall
                          "Worst drawdown %": dd.min() * 100}).round(2)
    # Show the table
    st.dataframe(table, use_container_width=True)
# Third page: forecasts
elif page == "Price forecast":
    # Latest prices
    now = prices[chosen].iloc[-1]
    # Price expected in 30 days
    pred = fcs.groupby("Ticker").Forecast.last()[chosen]
    # Put them side by side
    summary = pd.DataFrame({"Latest price": now, "Predicted price (30 days)": pred,
                            "Predicted return %": (pred / now - 1) * 100}).round(2)
    # Best outlook first
    summary = summary.sort_values("Predicted return %", ascending=False)
    # Show the table
    st.dataframe(summary, use_container_width=True)
    # Let the user save it
    st.download_button("Download forecasts", summary.to_csv(), "forecasts_summary.csv")
    # Choose one company
    t = st.selectbox("Company detail", chosen)
    # Its forecast
    f = fcs[fcs.Ticker == t]
    # Headline figure
    st.metric(f"{t} 30-day outlook", f"${f.Forecast.iloc[-1]:,.2f}",
              f"{f.Forecast.iloc[-1] / prices[t].iloc[-1] - 1:+.2%}")
    # Last 250 trading days
    past = prices[t].tail(250)
    # History line
    fig = go.Figure([go.Scatter(x=past.index, y=past, name="History"),
                     go.Scatter(x=f.Date, y=f.Forecast, name="Forecast", line=dict(dash="dash"))])
    # Days ahead
    h = np.arange(1, len(f) + 1)
    # Uncertainty grows with time
    band = 1.28 * rets[t].tail(250).std() * np.sqrt(h)
    # Upper edge
    fig.add_scatter(x=f.Date, y=f.Forecast * np.exp(band), line=dict(width=0), showlegend=False)
    # Shaded area down to the lower edge
    fig.add_scatter(x=f.Date, y=f.Forecast * np.exp(-band), line=dict(width=0), fill="tonexty",
                    fillcolor="rgba(214,99,143,.15)", name="Approximate 80% range")
    # Chart title
    fig.update_layout(title="Next 30 trading days")
    # Show the chart
    show(fig)
# Last page: allocation
else:
    # Fixed settings for the client view
    goal, cap, rf, blend = "Max Sharpe", 0.35, 0.04, 0.2
    # Returns of the chosen companies
    R = rets[chosen]

    # Amount to invest
    amount = st.number_input("Investment (USD)", 100, 10_000_000, 10_000, 500)
    # 30-day forecasts
    last = fcs.groupby("Ticker").Forecast.last()
    # Turn them into yearly returns
    nn = (last[chosen] / prices[chosen].iloc[-1]) ** (252 / 30) - 1
    # Blend history (80%) with the forecast (20%)
    mu = ((1 - blend) * R.mean() * 252 + blend * nn.clip(-0.5, 0.5)).values
    # Yearly covariance, how stocks move together
    cov = R.cov().values * 252
    # Find the best weights
    w = optimise(mu, cov, rf, cap, goal)
    # Measure that portfolio
    ret, vol, sh = stats(w, mu, cov, rf)
    # Three headline figures
    k = st.columns(3)
    # Return
    k[0].metric("Expected annual return", f"{ret:.1%}")
    # Risk
    k[1].metric("Annual volatility", f"{vol:.1%}")
    # Sharpe ratio
    k[2].metric("Sharpe ratio", f"{sh:.2f}")
    # Allocation table
    table = pd.DataFrame({"Company": chosen, "Weight %": (w * 100).round(1),
                          "Amount USD": (w * amount).round(2)})
    # Allocation pie chart
    show(px.pie(table, names="Company", values="Weight %", hole=0.6,
                title="Recommended allocation"))
    # Show the table
    st.dataframe(table, hide_index=True, use_container_width=True)
    # Let the user save it
    st.download_button("Download allocation", table.to_csv(index=False), "allocation.csv")

# Disclaimer
st.sidebar.caption("Forecasts are estimates, not investment advice.")
