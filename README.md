# Stock Portfolio Optimisation Using Neural Network Return Forecasts

Portfolio Intelligence is a stock forecasting and portfolio optimisation application that uses feed-forward neural networks to predict stock returns and generate optimised portfolio allocations.  

## Features
- Retrieves historical stock data using Yahoo Finance.  
- Forecasts stock prices for the next 30 business days.  
- Trains an independent neural network for each stock.  
- Evaluates forecasts using RMSE, MAPE, and directional accuracy.  
- Optimises portfolio allocations by maximising the Sharpe ratio.  
- Analyses portfolio risk using volatility, VaR, CVaR, and maximum drawdown.  
- Provides an interactive Streamlit dashboard.

## Technologies Used
- TensorFlow / Keras
- NumPy and Pandas
- Scikit-learn
- SciPy
- yfinance
- Plotly
- Streamlit

## Files

| File           | Description                                           |
| -------------- | ----------------------------------------------------- |
| `data.py`      | Retrieves and preprocesses stock data                 |
| `model.py`     | Defines and loads neural network models               |
| `train.py`     | Trains models and generates forecasts                 |
| `portfolio.py` | Performs portfolio optimisation and risk calculations |
| `app.py`       | Runs the Streamlit dashboard                          |

## Usage

- Install the required dependencies:  pip install -r requirements.txt
- Train the models:  python train.py  
- Launch the dashboard:  streamlit run app.py

## Deployment

The application is deployed using Streamlit Community Cloud.
