import numpy as np
import pandas as pd
import yfinance as yf
from prophet import Prophet
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

def main():
    print("Fetching data from Yahoo Finance...")
    ticker = 'GOOGL'
    end_date = datetime.today()
    start_date = end_date - timedelta(days=5*365)
    
    df = yf.download(ticker, start=start_date, end=end_date)
    
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)
        
    df = df.reset_index()
    
    prophet_df = pd.DataFrame()
    prophet_df['ds'] = pd.to_datetime(df['Date'])
    
    # Handle potentially varied column names depending on yfinance version
    if 'Close' in df.columns:
        prophet_df['y'] = df['Close']
    elif 'Adj Close' in df.columns:
        prophet_df['y'] = df['Adj Close']
    else:
        print("Available columns:", df.columns)
        prophet_df['y'] = df.iloc[:, 1] # Fallback to first data column
    
    if prophet_df['ds'].dt.tz is not None:
        prophet_df['ds'] = prophet_df['ds'].dt.tz_localize(None)

    print("Fitting Prophet model...")
    model = Prophet(daily_seasonality=False)
    model.fit(prophet_df)
    
    print("Predicting next 30 days...")
    future = model.make_future_dataframe(periods=30)
    forecast = model.predict(future)
    
    fig = model.plot(forecast)
    plt.title(f"{ticker} Stock Price Prediction (1 Month)")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.savefig('prediction_plot.png')
    print("Plot saved to prediction_plot.png")
    
    historical_forecast = forecast.iloc[:len(prophet_df)]
    rmse = np.sqrt(np.mean((historical_forecast['yhat'].values - prophet_df['y'].values)**2))
    print(f"\nIn-Sample RMSE Score (Historical Fit): {rmse:.4f}")
    
    print("\nForecast for the last 5 days of next month:")
    print(forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail(5).to_string(index=False))

if __name__ == "__main__":
    main()
