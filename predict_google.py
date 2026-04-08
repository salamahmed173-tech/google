import numpy as np
import pandas as pd
import yfinance as yf
from prophet import Prophet
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import streamlit as st

st.set_page_config(page_title="Stock Prediction", layout="wide")
st.title("Google (GOOGL) Stock Price Prediction")

@st.cache_data
def load_data(ticker):
    end_date = datetime.today()
    start_date = end_date - timedelta(days=5*365)
    df = yf.download(ticker, start=start_date, end=end_date)
    return df

st.write("Fetching data from Yahoo Finance...")
ticker = 'GOOGL'
df = load_data(ticker)

if df.empty:
    st.error("Failed to fetch data from Yahoo Finance. This often happens on cloud platforms due to proxy restrictions or rate limits.")
else:
    # Handle MultiIndex columns reliably
    if isinstance(df.columns, pd.MultiIndex):
        try:
            close_data = df['Close'][ticker]
        except KeyError:
            close_data = df['Close']
    else:
        close_data = df['Close']
        
    df = df.reset_index()
    
    st.write("Last 5 days of historical data:")
    st.dataframe(df.tail())
    
    prophet_df = pd.DataFrame()
    prophet_df['ds'] = pd.to_datetime(df['Date'])
    
    # Store 'y' as 1D array to avoid shaping errors
    if isinstance(close_data, pd.DataFrame):
        prophet_df['y'] = close_data.iloc[:, 0].values
    elif isinstance(close_data, pd.Series):
        prophet_df['y'] = close_data.values
    else:
        # Fallback
        prophet_df['y'] = close_data
    
    # Drop rows where 'y' is NaN to prevent the ValueError
    prophet_df = prophet_df.dropna(subset=['y'])
    
    if len(prophet_df) < 2:
        st.error(f"Error: The dataframe has less than 2 non-NaN rows. (Valid rows found: {len(prophet_df)})")
        st.write("Raw DataFrame Output:")
        st.write(df)
    else:
        if prophet_df['ds'].dt.tz is not None:
            prophet_df['ds'] = prophet_df['ds'].dt.tz_localize(None)

        st.write("Fitting Prophet model...")
        model = Prophet(daily_seasonality=False)
        model.fit(prophet_df)
        
        st.write("Predicting next 30 days...")
        future = model.make_future_dataframe(periods=30)
        forecast = model.predict(future)
        
        st.subheader("Forecast Plot")
        fig = model.plot(forecast)
        plt.title(f"{ticker} Stock Price Prediction (1 Month)")
        plt.xlabel("Date")
        plt.ylabel("Price")
        st.pyplot(fig)
        
        historical_forecast = forecast.iloc[:len(prophet_df)]
        rmse = np.sqrt(np.mean((historical_forecast['yhat'].values - prophet_df['y'].values)**2))
        st.info(f"**In-Sample RMSE Score (Historical Fit): {rmse:.4f}**")
        
        st.subheader("Forecast for the last 5 days of next month:")
        st.dataframe(forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail(5))
