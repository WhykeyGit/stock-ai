import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import MaxAbsScaler
import talib
import os

import config

def normalize_prices(data,ticker):
        """
        Normalizes numerical columns using Min-Max scaling.
        """
        df = data.copy()
        columns_to_normalize = [
        (ticker, 'Open'),
        (ticker, 'High'),
        (ticker, 'Low'),
        (ticker, 'Close'),
        (ticker, 'Adj Close')
    ]
        sc = MinMaxScaler(feature_range=(0,1))
        df[columns_to_normalize] = sc.fit_transform(df[columns_to_normalize])

        # Convert back to DataFrame for easier handling
        return df, sc
        
       
def daily_returns(data):
        """
        Computes daily returns for each ticker
        """
        df = data.copy()
        # Calculate returns for ALL tickers
        returns_dict = {}
        for ticker in config.TICKERS:
            returns_dict[ticker] = df[(ticker, 'Adj Close')].pct_change()
        
        # Create DataFrame from dictionary
        returns_df = pd.DataFrame(returns_dict)
        
        # Remove NaN rows (first row for each ticker)
        returns_df = returns_df.dropna()
        
        return returns_df

def normalize_returns_maxabs(returns_data):
    """
    Normalize returns while PRESERVING negative values.
    Scales to [-1, 1] range.
    """
    scaler = MaxAbsScaler()
    scaled = scaler.fit_transform(returns_data)
    
    scaled_df = pd.DataFrame(
        scaled,
        columns=returns_data.columns,
        index=returns_data.index
    )
    
    return scaled_df, scaler


def moving_average_50(data):
    """Compute 50-day moving average for each ticker."""
    df = data.copy()
    
    for ticker in config.TICKERS:
        df[(ticker, 'MA_50')] = df[(ticker, 'Adj Close')].rolling(
            window=50
        ).mean()
        df = df.dropna(subset=[(ticker, 'MA_50')])

    print(f"Dropped {len(data) - len(df)} rows with NaN values")
    return df[[(ticker, 'MA_50')
                for ticker in config.TICKERS]]

def moving_averages_200(data):
    """Compute 200-day moving average for each ticker."""
    df = data.copy()
    
    for ticker in config.TICKERS:
        df[(ticker, 'MA_200')] = df[(ticker, 'Adj Close')].rolling(
            window=200
        ).mean()
        df = df.dropna(subset=[(ticker, 'MA_200')])

    print(f"Dropped {len(data) - len(df)} rows with NaN values")
    return df[[(ticker, 'MA_200')
                for ticker in config.TICKERS]]

def macd_single_ticker(data):

    df = data.copy()
     # Calculate the 12-period EMA
    df['EMA12'] = df['Close'].ewm(span=12, adjust=False).mean()
    print(df['EMA12'].head())
    # Calculate the 26-period EMA
    df['EMA26'] = df['Close'].ewm(span=26, adjust=False).mean()
    print(df['EMA26'].head())
    # Calculate MACD (the difference between 12-period EMA and 26-period EMA)
    df['MACD'] = df['EMA12'] - df['EMA26']

    # Calculate the 9-period EMA of MACD (Signal Line)
    df['Signal_Line'] = df['MACD'].ewm(span=9, adjust=False).mean()

    df = df[['EMA12','EMA26','MACD','Signal_Line']]
    # Check for MACD and Signal Line crossovers in the last two rows
    last_row = df.iloc[-1]
    second_last_row = df.iloc[-2]
    if second_last_row['MACD'] > second_last_row['Signal_Line'] and last_row['MACD'] < last_row['Signal_Line']:
        print('Cross Below Signal Line')
    elif second_last_row['MACD'] < second_last_row['Signal_Line'] and last_row['MACD'] > last_row['Signal_Line']:
        print('Cross Above Signal Line')
    else:
        print('No Crossover')
    return df

def macd_talib(data,ticker):
    macd, signal, hist = talib.MACD(data[ticker]['Close'])

    return macd, signal, hist

def rsi_talib(data,ticker):
    rsi = talib.RSI(data[ticker]['Close'])
    return rsi

# stock_transformation.py - organized by feature type

def calculate_price_features(data, ticker):
    """Basic price-based features"""
    features = pd.DataFrame(index=data.index)
    
    # Raw prices
    # features['open'] = data[(ticker, 'Open')]
    # features['high'] = data[(ticker, 'High')]
    # features['low'] = data[(ticker, 'Low')]
    # features['close'] = data[(ticker, 'Close')]
    # features['volume'] = data[(ticker, 'Volume')]
    
    # Price spreads and ratios
    features['high_low_ratio'] = (data[(ticker, 'High')] - data[(ticker, 'Low')]) / data[(ticker, 'Low')]
    features['close_open_ratio'] = (data[(ticker, 'Close')] - data[(ticker, 'Open')]) / data[(ticker, 'Open')]
    
    return features

def calculate_technical_indicators(data, ticker):
    """Technical indicators using TA-Lib"""
    features = pd.DataFrame(index=data.index)
    close_prices = data[(ticker, 'Close')]
    
    # Momentum indicators
    features['rsi'] = talib.RSI(close_prices)
    
    # MACD
    macd, signal, hist = talib.MACD(close_prices)
    features['macd'] = macd
    features['macd_signal'] = signal
    features['macd_hist'] = hist
    
    # Stochastic
    slowk, slowd = talib.STOCH(data[(ticker, 'High')], 
                                data[(ticker, 'Low')], 
                                close_prices)
    features['stoch_k'] = slowk
    features['stoch_d'] = slowd
    
    return features

def calculate_moving_averages(data, ticker):
     """Moving average features"""
     features = pd.DataFrame(index=data.index)
     close_prices = data[(ticker, 'Close')]
    
    # Calculate MAs (but don't include as features)
     sma_50 = talib.SMA(close_prices, timeperiod=50)
     sma_200 = talib.SMA(close_prices, timeperiod=200)
    
    # Only include ratios (normalized):
     features['close_to_sma50'] = close_prices / sma_50
     features['close_to_sma200'] = close_prices / sma_200
     features['golden_cross'] = (sma_50 > sma_200).astype(int)
    # """Moving average features"""
    # features = pd.DataFrame(index=data.index)
    # close_prices = data[(ticker, 'Close')]
    
    # # Simple moving averages
    # features['sma_20'] = talib.SMA(close_prices, timeperiod=20)
    # features['sma_50'] = talib.SMA(close_prices, timeperiod=50)
    # features['sma_200'] = talib.SMA(close_prices, timeperiod=200)
    
    # # Exponential moving averages
    # features['ema_12'] = talib.EMA(close_prices, timeperiod=12)
    # features['ema_26'] = talib.EMA(close_prices, timeperiod=26)
     return features


def calculate_bollinger_bands(data, ticker):
    """Bollinger bands features"""
    features = pd.DataFrame(index=data.index)
    close_prices = data[(ticker, 'Close')]
    
    upper, middle, lower = talib.BBANDS(close_prices)
    # features['bb_upper'] = upper
    # features['bb_middle'] = middle
    # features['bb_lower'] = lower
    
    # Position within bands
    features['bb_position'] = (close_prices - lower) / (upper - lower)
    
    return features

def calculate_volatility_features(data, ticker):
    """Volatility and return features"""
    features = pd.DataFrame(index=data.index)
    close_prices = data[(ticker, 'Close')]
    
    returns = close_prices.pct_change()
    
    # Using config values
    features['volatility'] = returns.rolling(window=config.VOLATILITY_WINDOW).std() * np.sqrt(config.TRADING_DAYS_PER_YEAR)
    features['returns_5d'] = returns.rolling(window=5).mean()
    features['returns_5d_std'] = returns.rolling(window=5).std()
    
    return features

def calculate_volume_features(data, ticker):
    """Volume-based features"""
    features = pd.DataFrame(index=data.index)
    
    volume = data[(ticker, 'Volume')]
    close = data[(ticker, 'Close')]
    
    features['volume_ratio'] = volume / volume.rolling(20).mean()

#  # Calculate OBV
#     obv = talib.OBV(close, volume)
    
#     # Normalize OBV: use percentage change or rolling z-score
#     # Option A: Percentage change from 20-day moving average
#     obv_ma = obv.rolling(20).mean()
#     features['obv_ratio'] = obv / obv_ma
    
    return features

def create_derived_features(price_features, ma_features):
    """Create interaction/derived features from base features"""
    # Features already created in calculate_moving_averages
    return pd.DataFrame(index=price_features.index)

def combine_all_features(data, ticker):
    """Main function that orchestrates all feature creation"""
    # Get base features
    price_features = calculate_price_features(data, ticker)
    technical = calculate_technical_indicators(data, ticker)
    ma_features = calculate_moving_averages(data, ticker)
    bb_features = calculate_bollinger_bands(data, ticker)
    volatility = calculate_volatility_features(data, ticker)
    volume = calculate_volume_features(data, ticker)
    
    # Get derived features
    derived = create_derived_features(price_features, ma_features)
    
    # Combine all
    all_features = pd.concat([
        price_features,
        technical,
        ma_features,
        bb_features,
        volatility,
        volume,
        derived
    ], axis=1)
    
    return all_features