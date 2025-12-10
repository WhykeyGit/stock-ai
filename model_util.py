import numpy as np
import pandas as pd
import talib
import stock_transformation as st

def prepare_features_for_rf(data, ticker):
    """
    Prepare all features for Random Forest based on your project structure
    """
    features = pd.DataFrame(index=data.index)
    
    # 1. Raw Price Data (you already have)
    features['open'] = data[(ticker, 'Open')]
    features['high'] = data[(ticker, 'High')]
    features['low'] = data[(ticker, 'Low')]
    features['close'] = data[(ticker, 'Close')]
    features['volume'] = data[(ticker, 'Volume')]
    
    # 2. Technical Indicators (use TA-Lib)
    # RSI - momentum indicator
    features['rsi'] = talib.RSI(data[(ticker, 'Close')])
    
    # MACD - all three components are valuable
    macd, signal, hist = talib.MACD(data[(ticker, 'Close')])
    features['macd'] = macd
    features['macd_signal'] = signal
    features['macd_hist'] = hist  # YES, include this!
    
    # Moving Averages (you have functions for these)
    features['sma_50'] = talib.SMA(data[(ticker, 'Close')], timeperiod=50)
    features['sma_200'] = talib.SMA(data[(ticker, 'Close')], timeperiod=200)
    
    # Bollinger Bands
    upper, middle, lower = talib.BBANDS(data[(ticker, 'Close')])
    features['bb_upper'] = upper
    features['bb_middle'] = middle
    features['bb_lower'] = lower
    
    # Stochastic
    slowk, slowd = talib.STOCH(data[(ticker, 'High')], 
                                data[(ticker, 'Low')], 
                                data[(ticker, 'Close')])
    features['stoch_k'] = slowk
    features['stoch_d'] = slowd
    
    # 3. Price Ratios (from research)
    features['high_low_ratio'] = (data[(ticker, 'High')] - data[(ticker, 'Low')]) / data[(ticker, 'Low')]
    features['close_open_ratio'] = (data[(ticker, 'Close')] - data[(ticker, 'Open')]) / data[(ticker, 'Open')]
    
    # 4. Volatility (from your config)
    returns = data[(ticker, 'Close')].pct_change()
    features['volatility'] = returns.rolling(window=21).std() * np.sqrt(252)
    features['returns_5d'] = returns.rolling(window=5).mean()
    
    # 5. Price Position Indicators
    features['close_to_sma50'] = data[(ticker, 'Close')] / features['sma_50']
    features['close_to_sma200'] = data[(ticker, 'Close')] / features['sma_200']
    
    # 6. Volume indicators
    features['volume_ratio'] = data[(ticker, 'Volume')] / data[(ticker, 'Volume')].rolling(20).mean()
    
    # Create target variable (1 if price goes up, 0 if down)
    features['target'] = (data[(ticker, 'Close')].shift(-1) > data[(ticker, 'Close')]).astype(int)
    
    # Drop NaN values
    features = features.dropna()
    
    return features