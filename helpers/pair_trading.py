"""
Pair trading helper functions.
"""
import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import adfuller
from sklearn.linear_model import LinearRegression


def prepare_data(csv_path='data/all_stocks_5yr.csv', tail_days=None):
    """
    Loads and prepares stock price data from CSV file.
    
    Parameters:
        csv_path (str): Path to the CSV file containing stock data.
        tail_days (int, optional): If provided, selects only the last N days of data.

    Returns:
        pd.DataFrame: Pivoted DataFrame with dates as index, stock names as columns,
                      and close prices as values. NaN columns are removed.
    """
    # Load data
    df = pd.read_csv(csv_path)
    
    # Convert date to datetime
    df['date'] = pd.to_datetime(df['date'])
    
    # Sort by Name and date
    df = df.sort_values(['Name', 'date'])
    
    # Pivot data: dates as index, stock names as columns, close prices as values
    price_data = df.pivot(index='date', columns='Name', values='close')
    
    # If tail_days is specified, take only the last N days
    if tail_days and isinstance(tail_days, int):
        price_data = price_data.tail(tail_days)

    # Remove columns with NaN values
    price_data = price_data.dropna(axis=1)
    
    return price_data


def find_highly_correlated_pairs(data, correlation_threshold=0.80):
    """
    Finds pairs of stocks with correlation above the specified threshold.
    
    Parameters:
        data (pd.DataFrame): DataFrame with stock prices, where columns are stock names.
        correlation_threshold (float): Minimum correlation value to include a pair (default: 0.80).
    
    Returns:
        pd.DataFrame: DataFrame with columns 'Stock_A', 'Stock_B', and 'Correlazione',
                      sorted by correlation in descending order.
    """
    # Calculate correlation matrix
    correlation_matrix = data.corr()
    
    highly_correlated_pairs = []
    stocks = correlation_matrix.columns
    
    for i in range(len(stocks)):
        for j in range(i+1, len(stocks)):
            corr_value = correlation_matrix.iloc[i, j]
            if corr_value > correlation_threshold:
                highly_correlated_pairs.append({
                    'Stock_A': stocks[i],
                    'Stock_B': stocks[j],
                    'Correlazione': corr_value
                })
    
    corr_df = pd.DataFrame(highly_correlated_pairs).sort_values(
        'Correlazione', ascending=False
    )
    
    return corr_df


def test_cointegration(pairs_df, price_data, p_value_threshold=0.05):
    """
    Tests pairs for cointegration using linear regression and ADF test on residuals.
    Returns only cointegrated pairs (p-value < threshold).
    
    Parameters:
        pairs_df (pd.DataFrame): DataFrame with columns 'Stock_A' and 'Stock_B'.
        price_data (pd.DataFrame): DataFrame with stock prices, where columns are stock names.
        p_value_threshold (float): Maximum p-value to consider a pair cointegrated (default: 0.05).
    
    Returns:
        pd.DataFrame: DataFrame with cointegrated pairs, including columns:
                      'Stock_A', 'Stock_B', 'BETA', 'ALPHA', 'ADF_Statistic', 'p_value', 
                      and original correlation if present.
    """
    cointegrated_pairs = []
    
    for idx, row in pairs_df.iterrows():
        stock_a = row['Stock_A']
        stock_b = row['Stock_B']
        
        # Get price series for both stocks
        S_A = price_data[stock_a]
        S_B = price_data[stock_b]
        
        # Remove NaN values (align both series)
        valid_idx = S_A.notna() & S_B.notna()
        S_A_clean = S_A[valid_idx]
        S_B_clean = S_B[valid_idx]
        
        if len(S_A_clean) < 30:  # Need minimum data points
            continue
        
        # Linear regression: Price_A = β * Price_B + α
        model = LinearRegression()
        X = S_B_clean.values.reshape(-1, 1)  # Price_B (independent variable)
        y = S_A_clean.values  # Price_A (dependent variable)
        model.fit(X, y)
        
        # Get parameters
        BETA = model.coef_[0]  # Hedge Ratio
        ALPHA = model.intercept_  # Intercept
        
        # Calculate predicted price
        predicted_price_A = BETA * S_B_clean + ALPHA
        
        # Calculate RESIDUALS (the spread)
        RESIDUALS = S_A_clean - predicted_price_A
        
        # ADF test on residuals
        adf_result = adfuller(RESIDUALS.dropna())
        adf_statistic = adf_result[0]
        p_value = adf_result[1]
        
        # Only include cointegrated pairs
        if p_value < p_value_threshold:
            pair_info = {
                'Stock_A': stock_a,
                'Stock_B': stock_b,
                'BETA': BETA,
                'ALPHA': ALPHA,
                'ADF_Statistic': adf_statistic,
                'p_value': p_value
            }
            
            # Include correlation if it exists in the original DataFrame
            if 'Correlazione' in row:
                pair_info['Correlazione'] = row['Correlazione']
            
            cointegrated_pairs.append(pair_info)
    
    cointegrated_df = pd.DataFrame(cointegrated_pairs)
    
    # Sort by p_value (lower is better)
    if len(cointegrated_df) > 0:
        cointegrated_df = cointegrated_df.sort_values('p_value', ascending=True)
    
    return cointegrated_df
