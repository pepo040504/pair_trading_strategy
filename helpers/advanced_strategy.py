"""
Advanced pair trading strategy with rolling parameters and exponential weighting.
"""
import pandas as pd
import numpy as np
from tqdm import tqdm
from helpers.pair_trading import find_highly_correlated_pairs, test_cointegration

def exponential_rolling_backtest(
    price_data,
    initial_training_days,
    pair_refresh_period,
    num_top_pairs,
    max_days_in_position,
    correlation_threshold=0.90,
    p_value_threshold=0.05,
    entry_threshold=1.5,
    exit_threshold=0.0,
    ewm_span=None
):
    """
    Performs a backtest using a rolling window with exponential weighting.
    - Finds top cointegrated pairs periodically.
    - For each day, calculates alpha, beta, and spread stats on a rolling window of past data.
    - Generates trading signals based on the z-score of the spread.
    - Tracks open positions and enforces a maximum holding period.

    Parameters:
        price_data (pd.DataFrame): DataFrame of stock prices.
        initial_training_days (int): 'x', window size for rolling calculations and initial pair finding.
        pair_refresh_period (int): 'm', how often (in days) to re-select the top cointegrated pairs.
        num_top_pairs (int): 'p', the number of top pairs to trade.
        max_days_in_position (int): 't', max holding period for any trade.
        correlation_threshold (float): Minimum correlation for pair consideration.
        p_value_threshold (float): P-value for cointegration test.
        entry_threshold (float): Z-score level to enter a trade.
        exit_threshold (float): Z-score level to exit a trade.
        ewm_span (int, optional): The span for the Exponentially Weighted Moving Average.
                                  Defaults to `initial_training_days`.

    Returns:
        dict: A dictionary containing final performance statistics.
    """
    if ewm_span is None:
        ewm_span = initial_training_days

    total_days = len(price_data)
    trades = []
    open_positions = {}  # {('A', 'B'): {'entry_date': date, 'direction': 'long'/'short', 'entry_price_A': float, 'entry_price_B': float, 'beta': float}}
    current_pairs_to_trade = []

    # Main loop through the trading days
    for day_idx in tqdm(range(initial_training_days, total_days), desc="Backtesting Progress"):
        current_date = price_data.index[day_idx]

        # --- 1. Refresh Cointegrated Pairs Periodically ---
        # Check if it's time to refresh the pairs
        is_refresh_day = (day_idx - initial_training_days) % pair_refresh_period == 0
        if is_refresh_day:
            # Use data up to the previous day to find pairs
            training_data = price_data.iloc[:day_idx]
            
            correlated_pairs = find_highly_correlated_pairs(training_data, correlation_threshold)
            cointegrated_pairs = test_cointegration(correlated_pairs, training_data, p_value_threshold)
            
            top_p_pairs = cointegrated_pairs.head(num_top_pairs)
            
            # Convert to a list of tuples for easier lookup
            current_pairs_to_trade = [tuple(x) for x in top_p_pairs[['Stock_A', 'Stock_B']].values]

        # --- 2. Manage and Generate Signals for All Relevant Pairs ---
        # This includes currently traded pairs and pairs with open positions
        pairs_to_process = set(current_pairs_to_trade + list(open_positions.keys()))

        if not pairs_to_process:
            continue

        for pair_tuple in pairs_to_process:
            stock_a, stock_b = pair_tuple

            # --- 2a. Rolling Calculation of Parameters ---
            rolling_window_data = price_data.iloc[day_idx - initial_training_days : day_idx]
            s_a = rolling_window_data[stock_a]
            s_b = rolling_window_data[stock_b]

            try:
                beta, alpha = np.polyfit(s_b, s_a, 1)
            except (np.linalg.LinAlgError, ValueError):
                continue

            # --- 2b. Calculate Spread and Z-Score ---
            full_s_a = price_data[stock_a].iloc[:day_idx]
            full_s_b = price_data[stock_b].iloc[:day_idx]
            spread = full_s_a - (beta * full_s_b + alpha)

            spread_ewm_mean = spread.ewm(span=ewm_span, adjust=False).mean().iloc[-1]
            spread_ewm_std = spread.ewm(span=ewm_span, adjust=False).std().iloc[-1]

            # --- Dynamic Threshold Calculation based on Mean Crossing Rate ---
            # Calculate how many times the spread crossed its mean in the rolling window
            spread_in_window = spread.iloc[-len(s_a):]
            mean_crossings = np.sum(np.diff(np.sign(spread_in_window - spread_in_window.mean())) != 0)
            # Normalize the crossing rate (0 to 1)
            crossing_rate = mean_crossings / len(spread_in_window) if len(spread_in_window) > 0 else 0
            # Adjust thresholds: more crossings -> lower threshold (more aggressive)
            adjustment_factor = 1 - crossing_rate # High crossing rate -> low factor
            dynamic_entry_threshold = entry_threshold * (1 + adjustment_factor)
            # For exit, we do the opposite: low crossing rate -> wider exit threshold (further from zero)
            # High crossing rate -> tighter exit threshold (closer to zero)
            dynamic_exit_threshold = exit_threshold * (1 + adjustment_factor)

            if spread_ewm_std == 0:
                continue

            current_spread = spread.iloc[-1]
            z_score = (current_spread - spread_ewm_mean) / spread_ewm_std

            # --- 2c. Position Management ---
            position_info = open_positions.get(pair_tuple)

            if position_info:
                days_in_position = (current_date - position_info['entry_date']).days
                exit_signal = False
                if (position_info['direction'] == 'long' and z_score >= -dynamic_exit_threshold) or \
                   (position_info['direction'] == 'short' and z_score <= dynamic_exit_threshold) or \
                   (days_in_position >= max_days_in_position):
                    exit_signal = True

                if exit_signal:
                    exit_price_A = price_data[stock_a].iloc[day_idx]
                    exit_price_B = price_data[stock_b].iloc[day_idx]
                    trade_beta = position_info['beta']

                    if position_info['direction'] == 'long':
                        pnl = (exit_price_A - position_info['entry_price_A']) - trade_beta * (exit_price_B - position_info['entry_price_B'])
                        initial_capital = position_info['entry_price_A']
                    else:
                        pnl = (position_info['entry_price_A'] - exit_price_A) + trade_beta * (position_info['entry_price_B'] - exit_price_B)
                        initial_capital = trade_beta * position_info['entry_price_B']

                    pnl_percent = (pnl / initial_capital) * 100 if initial_capital != 0 else 0
                    trade = {'pair': pair_tuple, 'pnl': pnl, 'pnl_percent': pnl_percent, 'successful': pnl > 0}
                    
                    trades.append(trade)
                    del open_positions[pair_tuple]

            elif pair_tuple in current_pairs_to_trade:
                direction = None
                if z_score < -dynamic_entry_threshold:
                    direction = 'long'
                elif z_score > dynamic_entry_threshold:
                    direction = 'short'
                
                if direction:
                    new_pos = {
                        'entry_date': current_date, 
                        'direction': direction, 
                        'entry_price_A': price_data[stock_a].iloc[day_idx], 
                        'entry_price_B': price_data[stock_b].iloc[day_idx], 
                        'beta': beta
                    }
                    open_positions[pair_tuple] = new_pos

    # --- 3. Final Results Calculation ---
    if not trades:
        return {
            "total_trades": 0,
            "successful_trades": 0,
            "failed_trades": 0,
            "win_rate_percent": 0,
            "total_pnl_percent": 0,
            "average_pnl_per_trade_percent": 0
        }

    trades_df = pd.DataFrame(trades)
    total_trades = len(trades_df)
    successful_trades = trades_df['successful'].sum()
    win_rate = (successful_trades / total_trades) * 100 if total_trades > 0 else 0
    total_pnl = trades_df['pnl_percent'].sum()
    avg_pnl = trades_df['pnl_percent'].mean()

    return {
        "total_trades": total_trades,
        "successful_trades": int(successful_trades),
        "failed_trades": total_trades - int(successful_trades),
        "win_rate_percent": win_rate,
        "total_pnl_percent": total_pnl,
        "average_pnl_per_trade_percent": avg_pnl
    }


def print_backtest_results(stats):
    """Prints the formatted results of the backtest."""
    print(f"\n{'='*60}")
    print("ADVANCED ROLLING BACKTEST RESULTS")
    print(f"{'='*60}")
    print(f"Total trades: {stats['total_trades']}")
    print(f"Successful trades: {stats['successful_trades']}")
    print(f"Failed trades: {stats['failed_trades']}")
    print(f"Win rate: {stats['win_rate_percent']:.2f}%")
    print(f"Total P&L: {stats['total_pnl_percent']:.2f}% (sum of % P&L per trade)")
    print(f"Average P&L per trade: {stats['average_pnl_per_trade_percent']:.2f}%")
    print(f"{'='*60}")