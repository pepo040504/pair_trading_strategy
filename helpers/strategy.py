"""Core logic for the dynamic pair trading backtesting engine."""
import pandas as pd
import numpy as np
from tqdm import tqdm

# These functions are located in the 'pair_trading.py' module.
from helpers.pair_trading import find_highly_correlated_pairs, test_cointegration

def run_backtest(
    price_data,
    rolling_window,
    pair_refresh_period,
    num_top_pairs,
    max_holding_period,
    correlation_threshold=0.90,
    p_value_threshold=0.05,
    entry_threshold=1.5,
    exit_threshold=0.0,
    use_dynamic_thresholds: bool = True
):
    """
    Performs a backtest of the dynamic pair trading strategy.

    - Finds top cointegrated pairs periodically.
    - For each day, calculates trading signals based on the z-score of the spread.
    - Generates trading signals based on the z-score of the spread.
    - Uses dynamically adjusted thresholds based on spread volatility.

    Parameters:
        price_data (pd.DataFrame): DataFrame of stock prices.
        rolling_window (int): Window size for rolling calculations.
        pair_refresh_period (int): How often (in days) to re-select the top pairs.
        num_top_pairs (int): The number of top pairs to trade.
        max_holding_period (int): Max holding period for any trade.
        correlation_threshold (float): Minimum correlation for pair consideration.
        p_value_threshold (float): P-value for cointegration test.
        entry_threshold (float): Base z-score to enter a trade.
        exit_threshold (float): Base z-score to exit a trade.
        use_dynamic_thresholds (bool): If True, dynamically adjust thresholds based on volatility.

    Returns:
        dict: A dictionary containing final performance statistics.
    """
    total_days = len(price_data)
    trades = []
    open_positions = {}
    current_pairs_to_trade = []
    ewm_span = rolling_window  # Use the rolling window size as the EWM span

    for day_idx in tqdm(range(rolling_window, total_days), desc="Backtesting Progress"):
        current_date = price_data.index[day_idx]

        # Periodically refresh the list of top cointegrated pairs
        if (day_idx - rolling_window) % pair_refresh_period == 0:
            current_pairs_to_trade = _refresh_pairs(
                price_data.iloc[:day_idx], correlation_threshold, p_value_threshold, num_top_pairs
            )

        # Process all pairs that are either in our current list or have an open position
        pairs_to_process = set(current_pairs_to_trade + list(open_positions.keys()))
        if not pairs_to_process:
            continue

        for pair_tuple in pairs_to_process:
            stock_a, stock_b = pair_tuple

            # Calculate rolling beta and alpha
            rolling_window_data = price_data.iloc[day_idx - rolling_window : day_idx]
            s_a = rolling_window_data[stock_a]
            s_b = rolling_window_data[stock_b]

            try:
                beta, alpha = np.polyfit(s_b, s_a, 1)
            except (np.linalg.LinAlgError, ValueError):  # Handle cases where regression fails
                continue

            # Calculate spread, z-score, and dynamic thresholds
            full_s_a = price_data[stock_a].iloc[:day_idx]
            full_s_b = price_data[stock_b].iloc[:day_idx]
            spread = full_s_a - (beta * full_s_b + alpha)

            spread_ewm_mean = spread.ewm(span=ewm_span, adjust=False).mean().iloc[-1]
            spread_ewm_std = spread.ewm(span=ewm_span, adjust=False).std().iloc[-1]
            
            if spread_ewm_std < 1e-6:  # Avoid division by zero
                continue

            if use_dynamic_thresholds:
                dynamic_entry_thresh, dynamic_exit_thresh = _calculate_dynamic_thresholds(
                    spread.iloc[-rolling_window:], entry_threshold, exit_threshold
                )
            else:
                dynamic_entry_thresh = entry_threshold
                dynamic_exit_thresh = exit_threshold

            current_spread = spread.iloc[-1]
            z_score = (current_spread - spread_ewm_mean) / spread_ewm_std

            # Position Management
            position_info = open_positions.get(pair_tuple)
            if position_info:
                _manage_open_position(
                    pair_tuple, position_info, z_score, dynamic_exit_thresh, current_date,
                    max_holding_period, price_data, day_idx, open_positions, trades
                )
            elif pair_tuple in current_pairs_to_trade:
                _open_new_position(
                    pair_tuple, z_score, dynamic_entry_thresh, current_date,
                    price_data, day_idx, beta, open_positions
                )

    # Final Results Calculation
    if not trades:
        return {"total_trades": 0}

    trades_df = pd.DataFrame(trades)
    total_trades = len(trades_df)
    successful_trades = trades_df['successful'].sum()

    return {
        "total_trades": total_trades,
        "successful_trades": int(successful_trades),
        "win_rate_percent": (successful_trades / total_trades) * 100 if total_trades > 0 else 0,
        "total_pnl_percent": trades_df['pnl_percent'].sum(),
        "average_pnl_per_trade_percent": trades_df['pnl_percent'].mean()
    }

def _refresh_pairs(training_data, correlation_threshold, p_value_threshold, num_top_pairs):
    """Finds and returns the top cointegrated pairs from the training data."""
    correlated_pairs = find_highly_correlated_pairs(training_data, correlation_threshold)
    cointegrated_pairs = test_cointegration(correlated_pairs, training_data, p_value_threshold)
    top_p_pairs = cointegrated_pairs.head(num_top_pairs)
    return [tuple(x) for x in top_p_pairs[['Stock_A', 'Stock_B']].values]

def _calculate_dynamic_thresholds(spread_window, base_entry, base_exit):
    """Calculates dynamic entry and exit thresholds based on the spread's mean-crossing rate."""
    if spread_window.empty:
        return base_entry, base_exit

    # Count how many times the spread crossed its mean in the window
    mean_crossings = np.sum(np.diff(np.sign(spread_window - spread_window.mean())) != 0)
    crossing_rate = mean_crossings / len(spread_window)

    # Create an adjustment factor. High crossing rate (stable) -> low factor.
    # Low crossing rate (trending/volatile) -> high factor.
    adjustment_factor = 1 - crossing_rate

    # For volatile spreads, we want wider thresholds (more conservative)
    dynamic_entry = base_entry * (1 + adjustment_factor)
    dynamic_exit = base_exit * (1 + adjustment_factor)

    return dynamic_entry, dynamic_exit

def _manage_open_position(
    pair, position, z_score, exit_thresh, current_date, max_holding,
    price_data, day_idx, open_positions, trades
):
    """Checks for exit signals and closes the position if triggered."""
    days_in_position = (current_date - position['entry_date']).days
    
    is_long = position['direction'] == 'long'
    exit_signal = False

    # Exit conditions: 1. Mean reversion, 2. Max holding period reached
    if (is_long and z_score >= -exit_thresh) or \
       (not is_long and z_score <= exit_thresh) or \
       (days_in_position >= max_holding):
        exit_signal = True

    if exit_signal:
        stock_a, stock_b = pair
        exit_price_A = price_data[stock_a].iloc[day_idx]
        exit_price_B = price_data[stock_b].iloc[day_idx]
        trade_beta = position['beta']

        # Calculate P&L
        if is_long: # Long A, Short B
            pnl = (exit_price_A - position['entry_price_A']) - \
                  trade_beta * (exit_price_B - position['entry_price_B'])
            # Capital is the value of the long leg
            initial_capital = position['entry_price_A']
        else: # Short A, Long B
            pnl = (position['entry_price_A'] - exit_price_A) + \
                  trade_beta * (position['entry_price_B'] - exit_price_B)
            # Capital is the value of the long leg (B, scaled by beta)
            initial_capital = trade_beta * position['entry_price_B']

        pnl_percent = (pnl / initial_capital) * 100 if initial_capital != 0 else 0
        
        trades.append({
            'pair': pair,
            'pnl': pnl,
            'pnl_percent': pnl_percent,
            'successful': pnl > 0
        })
        del open_positions[pair]

def _open_new_position(
    pair, z_score, entry_thresh, current_date, price_data, day_idx, beta, open_positions
):
    """Checks for entry signals and opens a new position if triggered."""
    stock_a, stock_b = pair
    direction = None

    if z_score < -entry_thresh:
        direction = 'long'  # Long the spread (Buy A, Sell B)
    elif z_score > entry_thresh:
        direction = 'short' # Short the spread (Sell A, Buy B)

    if direction:
        open_positions[pair] = {
            'entry_date': current_date,
            'direction': direction,
            'entry_price_A': price_data[stock_a].iloc[day_idx],
            'entry_price_B': price_data[stock_b].iloc[day_idx],
            'beta': beta
        }