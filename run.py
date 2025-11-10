"""Main script for running the advanced pair trading backtest."""
import warnings

# Assuming your helper functions are in a 'helpers' package.
# The file structure should be:
# helpers/
#   __init__.py
#   pair_trading.py -> contains prepare_data
#   strategy.py -> contains run_backtest
#   reporting.py -> contains print_backtest_results
from helpers.pair_trading import prepare_data
from helpers.strategy import run_backtest
from helpers.reporting import print_backtest_results

def main():
    """
    Main function to configure and run the backtest.
    """
    # Suppress common warnings for a cleaner output
    warnings.filterwarnings('ignore', category=FutureWarning)
    warnings.filterwarnings('ignore', category=RuntimeWarning)

    # --- 1. Load and Prepare Data ---
    # Load the last 2 years (approx. 500 trading days) of data for the backtest.
    price_data = prepare_data('data/all_stocks_5yr.csv', tail_days=500)

    # --- 2. Set All Parameters for the Backtest ---
    backtest_results = run_backtest(
        price_data=price_data,
        rolling_window=120,          # Rolling window for calculations (e.g., ~6 months)
        pair_refresh_period=60,      # How often to find new pairs (e.g., ~3 months)
        num_top_pairs=10,            # Number of top pairs to trade
        max_holding_period=60,       # Max holding period for a trade
        correlation_threshold=0.95,  # Min correlation to consider a pair
        p_value_threshold=0.05,      # Cointegration p-value (lower is stricter)
        entry_threshold=1.5,         # Base Z-score to enter a trade (dynamically adjusted)
        exit_threshold=0.2,          # Base Z-score to exit a trade (dynamically adjusted)
        use_dynamic_thresholds=True, # Set to False to use fixed entry/exit thresholds
    )

    # --- 3. Print Final Results ---
    print_backtest_results(backtest_results)

if __name__ == "__main__":
    main()
