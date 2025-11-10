# Dynamic Pair Trading Backtester

This project provides a robust backtesting engine for a mean-reversion pair trading strategy. It is designed to identify cointegrated pairs of stocks and trade them based on the z-score of their spread, featuring dynamically adjusting entry and exit thresholds based on market volatility.

## Key Features

- **Rolling Backtest**: The strategy is tested on a rolling basis, simulating a more realistic trading environment where models are periodically updated.
- **Dynamic Pair Selection**: Automatically identifies the most promising cointegrated pairs from a universe of stocks at regular intervals.
- **Exponentially Weighted Calculations**: Uses Exponentially Weighted Moving Averages (EWMA) and Standard Deviations for spread calculations, giving more weight to recent price data.
- **Dynamic Thresholds**: Entry and exit z-score thresholds are not fixed. They adapt based on the recent volatility of the pair's spread, measured by its mean-crossing rate.
  - **Volatile Spreads** (low mean-crossing rate): The strategy uses wider thresholds to avoid noise and capture larger price moves.
  - **Stable Spreads** (high mean-crossing rate): The strategy uses tighter thresholds to aggressively capture smaller, more frequent reversions to the mean.
- **Performance Reporting**: Generates a summary of the backtest performance, including win rate, total P&L, and average P&L per trade.

## How It Works

The backtesting process iterates through historical price data day by day:

1.  **Pair Selection**: At a specified interval (e.g., every 60 days), the engine scans the historical data to find pairs of stocks that are highly correlated and cointegrated. The top `N` pairs are selected for trading.
2.  **Signal Calculation**: For each day and for each selected pair, the engine calculates the spread `(Stock A - beta * Stock B)`.
3.  **Z-Score**: The z-score of the spread is calculated using its exponentially weighted moving average and standard deviation.
4.  **Dynamic Threshold Adjustment**: The mean-crossing rate of the spread is calculated over the rolling window. This rate is used to adjust the base entry and exit thresholds.
5.  **Trade Execution**:
    - An **entry signal** is generated if the z-score crosses the dynamic entry threshold (e.g., `z_score < -2.0` to go long the spread, or `z_score > 2.0` to go short).
    - An **exit signal** is generated if the z-score reverts back towards the mean and crosses the dynamic exit threshold (e.g., `z_score >= -0.5` for a long position).
    - A position is also closed if it has been open for a maximum number of days (time-based stop).

## Project Structure

```
market_analysis/
├── data/
│   └── all_stocks_5yr.csv      # Sample data file
├── helpers/
│   ├── __init__.py
│   ├── data_prep.py            # Functions for loading and preparing data
│   ├── pair_finder.py          # Functions for finding correlated/cointegrated pairs
│   ├── reporting.py            # Functions for printing results
│   └── strategy.py             # The core backtesting engine and strategy logic
├── requirements.txt            # Project dependencies
└── run.py                      # Main script to configure and run the backtest
```

## How to Use

1.  **Clone the repository:**
    ```bash
    git clone <your-repo-url>
    cd market_analysis
    ```

2.  **Install dependencies:**
    Make sure you have Python 3.8+ installed.
    ```bash
    pip install -r requirements.txt
    ```

3.  **Prepare your data:**
    Place your historical price data in the `data/` directory. The data should be a CSV file where the first column is the date and subsequent columns are the closing prices for each stock ticker. See `data/all_stocks_5yr.csv` for an example.

4.  **Configure the backtest:**
    Open the `run.py` file and adjust the parameters inside the `main()` function to fit your needs. You can configure the rolling window size, pair refresh period, thresholds, and more.

5.  **Run the backtest:**
    ```bash
    python run.py
    ```

The script will execute the backtest and print a detailed performance summary to the console.