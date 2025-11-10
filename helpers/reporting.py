"""Module for reporting backtest results."""

def print_backtest_results(stats):
    """Prints the formatted results of the backtest."""
    if not stats or stats['total_trades'] == 0:
        print("\nBacktest completed with no trades executed.")
        return

    print(f"\n{'='*60}")
    print("DYNAMIC PAIR TRADING BACKTEST RESULTS")
    print(f"{'='*60}")
    print(f"Total Trades: {stats['total_trades']}")
    print(f"Successful Trades: {stats['successful_trades']} ({stats['win_rate_percent']:.2f}%)")
    print(f"Total P&L (%): {stats['total_pnl_percent']:.2f}% (sum of individual trade P&L %)")
    print(f"Average P&L per Trade: {stats['average_pnl_per_trade_percent']:.2f}%")
    print(f"{'='*60}")