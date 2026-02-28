"""
research.py - Model Research & Development Utilities
====================================================
Reusable boilerplate code for machine learning research and model development.
This module eliminates copy-paste by centralizing common functions for:

- Data preprocessing and time series aggregation
- Feature engineering for financial data
- Model architecture inspection and debugging
- Visualization and exploratory data analysis
- Training utilities

Import this in all your research notebooks to save time and maintain consistency.

Author: MemLabs
Course: Build a Quant Trading System
"""

# ============================================================================
# IMPORTS
# ============================================================================

# Data manipulation and analysis
import polars as pl                         # Fast dataframes for financial data
from typing import Dict, List, Tuple, Union                     # Type hints for function signatures

# Machine learning framework
import torch                                # PyTorch for neural networks
import torch.nn as nn                       # Neural network modules
import torch.optim as optim                 # Optimization algorithms

# Numerical computing and datetime
import numpy as np                          # Numerical operations
import numpy.typing as npt
from datetime import datetime, timedelta    # Date and time handling

# Visualization
import altair                               # Interactive plotting library
import matplotlib.pyplot as plt

import random
import re
import itertools
from pathlib import Path
from tqdm import tqdm
import os
import math
from typing import Callable, List, Tuple, Optional, Dict, Literal, Any

SEED = 42

# ============================================================================
# TIME SERIES AGGREGATION
# ============================================================================
OHLC_AGGS = [
    # Price statistics (core OHLC data)
    pl.col("price").first().alias("open"),              # Opening price
    pl.col("price").max().alias("high"),                # Highest price
    pl.col("price").min().alias("low"),                 # Lowest price
    pl.col("price").last().alias("close"),              # Closing price (most important)
]


def get_trade_files(directory: str, sym: str) -> List[Path]:
    """
    Get all files in directory that start with '{sym}-trades'.
    
    Args:
        directory: Path to directory to search
        sym: Symbol prefix (e.g., 'BTCUSDT')
    
    Returns:
        List of Path objects matching the pattern
    
    Example:
        >>> files = get_trade_files('./data', 'BTCUSDT')
        >>> # Returns: ['BTCUSDT-trades-2024.csv', 'BTCUSDT-trades-raw.parquet', ...]
    """
    dir_path = Path(directory)
    pattern = f"{sym}-trades*"
    return sorted(dir_path.glob(pattern))


from pathlib import Path
from typing import List, Optional

def load_ohlc_timeseries(sym: str, time_interval: str):
    return load_timeseries(sym, time_interval, OHLC_AGGS)

def load_timeseries(
    sym: str, 
    time_interval: str,
    aggs: List[pl.Expr],
    data_path: Optional[str] = None
) -> pl.DataFrame:
    """
    Load trade CSV files one by one, aggregate to time series, and concatenate.
    
    Args:
        sym: Symbol prefix (e.g., 'BTCUSDT')
        time_interval: Time interval for aggregation (e.g., '1h', '5m')
        aggs: List of aggregation expressions
        data_path: Optional directory path. Defaults to './cache' if not provided
    
    Returns:
        Concatenated time series DataFrame
    
    Example:
        >>> # Use default './cache' directory
        >>> ts = load_ohlc_ts('BTCUSDT', '1h', ohlc_aggs)
        
        >>> # Specify custom directory
        >>> ts = load_ohlc_ts('BTCUSDT', '1h', ohlc_aggs, data_path='./my_data')
    """
    # Default to './cache' if not provided
    if data_path is None:
        data_path = './cache'
    
    files = get_trade_files(data_path, sym)
    
    if not files:
        raise FileNotFoundError(f"No files found for {sym} in {data_path}")
    
    # Process each file and collect results
    ts_list = []
    
    # Add progress bar
    for file in tqdm(files, desc=f"Loading {sym}", unit="file"):
        
        # Load trades from parquet
        trades = pl.read_parquet(file)
        
        # Ensure datetime column exists and is correct type
        if "datetime" not in trades.columns:
            raise ValueError(f"Column 'datetime' not found in {file.name}")
        
        trades = trades.with_columns(
            pl.col("datetime").cast(pl.Datetime)
        ).sort("datetime")
        
        # Aggregate to time series
        ts = trades.group_by_dynamic(
            "datetime",
            every=time_interval,
            offset="0m"
        ).agg(aggs)
        
        ts_list.append(ts)
    
    # Concatenate all time series
    result = pl.concat(ts_list)
    
    # Sort by datetime and remove duplicates if any
    result = result.sort("datetime").unique(subset=["datetime"])
    
    return result


def load_timeseries_range(
    sym: str,
    time_interval: str,
    start_date: datetime,
    end_date: datetime,
    agg_cols: Union[pl.Expr,List[pl.Expr]],
    data_path: Optional[str] = None
) -> pl.DataFrame:
    """
    Load and aggregate trade data for a symbol between start_date and end_date
    into OHLC time series using the given time interval.

    Expects daily files named like:
        {symbol}-trades-YYYY-MM-DD.parquet

    Example filename:
        BTCUSDT-trades-2025-09-22.parquet

    Args:
        sym: Symbol prefix (e.g., 'BTCUSDT')
        time_interval: Aggregation interval (e.g., '1h', '5m')
        start_date: Start datetime (inclusive)
        end_date: End datetime (inclusive)
        data_path: Directory containing cached trade parquet files (default: './cache')

    Returns:
        Polars DataFrame with aggregated OHLC time series for the given range.
    """
    if data_path is None:
        data_path = "./cache"

    if start_date > end_date:
        raise ValueError("start_date must be before or equal to end_date")

    ts_list = []
    total_days = (end_date - start_date).days + 1

    for i in tqdm(range(total_days), desc=f"Loading {sym}", unit="day"):
        current_date = start_date + timedelta(days=i)
        file_name = f"{sym}-trades-{current_date.strftime('%Y-%m-%d')}.parquet"
        file_path = os.path.join(data_path, file_name)

        if not os.path.exists(file_path):
            tqdm.write(f"[WARNING] Missing file: {file_name}")
            continue

        try:
            trades = pl.read_parquet(file_path)

            if "datetime" not in trades.columns:
                raise ValueError(f"Column 'datetime' not found in {file_name}")

            trades = trades.with_columns(pl.col("datetime").cast(pl.Datetime))

            ts = trades.group_by_dynamic("datetime", every=time_interval, offset="0m").agg(agg_cols)
            ts_list.append(ts)

        except Exception as e:
            tqdm.write(f"[ERROR] {file_name}: {e}")

    if not ts_list:
        raise ValueError(f"No trade data found for {sym} in range {start_date} to {end_date}")

    result = pl.concat(ts_list).sort("datetime").unique(subset=["datetime"])
    return result

def load_ohlc_timeseries_range(
    sym: str,
    time_interval: str,
    start_date: datetime,
    end_date: datetime,
    data_path: Optional[str] = None
) -> pl.DataFrame:
    """
    Load and aggregate trade data for a symbol between start_date and end_date
    into OHLC time series using the given time interval.

    Expects daily files named like:
        {symbol}-trades-YYYY-MM-DD.parquet

    Example filename:
        BTCUSDT-trades-2025-09-22.parquet

    Args:
        sym: Symbol prefix (e.g., 'BTCUSDT')
        time_interval: Aggregation interval (e.g., '1h', '5m')
        start_date: Start datetime (inclusive)
        end_date: End datetime (inclusive)
        data_path: Directory containing cached trade parquet files (default: './cache')

    Returns:
        Polars DataFrame with aggregated OHLC time series for the given range.
    """
    if data_path is None:
        data_path = "./cache"

    if start_date > end_date:
        raise ValueError("start_date must be before or equal to end_date")

    ts_list = []
    total_days = (end_date - start_date).days + 1

    for i in tqdm(range(total_days), desc=f"Loading {sym}", unit="day"):
        current_date = start_date + timedelta(days=i)
        file_name = f"{sym}-trades-{current_date.strftime('%Y-%m-%d')}.parquet"
        file_path = os.path.join(data_path, file_name)

        if not os.path.exists(file_path):
            tqdm.write(f"[WARNING] Missing file: {file_name}")
            continue

        try:
            trades = pl.read_parquet(file_path)

            if "datetime" not in trades.columns:
                raise ValueError(f"Column 'datetime' not found in {file_name}")

            trades = trades.with_columns(pl.col("datetime").cast(pl.Datetime))

            ts = trades.group_by_dynamic("datetime", every=time_interval, offset="0m").agg(OHLC_AGGS)
            ts_list.append(ts)

        except Exception as e:
            tqdm.write(f"[ERROR] {file_name}: {e}")

    if not ts_list:
        raise ValueError(f"No trade data found for {sym} in range {start_date} to {end_date}")

    result = pl.concat(ts_list).sort("datetime").unique(subset=["datetime"])
    return result


def sharpe_annualization_factor(interval: str,
                                trading_days_per_year: int = 365,
                                trading_hours_per_day: float = 24) -> float:
    """
    Compute annualization factor (sqrt of periods per year) given a return interval.
    
    interval : str
        Frequency string like '1d', '1h', '30m', '15s'.
    trading_days_per_year : int
        Number of trading days in a year (default 252).
    trading_hours_per_day : float
        Number of trading hours in a trading day (default 6.5).
        
    Returns
    -------
    float : annualization factor
    """
    match = re.match(r"(\d+)([dhms])", interval.lower())
    if not match:
        raise ValueError("Interval must be like '1d', '2h', '15m', '30s'")
    
    value, unit = int(match.group(1)), match.group(2)
    
    # periods per year
    if unit == 'd':
        periods = trading_days_per_year / value
    elif unit == 'h':
        periods = trading_days_per_year * (trading_hours_per_day / value)
    elif unit == 'm':
        periods = trading_days_per_year * (trading_hours_per_day * 60 / value)
    elif unit == 's':
        periods = trading_days_per_year * (trading_hours_per_day * 3600 / value)
    else:
        raise ValueError(f"Unsupported unit: {unit}")
    
    return np.sqrt(periods)


def ohlc_timeseries(df: pl.DataFrame, time_interval: str) -> pl.DataFrame:
    """
    Convert tick-level trade data into OHLC (Open, High, Low, Close) bars.
    
    This function aggregates raw trade data into standardized price bars
    with basic volume and trade statistics. If you want to extend this then call regular_timeseries
    
    Args:
        df: DataFrame containing trade data with columns:
            - datetime: Timestamp of each trade
            - price: Execution price
            - quote_qty: Trade size in quote currency (e.g., USDT)
            - is_short: Boolean indicating if trade was a short sale
        time_interval: Aggregation period (e.g., '1m', '5m', '15m', '1h', '1d')
    
    Returns:
        DataFrame with OHLC bars containing:
            - datetime: Bar timestamp
            - open: First price in interval
            - high: Highest price in interval
            - low: Lowest price in interval
            - close: Last price in interval (most important for ML)
            - volume: Total trading volume in quote currency
            - trade_count: Number of individual trades
            - short_ratio: Percentage of trades that were short sales
            - mean_price: Average price (volume-weighted alternative)
    
    Example:
        >>> # Create 15-minute OHLC bars
        >>> bars_15m = ohlc_timeseries(trades_df, '15m')
        >>> 
        >>> # Create hourly bars for longer-term analysis
        >>> bars_1h = ohlc_timeseries(trades_df, '1h')
    """
    # Define aggregation expressions for OHLC calculation

    
    # Use the generic time series aggregation function
    return timeseries(df, time_interval, OHLC_AGGS)

def lag_col_names(col: str, n: int) -> List[str]:
    return [f'{col}_lag_{i}' for i in range(1, n+1)]

def auto_reg_corr_matrx(df, target, max_no_lags) -> pl.DataFrame:
    return df.drop_nulls().select([target]+lag_col_names(target, max_no_lags)).corr()

def log_returns_col(name: str, step_size = 1) -> pl.Expr:
    return (pl.col(name)/pl.col(name).shift(step_size)).log().alias(f'{name}_log_return')

def timeseries(
    df: pl.DataFrame, 
    time_interval: str, 
    aggs: Union[List[pl.Expr],pl.Expr]
) -> pl.DataFrame:
    """
    Generic function for aggregating data into regular time intervals.
    
    This is a flexible time series aggregation framework that can handle
    any custom aggregation expressions. Used as the foundation for OHLC
    bars and other time-based features.
    
    Args:
        df: DataFrame with a 'datetime' column
        time_interval: Aggregation period (Polars duration string)
            Examples: '1m', '5m', '15m', '1h', '4h', '1d'
        aggs: List of Polars expressions defining aggregations to compute
    
    Returns:
        DataFrame with time-aggregated data
    
    Technical Details:
        - Uses left-closed intervals: [start_time, end_time)
        - Bars start at round times (e.g., 09:00, 09:15, 09:30)
        - Missing bars (no trades) are automatically excluded
    
    Example:
        >>> # Custom aggregation for volatility analysis
        >>> custom_aggs = [
        ...     pl.col("price").std().alias("price_volatility"),
        ...     pl.col("volume").sum().alias("total_volume"),
        ... ]
        >>> df_volatility = regular_timeseries(df, '1h', custom_aggs)
    """
    return df.group_by_dynamic(
        "datetime",              # Column to group by (must be datetime type)
        every=time_interval,     # Aggregation frequencyß
        offset="0m"              # No offset (bars align to round times)
    ).agg(aggs)


# ============================================================================
# VISUALIZATION
# ============================================================================

def plot(df: pl.DataFrame, col: str, title: str = "") -> altair.Chart:
    """
    Create a smooth density plot for analyzing feature distributions.
    
    Useful for:
    - Understanding data distributions before modeling
    - Detecting outliers and skewness
    - Comparing feature distributions across different time periods
    - Validating data preprocessing steps
    
    Args:
        df: DataFrame containing the column to plot
        col: Name of the column to visualize
        title: Optional chart title (defaults to None)
    
    Returns:
        Altair Chart object (displays automatically in Jupyter)
    
    Example:
        >>> # Plot distribution of returns
        >>> plot(df, 'returns', title='Return Distribution')
        >>> 
        >>> # Plot price changes
        >>> plot(df, 'price_change', title='Price Change Distribution')
    
    Note:
        The density estimation uses kernel density estimation (KDE)
        with basis interpolation for smooth curves.
    """
    return altair.Chart(df).mark_area(
        opacity=0.7,             # Semi-transparent fill
        interpolate='basis'      # Smooth curve interpolation
    ).transform_density(
        col,                     # Column to compute density for
        as_=[col, 'density']     # Output column names
    ).encode(
        x=altair.X(f'{col}:Q', title=col),           # X-axis: feature values
        y=altair.Y('density:Q', title='Density')     # Y-axis: probability density
    ).properties(
        width=600,
        height=400,
        title=title if title else f'Distribution of {col}'
    )

def plot_distribution(data: pl.DataFrame, col: str, label = None, no_bins = 100):
    return altair.Chart(data).mark_bar().encode(
        altair.X(f'{col}:Q', bin=altair.Bin(maxbins=no_bins)),
        y='count()'
    ).properties(
        width=600,
        height=400,
        title=f'Distribution of {label if label else col}'
    ).configure_scale(zero=False).add_params(
        altair.selection_interval(bind='scales')
)    

def plot_static_timeseries(ts: pl.DataFrame, sym: str, col: str, interval_size: str):
    plt.figure(figsize=(12, 6))
    plt.plot(ts['datetime'], ts[col], label=col)  # or whatever column you want
    plt.title(f'{sym} {interval_size} Bars')
    plt.xlabel('time')
    plt.ylabel(col)
    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()  


def plot_multiple_lines(
    df: pl.DataFrame, 
    cols_to_plot: List[str], 
    sym: str, 
    width: int = 15, 
    height: int = 6, 
    xlabel_unit: str = "Time Step"
):
    import matplotlib.pyplot as plt 
    """
    Plots multiple columns from a Polars DataFrame on the same axes using Matplotlib.
    The x-axis uses a simple numerical index (since no datetime column is present).
    
    Parameters:
    -----------
    df : polars.DataFrame
        The Polars DataFrame containing the columns to plot.
    cols_to_plot : list[str]
        A list of column names to plot (e.g., ['log_return', 'mean']).
    sym : str
        A symbol or identifier for the series (used in the title).
    width : int, default 15
        Width of the plot in inches.
    height : int, default 6
        Height of the plot in inches.
    xlabel_unit : str, default 'Time Step'
        Label for the X-axis (the numerical index).
    """
    
    # 1. Create the numerical index for the x-axis
    x_index = np.arange(len(df))
    
    # 2. Set the figure size (controls the width/height)
    plt.figure(figsize=(width, height))
    
    # 3. Loop through the list of columns and plot each one
    for col in cols_to_plot:
        if col in df.columns:
            # Extract column data as a NumPy array (efficient)
            y_values = df[col].to_numpy()
            
            # Plot the line, using the column name for the label
            plt.plot(x_index, y_values, label=col)
        else:
            print(f"Warning: Column '{col}' not found in DataFrame.")

    # 4. Finalize the plot
    
    # Dynamically generate the title based on the symbol and columns
    title_cols = ', '.join(cols_to_plot)
    plt.title(f'{sym} Series: {title_cols}')
    
    plt.xlabel(xlabel_unit)
    plt.ylabel('Value') # Generic Y-label since multiple series are plotted
    plt.legend(loc='best')
    plt.grid(True, linestyle=':', alpha=0.6)
    
    # Adjust layout to prevent labels from being cut off
    plt.tight_layout()
    plt.show()  

def plot_dyn_timeseries(ts: pl.DataFrame, sym: str, col: str, time_interval: str ):
    return altair.Chart(ts).mark_line(tooltip=True).encode(
        x="datetime",
        y=col
    ).properties(
        width=800,
        height=400,
        title=f"{sym} {time_interval} {col}"
    ).configure_scale(zero=False).add_selection(
        altair.selection_interval(bind='scales', encodings=['x']),  # Only zoom x-axis
        altair.selection_interval(bind='scales', encodings=['y'])   # Only zoom y-axis
    )    

def to_tensor(x, dtype=None) -> torch.Tensor:
    return torch.tensor(x.to_numpy(), dtype=torch.float32 if dtype is None else dtype)

# ============================================================================
# MODEL ANALYSIS
# ============================================================================

def print_model_complexity_ratio(m1, m1_name, m2, m2_name):
    m1_params = total_model_params(m1)
    m2_params = total_model_params(m2)
    complexity_ratio = m2_params / m1_params

    print(f"Complexity Comparsion:")
    print(f"\t{m2_name} has {complexity_ratio:.1f}x more parameters than {m1_name}")
    print(f"\tParametric difference: {m2_params - m1_params:,} additional parameters")    

def total_model_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())

def print_model_info(model: torch.nn.Module, model_name: str) -> None:
    """
    Print detailed information about a PyTorch model's architecture and parameters.
    
    This function helps you understand:
    - Model complexity (number of parameters)
    - Which parameters are trainable vs frozen
    - Overall model architecture
    
    Useful for:
    - Comparing different model architectures
    - Debugging training issues
    - Estimating memory requirements
    - Understanding model capacity
    
    Args:
        model: PyTorch model (nn.Module)
        model_name: Descriptive name for the model (e.g., 'LSTM Predictor')
    
    Returns:
        None (prints to console)
    
    Example:
        >>> model = MyTradingModel(input_size=10, hidden_size=64)
        >>> print_model_info(model, 'Trading LSTM v1')
        
        Output:
        Trading LSTM v1:
          Architecture: MyTradingModel(...)
          Total parameters: 15,234
          Trainable parameters: 15,234
    
    Note:
        Total parameters includes both trainable and frozen parameters.
        For transfer learning, trainable params may be less than total.
    """
    # Count all parameters in the model
    total_params = sum(p.numel() for p in model.parameters())
    
    # Count only parameters that will be updated during training
    trainable_params = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
    
    # Print formatted model information
    print(f"\n{'='*60}")
    print(f"{model_name}")
    print(f"{'='*60}")
    print(f"\nArchitecture:")
    print(f"  {model}")
    print(f"\nParameter Count:")
    print(f"  Total parameters:      {total_params:,}")
    print(f"  Trainable parameters:  {trainable_params:,}")
    
    # Warn if some parameters are frozen
    if total_params != trainable_params:
        frozen_params = total_params - trainable_params
        print(f"  Frozen parameters:     {frozen_params:,}")
        print(f"\n  ⚠️  Note: {frozen_params:,} parameters are frozen")
    
    print(f"{'='*60}\n")

def _prefix_cols(df, prefix):
    return df.rename({col: f"{prefix}_{col}" for col in df.columns})

def _prefix_close_ts(trades, time_interval, prefix):
    return _prefix_cols(ohlc_timeseries(trades, time_interval), prefix)

def compare_ts_corr(x_df, x_prefix, y_df, y_prefix, time_interval, col = 'close'):
    x_col, y_col = f'{x_prefix}_{col}',f'{y_prefix}_{col}'
    joined_ts = pl.concat([
        _prefix_close_ts(x_df, time_interval, x_prefix), 
        _prefix_close_ts(y_df, time_interval, y_prefix)
    ], how="horizontal")
    return joined_ts.select(pl.corr(x_col, y_col)).item()

def log_return_col(col: str) -> str:
    return f"{col}_log_return"

def log_return(col: str, shift_size: int = 1) -> pl.Expr:
    return (pl.col(col)/pl.col(col).shift(shift_size)).log().alias(log_return_col(col))

def lag_cols(col: str, forecast_horizon: str, no_lags: int) -> List[pl.Expr]:
    return [pl.col(col).shift(forecast_horizon * i).alias(f'{col}_lag_{i}') for i in range(1, no_lags + 1)]

def add_lags(df: pl.DataFrame, col: str, max_no_lags: int, forecast_step: int) -> pl.DataFrame:
    return df.with_columns([pl.col(col).shift(i * forecast_step).alias(f'{col}_lag_{i}') for i in range(1, max_no_lags + 1)])

def batch_train_reg(
    model: nn.Module,
    X_train,
    X_test,
    y_train,
    y_test,
    no_epochs: int,
    criterion=None,
    optimizer=None,
    logging=True,
    lr=None
):
    if criterion is None:
        criterion = nn.L1Loss()

    if lr is None:
        lr = 0.0002

    # Default optimizer
    if optimizer is None:
        # Use strong_wolfe line search (more stable)
        optimizer = optim.LBFGS(
            model.parameters(), 
            lr=1,
            line_search_fn='strong_wolfe',
            tolerance_grad=1e-7,
            tolerance_change=1e-9
        )

    # Logging model info
    if logging:
        print(f"\nModel parameters: {sum(p.numel() for p in model.parameters())}")
        print("Model architecture:")
        for name, param in model.named_parameters():
            print(f"  {name}: {param.shape} ({param.numel()} params)")
        print("\nTraining model...")

    train_loss = None
    log_tick_size = max(no_epochs // 10, 1)  # avoid zero division

    # Training loop
    if isinstance(optimizer, torch.optim.LBFGS):
        # LBFGS requires a closure
        for epoch in range(no_epochs):
            def closure():
                optimizer.zero_grad()
                predictions = model(X_train)
                loss = criterion(predictions, y_train)
                loss.backward()
                return loss

            optimizer.step(closure)

            with torch.no_grad():
                train_loss = criterion(model(X_train), y_train).item()

            if logging and (epoch + 1) % log_tick_size == 0:
                print(f"Epoch [{epoch+1}/{no_epochs}], Loss: {train_loss:.6f}")

    else:
        # SGD/Adam loop
        for epoch in range(no_epochs):
            optimizer.zero_grad()
            predictions = model(X_train)
            loss = criterion(predictions, y_train)
            loss.backward()
            optimizer.step()
            train_loss = loss.item()

            if logging and (epoch + 1) % log_tick_size == 0:
                print(f"Epoch [{epoch+1}/{no_epochs}], Loss: {loss.item():.6f}")

    # After training
    if logging:
        print("\nLearned parameters:")
        for name, param in model.named_parameters():
            if param.requires_grad:
                print(f"{name}:\n{param.data.numpy()}")

    # Evaluation
    model.eval()
    with torch.no_grad():
        y_hat = model(X_test)
        test_loss = criterion(y_hat, y_test)
        if logging:
            print(f'\nTest Loss: {test_loss.item():.6f}, Train Loss: {train_loss:.6f}') 

    return y_hat


def timeseries_train_test_split(df: pl.DataFrame, features, target, test_size=0.25) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    df = df.drop_nulls()
    X = to_tensor(df[features])
    y = to_tensor(df[target]).reshape(-1, 1)
    X_train, X_test = timeseries_split(X, test_size)
    y_train, y_test = timeseries_split(y, test_size)
    return X_train, X_test, y_train, y_test 

def timeseries_split(t, test_size=0.25):
    """
    Split a tensor or array into train/test sets based on a proportion.

    Parameters
    ----------
    t : torch.Tensor or np.ndarray
        Time series data.
    test_size : float, default 0.25
        Proportion of data to use for testing. Must be between 0 and 1.

    Returns
    -------
    train, test : same type as t
        Train and test splits.

    Raises
    ------
    ValueError
        If test_size is not strictly between 0 and 1.
    """
    if not (0 < test_size < 1):
        raise ValueError(f"test_size must be between 0 and 1 (got {test_size})")

    split_idx = int(len(t) * (1 - test_size))
    return t[:split_idx], t[split_idx:]


def plot_column(df, col_name, figsize=(15, 6), title=None, xlabel='Index'):
    """
    Plot a column from a Polars DataFrame using matplotlib.
    
    Parameters:
    -----------
    df : polars.DataFrame
        The Polars DataFrame
    column_name : str
        Name of the column to plot
    figsize : tuple, default (15, 6)
        Figure size as (width, height) in inches
    title : str, optional
        Plot title. If None, uses column name
    xlabel : str, default 'Index'
        X-axis label
    ylabel : str, optional
        Y-axis label. If None, uses column name
    """

    if title is None:
        title = col_name

    chart = df[col_name].plot.line()
    return chart.properties(
        width=800,
        height=400,
        title=title
    )


def plot_columns(df, col_name, figsize=(15, 6), title=None, xlabel='Index'):
    """
    Plot a columns from a Polars DataFrame using matplotlib.
    
    Parameters:
    -----------
    df : polars.DataFrame
        The Polars DataFrame
    column_name : str
        Name of the column to plot
    figsize : tuple, default (15, 6)
        Figure size as (width, height) in inches
    title : str, optional
        Plot title. If None, uses column name
    xlabel : str, default 'Index'
        X-axis label
    ylabel : str, optional
        Y-axis label. If None, uses column name
    """    
    if title is None:
        title = col_name

    chart = df[col_name].plot.line()
    return chart.properties(
        width=800,
        height=400,
        title=title
    )


def model_trade_results(y_true, y_pred) -> pl.DataFrame:
    """Generate trade-level results from model predictions."""

    trade_results =  pl.DataFrame({
        'y_pred': y_pred.squeeze(),
        'y_true': y_true.squeeze()
    }).with_columns([
        (pl.col('y_pred').sign() == pl.col('y_true').sign()).alias('is_won'),
        pl.col('y_pred').sign().alias('position')
    ]).with_columns([
        (pl.col('position') * pl.col('y_true')).alias('trade_log_return')
    ]).with_columns([
        pl.col('trade_log_return').cum_sum().alias('equity_curve')
    ]).with_columns(
        (pl.col('equity_curve')-pl.col('equity_curve').cum_max()).alias('drawdown_log_return'),
    )
    return trade_results


def add_tx_fee(trades: pl.DataFrame, tx_fee: float, name: str):
    tx_fee_col = (pl.col('exit_trade_value') * tx_fee + pl.col('entry_trade_value') * tx_fee).alias(f"tx_fee_{name}")
    return trades.with_columns(tx_fee_col)


def add_tx_fees(trades: pl.DataFrame, maker_fee: float, taker_fee: float):
    trades = add_tx_fee(trades, maker_fee, 'maker')
    trades = add_tx_fee(trades, taker_fee, 'taker')
    return trades  

def add_tx_fees_log(
    trades: pl.DataFrame,
    maker_fee: float,
    taker_fee: float,
    return_col: str = "trade_log_return",
    out_net_col: str = "trade_log_return_net",
    out_curve_col: str = "equity_curve_net",
    fee_type: str = "taker",
) -> pl.DataFrame:
    """
    Apply per-trade (round-trip) fees in LOG space to a log-return series.

    Assumes each row represents a full round-trip (exit + re-enter), so fee is applied each row:
        roundtrip_fee_log = log(1 - 2*fee)

    Parameters
    ----------
    trades : pl.DataFrame
    maker_fee, taker_fee : float
        Fee rates as decimals (e.g., 0.00045)
    return_col : str
        Column containing log returns before fees.
    fee_type : str
        "taker" or "maker" (selects which fee to apply)
    """
    if return_col not in trades.columns:
        raise ValueError(f"Missing '{return_col}' in trades")

    if fee_type not in ("taker", "maker"):
        raise ValueError("fee_type must be 'taker' or 'maker'")

    fee = taker_fee if fee_type == "taker" else maker_fee

    # Round-trip fee per row (enter + exit)
    roundtrip_fee_log = float(np.log(1.0 - 2.0 * fee))

    return trades.with_columns(
        pl.lit(roundtrip_fee_log).alias("tx_fee_log"),
        (pl.col(return_col) + pl.lit(roundtrip_fee_log)).alias(out_net_col),
        (pl.col(return_col) + pl.lit(roundtrip_fee_log)).cum_sum().alias(out_curve_col),
    )

def eval_model_performance(y_actual, y_pred, feature_names: List[str], target_name: str, annualized_rate: float) -> Dict[str, any]:
    """Calculate performance metrics for the trading model."""
    trade_results = model_trade_results(y_actual, y_pred)
    
    accuracy = trade_results['is_won'].mean()
    avg_win = trade_results.filter(pl.col('is_won'))['trade_log_return'].mean()
    avg_loss = trade_results.filter(~pl.col('is_won'))['trade_log_return'].mean()
    expected_value = accuracy * avg_win + (1 - accuracy) * avg_loss
    drawdown = (trade_results['equity_curve'] - trade_results['equity_curve'].cum_max())
    max_drawdown = drawdown.min()
    sharpe = trade_results['trade_log_return'].mean() / trade_results['trade_log_return'].std() if trade_results['trade_log_return'].std() > 0 else 0
    annualized_sharpe = sharpe * annualized_rate
    equity_trough = trade_results['equity_curve'].min()
    equity_peak = trade_results['equity_curve'].max()
    total_log_return = trade_results['trade_log_return'].sum()
    std = trade_results['trade_log_return'].std()
    return {
        'features': ','.join(list(feature_names)),
        'target': target_name,
        'no_trades': len(trade_results),
        'win_rate': accuracy,
        'avg_win': avg_win,
        'avg_loss': avg_loss,
        'best_trade': trade_results['trade_log_return'].max(),
        'worst_trade': trade_results['trade_log_return'].min(),
        'ev': expected_value,
        'std': std,
        'total_log_return': total_log_return,
        'compound_return': np.exp(total_log_return),
        'max_drawdown': max_drawdown,
        'equity_trough': equity_trough,
        'equity_peak': equity_peak,
        'sharpe': annualized_sharpe,
    }

def train_reg_model(df: pl.DataFrame, features: List[str], target: str, model: nn.Module, annualized_rate, test_size=0.25, loss = None, optimizer = None, no_epochs = None, log = False, lr = None):
    df_train, df_test = timeseries_split(df, test_size=test_size)
    if no_epochs is None:
        no_epochs = 6000
    X_train, y_train = torch.tensor(df_train[features].to_numpy(), dtype=torch.float32), torch.tensor(df_train[target].to_numpy(), dtype=torch.float32).reshape(-1, 1)
    X_test, y_test = torch.tensor(df_test[features].to_numpy(), dtype=torch.float32), torch.tensor(df_test[target].to_numpy(),dtype=torch.float32).reshape(-1, 1)

    y_hat = batch_train_reg(model, X_train, X_test, y_train, y_test, no_epochs, loss, optimizer, lr = lr, logging = log)

    

def benchmark_reg_model(df: pl.DataFrame, features: List[str], target: str, model: nn.Module, annualized_rate, test_size=0.25, loss = None, optimizer = None, no_epochs = None, log = False, lr = None):
    df_train, df_test = timeseries_split(df, test_size=test_size)
    if no_epochs is None:
        no_epochs = 6000
    X_train, y_train = torch.tensor(df_train[features].to_numpy(), dtype=torch.float32), torch.tensor(df_train[target].to_numpy(), dtype=torch.float32).reshape(-1, 1)
    X_test, y_test = torch.tensor(df_test[features].to_numpy(), dtype=torch.float32), torch.tensor(df_test[target].to_numpy(),dtype=torch.float32).reshape(-1, 1)
    
    y_hat = batch_train_reg(model, X_train, X_test, y_train, y_test, no_epochs, loss, optimizer, lr = lr, logging = log)
    
    perf = eval_model_performance(y_test, y_hat, features, target, annualized_rate)
    
    weights, biases = get_linear_params(model)
    perf['weights'] = str(weights)
    perf['biases'] = str(biases)
    
    return perf


def learn_model_trades(df: pl.DataFrame, features: List[str], target: str, model: nn.Module, test_size=0.25, loss = None, optimizer = None, no_epochs = None, log = False, lr = None):
    df = df.drop_nulls()
    df_train, df_test = timeseries_split(df, test_size=test_size)
    if no_epochs is None:
        no_epochs = 6000
    
    X_train, y_train = torch.tensor(df_train[features].to_numpy(), dtype=torch.float32), torch.tensor(df_train[target].to_numpy(), dtype=torch.float32).reshape(-1, 1)
    X_test, y_test = torch.tensor(df_test[features].to_numpy(), dtype=torch.float32), torch.tensor(df_test[target].to_numpy(),dtype=torch.float32).reshape(-1, 1)
    
    y_hat = batch_train_reg(model, X_train, X_test, y_train, y_test, no_epochs, criterion=loss, optimizer=optimizer, lr = lr, logging = log)

    return model_trade_results(y_test, y_hat)
        
def learn_model_trade_pnl(df: pl.DataFrame, features: List[str], target: str, model: nn.Module, test_size=0.25, loss = None, optimizer = None, no_epochs = None, log = False, lr = None):
    df_train, df_test = timeseries_split(df, test_size=test_size)
    if no_epochs is None:
        no_epochs = 6000
    
    X_train, y_train = torch.tensor(df_train[features].to_numpy(), dtype=torch.float32), torch.tensor(df_train[target].to_numpy(), dtype=torch.float32).reshape(-1, 1)
    X_test, y_test = torch.tensor(df_test[features].to_numpy(), dtype=torch.float32), torch.tensor(df_test[target].to_numpy(),dtype=torch.float32).reshape(-1, 1)
    
    y_hat = batch_train_reg(model, X_train, X_test, y_train, y_test, no_epochs, loss, optimizer, lr = lr, logging = log)

    trade_results = model_trade_results(y_test, y_hat)

      

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)

def init_weights(m):
    if isinstance(m, nn.Linear):
        torch.manual_seed(42)  # ensures same init every time
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)

def get_linear_params(model: nn.Module) -> tuple[np.ndarray, float]:
    """Extract weights and bias from LinearModel as (w, b)."""
    weight = model.linear.weight.detach().cpu().numpy().flatten()
    bias = model.linear.bias.detach().cpu().numpy().item()
    return weight, bias

def add_log_return_features(df: pl.DataFrame, col: str, forecast_horizon: int, max_no_lags = None):
    if max_no_lags is None:
        max_no_lags = 0
    df = df.with_columns(log_return(col, forecast_horizon))
    if max_no_lags > 0:
        df = add_lags(df, log_return_col('close'), max_no_lags, forecast_horizon)
    return df

def benchmark_linear_models(ts: pl.DataFrame, target: str, feature_pool: List[str], annualized_rate: int, max_no_features: int = 1, no_epochs = 200, loss = None, test_size=0.25) -> pl.DataFrame:
    from . import models
    
    ts = ts.drop_nulls()

    benchmarks = []
    fs = []
    for i in range(1, max_no_features+1):
        fs += list(itertools.combinations(feature_pool, i))
    
    for features in fs:
        m = models.LinearModel(len(features))
        m.apply(init_weights)
        benchmarks.append(benchmark_reg_model(ts, list(features), target, m, annualized_rate, no_epochs=no_epochs, loss=loss, test_size=test_size))

    benchmark = pl.DataFrame(benchmarks)
    return benchmark.sort('sharpe', descending=True)  


# print out our learned params
def print_model_params(model: nn.Module):
    for name, param in model.named_parameters():
        if param.requires_grad:
            print(f"{name}:\n{param.data.numpy()}")  


def add_model_predictions(test_trades: pl.DataFrame, model: nn.Module, features: Union[str, List[str]]) -> pl.DataFrame:
    if type(features) != list:
        features = [features]
    X_test = torch.tensor(test_trades[features].to_numpy(), dtype=torch.float32)
    y_hat = model(X_test)
    s = pl.Series('y_hat', model(X_test).detach().cpu().numpy().squeeze())
    return test_trades.with_columns(s)


def add_trade_log_returns(trades: pl.DataFrame, pre_trade_values: Union[List[float],npt.NDArray[np.float32]], tx_fee: float, initial_capital: float) -> pl.DataFrame:
    # add directional signal to indicate if we're going long or short
    trades = trades.with_columns(pl.col('y_hat').sign().alias('dir_signal'))
    # calculate trade log return
    trades = trades.with_columns((pl.col('close_log_return') * pl.col('dir_signal')).alias('trade_log_return'))
    # calculate the cumulative sum of the trade log returns - this is the equity curves in log space
    trades = trades.with_columns(pl.col('trade_log_return').cum_sum().alias('cum_trade_log_return'))
    trades = trades.with_columns(
        # add pre trade values
        pre_trade_values.alias('pre_trade_value'),
        # add post trade values
        (pre_trade_values * pl.col('trade_log_return').exp()).alias('post_trade_value'),
        # add trade qty
        (pre_trade_values / pl.col('open')).alias('trade_qty'),
    )
    
    trades = trades.with_columns(
        # add signed trade quantities (the main output of our strategy)
        (pl.col('trade_qty') * pl.col('dir_signal')).alias('signed_trade_qty'),
        # add trade gross pnl
        (pl.col('post_trade_value') - pl.col('pre_trade_value')).alias('trade_gross_pnl')
        # add tx fees
        (pl.col('pre_trade_value') * tx_fee + pl.col('post_trade_value') * tx_fee).alias('tx_fees')
    )
    trades = trades.with_columns(
        # calculate each trade's profit after fees (net)
        (pl.col('trade_gross_pnl')-pl.col('tx_fees')).alias('trade_net_pnl')
    )
    trades = trades.with_columns(
        # calculate equity curve for gross profit
        (initial_capital + pl.col('trade_gross_pnl').cum_sum()).alias('equity_curve_gross')
        # calculate equity curve for net profit
        (initial_capital + pl.col('trade_net_pnl').cum_sum()).alias('equity_curve_net')        
    )

def add_equity_curve(trades: pl.DataFrame, initial_capital: float, col_name: str, suffix: str) -> pl.DataFrame:
    return trades.with_columns(
        (initial_capital + pl.col(col_name).cum_sum()).alias(f'equity_curve_{suffix}')
    )

def add_compounding_trades(trades, capital, leverage, maker_fee, taker_fee):
    lev_capital = capital * leverage
    # calculate entry and exit trade value and size
    trades = trades.with_columns(
        ((pl.col('cum_trade_log_return').exp()) * lev_capital).shift().fill_null(lev_capital).alias('entry_trade_value'),
        ((pl.col('cum_trade_log_return').exp()) * lev_capital).alias('exit_trade_value'),
    ).with_columns(
        (pl.col('entry_trade_value') / pl.col('open') * pl.col('dir_signal')).alias('signed_trade_qty'),
        (pl.col('exit_trade_value')-pl.col('entry_trade_value')).alias('trade_gross_pnl'),
    )
    # add transaction fee
    trades = add_tx_fees(trades, maker_fee, taker_fee)
    # add net trade pnl
    trades = trades.with_columns(
        (pl.col('trade_gross_pnl') - pl.col('tx_fee_taker')).alias('trade_net_taker_pnl'),
        (pl.col('trade_gross_pnl') - pl.col('tx_fee_maker')).alias('trade_net_maker_pnl'),
    )
    trades = add_equity_curve(trades, capital, 'trade_gross_pnl', 'gross')
    # add net equity curves (both taker and maker)  
    trades = add_equity_curve(trades, capital, 'trade_net_taker_pnl', 'taker')
    trades = add_equity_curve(trades, capital, 'trade_net_maker_pnl', 'maker')
    return trades

def add_tx_fee(trades: pl.DataFrame, tx_fee: float, name: str) -> pl.DataFrame:
    """
    Adds a transaction fee column in quote currency (e.g., USDT).

    Expects compound-sizing style columns:
      - entry_trade_value (positive notional at entry)
      - exit_trade_value  (positive notional at exit)
    Optionally:
      - dir_signal in {-1, 0, +1} to gate fees (0 => no trade => fee 0)

    Fee model: fee is charged on notional at entry + notional at exit.
    """
    if "entry_trade_value" not in trades.columns or "exit_trade_value" not in trades.columns:
        raise ValueError(
            "add_tx_fee expects columns: 'entry_trade_value' and 'exit_trade_value'. "
            "If you're working with log-return-only trades, use add_tx_fees_log instead."
        )

    active = (
        (pl.col("dir_signal").abs() > 0).cast(pl.Float64)
        if "dir_signal" in trades.columns
        else pl.lit(1.0)
    )

    tx_fee_col = (
        active * (pl.col("entry_trade_value") * tx_fee + pl.col("exit_trade_value") * tx_fee)
    ).alias(f"tx_fee_{name}")

    return trades.with_columns(tx_fee_col.fill_null(0.0))


def add_tx_fees(trades: pl.DataFrame, maker_fee: float, taker_fee: float) -> pl.DataFrame:
    """
    Adds both maker and taker fee columns:
      - tx_fee_maker
      - tx_fee_taker
    """
    trades = add_tx_fee(trades, maker_fee, "maker")
    trades = add_tx_fee(trades, taker_fee, "taker")
    return trades


def _infer_periods_per_year(time_interval: str) -> float:
    if time_interval.endswith("m"):
        mins = int(time_interval[:-1])
        return (365 * 24 * 60) / mins
    if time_interval.endswith("h"):
        hrs = int(time_interval[:-1])
        return (365 * 24) / hrs
    if time_interval.endswith("d"):
        days = int(time_interval[:-1])
        return 365 / days
    raise ValueError(f"Unsupported time_interval: {time_interval}")


def newey_west_se_mean(x: np.ndarray, lags: int | None = None) -> tuple[float, int]:
    """
    Newey–West (HAC) standard error for the sample mean of x.

    Returns (se_hac, lags_used).

    Notes:
    - Uses Bartlett kernel weights.
    - If lags is None, uses an Andrews-style rule of thumb:
        L = floor(4 * (n/100)^(2/9))
      which is common in finance practice.
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = x.size
    if n < 2:
        return 0.0, 0

    mu = x.mean()
    u = x - mu

    if lags is None:
        L = int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))
    else:
        L = int(lags)

    L = max(0, min(L, n - 1))

    # gamma_0
    gamma0 = float(np.dot(u, u) / n)

    # long-run variance (Omega)
    omega = gamma0
    for ell in range(1, L + 1):
        w = 1.0 - (ell / (L + 1.0))  # Bartlett weight
        gamma_ell = float(np.dot(u[ell:], u[:-ell]) / n)
        omega += 2.0 * w * gamma_ell

    omega = max(omega, 0.0)  # numerical safety
    se = math.sqrt(omega / n) if omega > 0 else 0.0
    return se, L


def _p_value_two_sided_normal_approx(t: float) -> float:
    # two-sided p-value using Normal approximation
    z = abs(float(t))
    cdf = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    return float(2.0 * (1.0 - cdf))


def strategy_metrics_table(
    trades: pl.DataFrame,
    capital: float,
    time_interval: str,
    equity_col: str = "equity_curve_taker",
    pnl_col: str = "trade_net_taker_pnl",
    logret_col: str = "trade_log_return",
    hac_lags: int | None = None,
) -> pl.DataFrame:
    """
    1-row metrics table with percentage metrics + HAC t-stat for mean return.

    hac_lags:
      - None => automatic lag selection rule of thumb
      - int  => fixed lags for Newey–West
    """
    periods_per_year = _infer_periods_per_year(time_interval)
    sqrt_ann = float(np.sqrt(periods_per_year))

    df = trades.drop_nulls([equity_col])
    eq = df.select(pl.col(equity_col)).to_series()

    final_equity = float(eq[-1]) if eq.len() else float(capital)
    total_return = (final_equity / float(capital)) - 1.0

    peak = eq.cum_max()
    dd_ccy = eq - peak
    max_dd_ccy = float(dd_ccy.min()) if dd_ccy.len() else 0.0

    dd_pct = (eq / peak) - 1.0
    max_dd_pct = float(dd_pct.min()) if dd_pct.len() else 0.0

    eq_logret = (eq / eq.shift(1)).log()
    mu_eq = float(eq_logret.mean()) if eq_logret.len() else 0.0
    sd_eq = float(eq_logret.std()) if eq_logret.len() else 0.0
    sharpe = (mu_eq / sd_eq) * sqrt_ann if sd_eq > 0 else 0.0

    # PnL stats + pct-of-capital versions
    if pnl_col in df.columns:
        pnl = df.select(pl.col(pnl_col)).to_series()
        n_trades = int(pnl.len())

        win_mask = pnl > 0
        loss_mask = ~win_mask

        win_rate = float(win_mask.mean()) if n_trades else 0.0
        avg_win = float(pnl.filter(win_mask).mean()) if int(win_mask.sum()) else 0.0
        avg_loss = float(pnl.filter(loss_mask).mean()) if int(loss_mask.sum()) else 0.0
        ev_pnl = float(pnl.mean()) if n_trades else 0.0
        total_net_pnl = float(pnl.sum()) if n_trades else 0.0

        avg_win_pct = avg_win / float(capital) if capital else 0.0
        avg_loss_pct = avg_loss / float(capital) if capital else 0.0
        ev_pnl_pct = ev_pnl / float(capital) if capital else 0.0
        total_net_pnl_pct = total_net_pnl / float(capital) if capital else 0.0
    else:
        n_trades = int(df.height)
        win_rate = avg_win = avg_loss = ev_pnl = total_net_pnl = 0.0
        avg_win_pct = avg_loss_pct = ev_pnl_pct = total_net_pnl_pct = 0.0

    # EV on log returns (if available)
    ev_log = None
    if logret_col in df.columns:
        lr = df.select(pl.col(logret_col)).to_series()
        ev_log = float(lr.mean()) if lr.len() else 0.0

    # Choose series for HAC test of mean
    if logret_col in df.columns:
        r = df.select(pl.col(logret_col)).to_numpy().reshape(-1)
    elif pnl_col in df.columns and capital:
        r = (df.select(pl.col(pnl_col)).to_numpy().reshape(-1)) / float(capital)
    else:
        r = np.array([], dtype=float)

    r = r[np.isfinite(r)]
    n = int(r.size)

    if n >= 2:
        mean_r = float(r.mean())
        se_hac, L_used = newey_west_se_mean(r, lags=hac_lags)
        t_hac = (mean_r / se_hac) if se_hac > 0 else 0.0
        p_hac = _p_value_two_sided_normal_approx(t_hac)
    else:
        L_used = 0
        t_hac = 0.0
        p_hac = 1.0

    out = {
        "capital_start": float(capital),
        "equity_final": float(final_equity),
        "total_return_pct": float(total_return),
        "total_net_pnl": float(total_net_pnl),
        "total_net_pnl_pct": float(total_net_pnl_pct),

        "max_drawdown_ccy": float(max_dd_ccy),
        "max_drawdown_pct": float(max_dd_pct),

        "sharpe": float(sharpe),
        "no_periods": int(eq.len()),
        "no_trades": int(n_trades),

        "win_rate": float(win_rate),
        "avg_win_pnl": float(avg_win),
        "avg_win_pct": float(avg_win_pct),
        "avg_loss_pnl": float(avg_loss),
        "avg_loss_pct": float(avg_loss_pct),

        "ev_pnl_per_trade": float(ev_pnl),
        "ev_pnl_pct_per_trade": float(ev_pnl_pct),

        "hac_lags": int(L_used),
        "t_stat_hac": float(t_hac),
        "p_value_hac_approx": float(p_hac),
    }
    if ev_log is not None:
        out["ev_log_return_per_trade"] = float(ev_log)

    return pl.DataFrame([out])

def _trade_metrics_from_log_returns_pl(
    trade_results: pl.DataFrame,
    return_col: str,
    annualized_rate: float,
    prefix: str = ""
) -> Dict[str, float]:
    """
    Compute key metrics from a Polars DF that contains a log-return column.
    Expects:
      - return_col (e.g., 'trade_log_return' or 'trade_log_return_net')
    Optionally uses:
      - 'is_won' (if present); otherwise infer is_won = return_col > 0
    """
    if return_col not in trade_results.columns:
        raise ValueError(f"Missing column '{return_col}' in trade_results")

    # infer win/loss if not present
    df = trade_results
    if "is_won" not in df.columns:
        df = df.with_columns((pl.col(return_col) > 0).alias("is_won"))

    n = df.height
    if n == 0:
        return {
            f"{prefix}no_trades": 0,
            f"{prefix}win_rate": 0.0,
            f"{prefix}avg_win": 0.0,
            f"{prefix}avg_loss": 0.0,
            f"{prefix}ev": 0.0,
            f"{prefix}std": 0.0,
            f"{prefix}sharpe": 0.0,
            f"{prefix}total_log_return": 0.0,
            f"{prefix}compound_return": 1.0,
            f"{prefix}max_drawdown": 0.0,
        }

    win_rate = float(df.select(pl.col("is_won").mean()).item())
    avg_win = df.filter(pl.col("is_won")).select(pl.col(return_col).mean()).item()
    avg_loss = df.filter(~pl.col("is_won")).select(pl.col(return_col).mean()).item()

    avg_win = 0.0 if avg_win is None or np.isnan(avg_win) else float(avg_win)
    avg_loss = 0.0 if avg_loss is None or np.isnan(avg_loss) else float(avg_loss)

    ev = win_rate * avg_win + (1.0 - win_rate) * avg_loss

    r = df.select(pl.col(return_col)).to_series()
    mean_r = float(r.mean())
    std_r = float(r.std()) if r.len() > 1 else 0.0
    sharpe = (mean_r / std_r) * float(annualized_rate) if std_r > 0 else 0.0

    equity_curve = r.cum_sum()
    drawdown = equity_curve - equity_curve.cum_max()
    max_dd = float(drawdown.min()) if drawdown.len() else 0.0

    total_lr = float(r.sum())
    compound_return = float(np.exp(total_lr))

    return {
        f"{prefix}no_trades": int(n),
        f"{prefix}win_rate": float(win_rate),
        f"{prefix}avg_win": float(avg_win),
        f"{prefix}avg_loss": float(avg_loss),
        f"{prefix}ev": float(ev),
        f"{prefix}std": float(std_r),
        f"{prefix}sharpe": float(sharpe),
        f"{prefix}total_log_return": float(total_lr),
        f"{prefix}compound_return": float(compound_return),
        f"{prefix}max_drawdown": float(max_dd),
    }


import numpy as np
import polars as pl
import torch
import torch.nn as nn
from typing import Callable, List, Tuple, Optional

def eval_rolling_window_cv_pl(
    df: pl.DataFrame,
    features: List[str],
    target: str,
    model_factory: Callable[[], nn.Module],
    annualized_rate: float,
    train_window: int,
    test_window: int,
    step: Optional[int] = None,
    no_epochs: int = 2000,
    loss: Optional[nn.Module] = None,
    optimizer=None,
    lr: Optional[float] = None,
    taker_fee: Optional[float] = 0.00045,
    drop_nulls: bool = True,
    window_type: str = "rolling",  # <-- NEW: "rolling" or "expanding"
) -> Tuple[pl.DataFrame, pl.DataFrame]:
    """
    Rolling / walk-forward cross validation for Polars time series.

    window_type:
      - "rolling": fixed-length training window that slides forward
      - "expanding": training window expands from start (0) as we move forward

    Net metrics use round-trip taker fee in log space per bar:
        trade_log_return_net = trade_log_return + log(1 - 2*taker_fee)
    """
    df = df.with_row_index("row_idx")

    if step is None:
        step = test_window
    if loss is None:
        loss = nn.L1Loss()

    if window_type not in ("rolling", "expanding"):
        raise ValueError("window_type must be 'rolling' or 'expanding'")

    if drop_nulls:
        df = df.drop_nulls(features + [target])

    n = df.height
    if n < (train_window + test_window):
        raise ValueError(f"Not enough rows ({n}) for train_window+test_window ({train_window+test_window})")

    fold_rows = []
    oos_list = []

    fold_id = 0
    start = 0

    while True:
        train_start = start
        train_end = train_start + train_window
        test_end = train_end + test_window
        if test_end > n:
            break

        # --- TRAIN SLICE (rolling vs expanding)
        if window_type == "rolling":
            train_df = df.slice(train_start, train_window)
            train_info_start = train_start
            train_info_end = train_end
        else:
            # expanding: train from beginning up to train_end
            train_df = df.slice(0, train_end)
            train_info_start = 0
            train_info_end = train_end

        # --- TEST SLICE
        test_df = df.slice(train_end, test_window)

        row_idx = test_df.select("row_idx").to_series().to_list()

        # tensors
        X_train = torch.tensor(train_df.select(features).to_numpy(), dtype=torch.float32)
        y_train = torch.tensor(train_df.select(target).to_numpy(), dtype=torch.float32).reshape(-1, 1)
        X_test = torch.tensor(test_df.select(features).to_numpy(), dtype=torch.float32)
        y_test = torch.tensor(test_df.select(target).to_numpy(), dtype=torch.float32).reshape(-1, 1)

        # fresh model each fold
        model = model_factory()
        model.apply(init_weights)

        # train + predict
        y_hat = batch_train_reg(
            model,
            X_train,
            X_test,
            y_train,
            y_test,
            no_epochs=no_epochs,
            criterion=loss,
            optimizer=optimizer,
            logging=False,
            lr=lr,
        )

        trades = model_trade_results(y_test, y_hat).with_columns(pl.lit(fold_id).alias("fold_id"),pl.Series("row_idx", row_idx),)

        gross = _trade_metrics_from_log_returns_pl(
            trades, return_col="trade_log_return", annualized_rate=annualized_rate, prefix="gross_"
        )

        net = {}
        if taker_fee is not None:
            roundtrip_fee_log = float(np.log(1.0 - 2.0 * taker_fee))
            trades = trades.with_columns(
                pl.lit(roundtrip_fee_log).alias("tx_fee_log"),
                (pl.col("trade_log_return") + pl.lit(roundtrip_fee_log)).alias("trade_log_return_net"),
                (pl.col("trade_log_return") + pl.lit(roundtrip_fee_log)).cum_sum().alias("equity_curve_net"),
            )
            net = _trade_metrics_from_log_returns_pl(
                trades, return_col="trade_log_return_net", annualized_rate=annualized_rate, prefix="net_"
            )

        fold_rows.append({
            "fold_id": fold_id,
            "train_start": train_info_start,
            "train_end": train_info_end,
            "test_start": train_end,
            "test_end": test_end,
            "window_type": window_type,
            **gross,
            **net,
        })

        oos_list.append(trades)
        fold_id += 1
        start += step

    fold_metrics = pl.DataFrame(fold_rows) if fold_rows else pl.DataFrame()
    oos_trades = pl.concat(oos_list) if oos_list else pl.DataFrame()
    return fold_metrics, oos_trades

def wf_windows_from_ratios(N, train_ratio=0.75, test_ratio=0.05, min_test=30):
    train_window = int(train_ratio * N)
    test_window = max(min_test, int(test_ratio * N))
    step = test_window
    return train_window, test_window, step

def wf_windows_from_ratios(
    N: int,
    train_ratio: float = 0.75,
    test_ratio: float = 0.05,
    min_test: int = 30,
) -> Tuple[int, int, int]:
    """
    Compute walk-forward windows from dataset size ratios.

    Returns (train_window, test_window, step) with step = test_window.

    Notes:
    - Works best as a quick heuristic across many assets.
    - For serious runs, prefer time-meaningful windows (months/years worth of bars).
    """
    if N <= 0:
        raise ValueError("N must be positive")

    train_window = int(train_ratio * N)
    test_window = max(min_test, int(test_ratio * N))
    step = test_window

    if train_window + test_window > N:
        # shrink test window if needed
        test_window = max(1, N - train_window)
        step = test_window

    return train_window, test_window, step


def fold_summary_metrics(
    fold_metrics: pl.DataFrame,
    side: Literal["gross", "net"] = "net",
) -> Tuple[pl.DataFrame, Dict[str, Any]]:
    """
    Summarize fold results into a 1-row table + dict.

    side:
      - "gross": uses gross_* columns
      - "net":   uses net_* columns
    """
    prefix = f"{side}_"

    required = [
        f"{prefix}ev",
        f"{prefix}compound_return",
        f"{prefix}total_log_return",
        f"{prefix}max_drawdown",
    ]
    missing = [c for c in required if c not in fold_metrics.columns]
    if missing:
        raise ValueError(f"fold_metrics missing columns for side='{side}': {missing}")

    sharpe_col = f"{prefix}sharpe"
    has_sharpe = sharpe_col in fold_metrics.columns

    exprs = [
        pl.len().alias("folds"),
        pl.col(f"{prefix}ev").mean().alias(f"{prefix}ev_mean"),
        pl.col(f"{prefix}ev").std().alias(f"{prefix}ev_std"),
        pl.col(f"{prefix}compound_return").mean().alias(f"avg_{prefix}compound_return"),
        pl.col(f"{prefix}total_log_return").sum().alias(f"sum_{prefix}total_log_return"),
        pl.col(f"{prefix}max_drawdown").min().alias(f"worst_{prefix}max_dd"),
    ]
    if has_sharpe:
        exprs.append(pl.col(sharpe_col).mean().alias(f"avg_{prefix}sharpe"))

    df = fold_metrics.select(exprs)

    # plain dict
    d = df.row(0, named=True) if df.height else {}
    return df, d


def fold_consistency(
    fold_metrics: pl.DataFrame,
    side: Literal["gross", "net"] = "net",
) -> Tuple[pl.DataFrame, Dict[str, Any]]:
    """
    Fold consistency diagnostics: fraction profitable folds + distribution of fold total returns.

    Profitability criterion: total_log_return > 0 (per fold).
    """
    prefix = f"{side}_"
    col = f"{prefix}total_log_return"
    if col not in fold_metrics.columns:
        raise ValueError(f"fold_metrics missing '{col}'")

    df = fold_metrics.select([
        (pl.col(col) > 0).mean().alias("frac_profitable_folds"),
        pl.col(col).min().alias("min_fold_total_log_return"),
        pl.col(col).median().alias("median_fold_total_log_return"),
        pl.col(col).max().alias("max_fold_total_log_return"),
        pl.col(col).sum().alias("sum_fold_total_log_return"),
    ])

    d = df.row(0, named=True) if df.height else {}
    return df, d


def fold_detail_table(
    fold_metrics: pl.DataFrame,
    include_gross: bool = True,
    include_net: bool = True,
) -> pl.DataFrame:
    """
    A clean per-fold table for reporting and debugging.
    """
    cols = []
    for c in ["fold_id", "train_start", "train_end", "test_start", "test_end", "window_type"]:
        if c in fold_metrics.columns:
            cols.append(c)

    if include_gross:
        for c in ["gross_ev", "gross_total_log_return", "gross_compound_return", "gross_max_drawdown", "gross_sharpe"]:
            if c in fold_metrics.columns:
                cols.append(c)

    if include_net:
        for c in ["net_ev", "net_total_log_return", "net_compound_return", "net_max_drawdown", "net_sharpe"]:
            if c in fold_metrics.columns:
                cols.append(c)

    return fold_metrics.select(cols).sort("fold_id") if "fold_id" in fold_metrics.columns else fold_metrics.select(cols)


def build_oos_equity_curve(
    oos_trades: pl.DataFrame,
    return_col: str = "trade_log_return_net",
    sort_col: str = "row_idx",
    out_prefix: str = "oos_",
) -> Tuple[pl.DataFrame, Dict[str, Any]]:
    """
    Build a stitched OOS equity curve from per-row log returns.

    Produces:
      - {out_prefix}equity_curve      (cumulative log return)
      - {out_prefix}equity_mult       (exp(cum log return))
      - {out_prefix}drawdown          (log drawdown)

    Returns (df, summary_dict)
    """
    if return_col not in oos_trades.columns:
        raise ValueError(f"Missing '{return_col}' in oos_trades")
    if sort_col not in oos_trades.columns:
        # fallback: if no sort col exists, use row order
        df = oos_trades.with_row_index("__idx").sort("__idx")
        sort_col = "__idx"
    else:
        df = oos_trades.sort(sort_col)

    eq_col = f"{out_prefix}equity_curve"
    mult_col = f"{out_prefix}equity_mult"
    dd_col = f"{out_prefix}drawdown"

    df = df.with_columns(
        pl.col(return_col).cum_sum().alias(eq_col),
    ).with_columns(
        pl.col(eq_col).exp().alias(mult_col),
        (pl.col(eq_col) - pl.col(eq_col).cum_max()).alias(dd_col),
    )

    summary = df.select([
        pl.col(eq_col).tail(1).alias("final_oos_log_return"),
        pl.col(mult_col).tail(1).alias("final_oos_multiplier"),
        pl.col(dd_col).min().alias("worst_oos_drawdown_log"),
    ])

    d = summary.row(0, named=True) if summary.height else {}
    return df, d