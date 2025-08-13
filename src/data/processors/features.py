"""
Feature engineering for transportation data.

This module contains functions for creating features from raw and processed
transportation data for use in machine learning models.
"""
from typing import List, Optional, Union
import pandas as pd
import numpy as np
from datetime import datetime


def extract_time_features(
    df: pd.DataFrame, 
    time_column: str,
    prefix: str = ""
) -> pd.DataFrame:
    """Extract time-based features from a datetime column.
    
    Args:
        df: Input DataFrame
        time_column: Name of the datetime column
        prefix: Optional prefix for the new feature columns
        
    Returns:
        DataFrame with additional time-based features
    """
    if time_column not in df.columns:
        return df
        
    df = df.copy()
    
    # Ensure the column is datetime
    if not pd.api.types.is_datetime64_any_dtype(df[time_column]):
        df[time_column] = pd.to_datetime(df[time_column])
    
    # Extract time components
    prefix = f"{prefix}_" if prefix else ""
    
    # Basic time features
    df[f"{prefix}hour"] = df[time_column].dt.hour
    df[f"{prefix}minute"] = df[time_column].dt.minute
    df[f"{prefix}day_of_week"] = df[time_column].dt.dayofweek
    df[f"{prefix}day_of_month"] = df[time_column].dt.day
    df[f"{prefix}month"] = df[time_column].dt.month
    df[f"{prefix}is_weekend"] = df[time_column].dt.dayofweek.isin([5, 6]).astype(int)
    
    # Time of day categories (morning, afternoon, evening, night)
    bins = [0, 6, 12, 18, 24]
    labels = ['night', 'morning', 'afternoon', 'evening']
    df[f"{prefix}time_of_day"] = pd.cut(
        df[time_column].dt.hour, 
        bins=bins, 
        labels=labels,
        right=False
    )
    
    return df


def add_holiday_feature(
    df: pd.DataFrame, 
    date_column: str,
    country: str = 'US',
    subdiv: str = 'MA'
) -> pd.DataFrame:
    """Add a binary holiday indicator feature.
    
    Args:
        df: Input DataFrame
        date_column: Name of the date column
        country: Country code for holidays
        subdiv: Subdivision/state code
        
    Returns:
        DataFrame with holiday indicator column
    """
    try:
        import holidays
    except ImportError:
        print("Holidays package not installed. Install with: pip install holidays")
        return df
    
    df = df.copy()
    
    # Get holidays for the date range
    years = df[date_column].dt.year.unique()
    holiday_dates = []
    
    for year in years:
        holiday_dates.extend(holidays.country_holidays(
            country, subdiv=subdiv, years=year
        ).keys())
    
    # Create holiday indicator
    df[f"{date_column}_date"] = df[date_column].dt.date
    df["is_holiday"] = df[f"{date_column}_date"].isin(holiday_dates).astype(int)
    df = df.drop(f"{date_column}_date", axis=1)
    
    return df


def calculate_speed(
    df: pd.DataFrame,
    distance_col: str,
    time_col: str,
    new_col: str = "speed"
) -> pd.DataFrame:
    """Calculate speed from distance and time columns.
    
    Args:
        df: Input DataFrame
        distance_col: Name of the distance column (in meters)
        time_col: Name of the time column (in seconds)
        new_col: Name for the new speed column
        
    Returns:
        DataFrame with speed column added (in km/h)
    """
    df = df.copy()
    df[new_col] = (df[distance_col] / 1000) / (df[time_col] / 3600)  # km/h
    return df
