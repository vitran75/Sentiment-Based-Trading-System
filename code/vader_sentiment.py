"""
vader_sentiment.py
Lexicon-based sentiment analysis module using VADER.

This file provides:
- A reusable analyzer object
- A function to score headlines using VADER
- Helper functions for integration with your trading backtester
"""

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import pandas as pd


# Create the VADER analyzer once (fast + lightweight)
vader = SentimentIntensityAnalyzer()


def add_lexicon_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds a VADER lexicon sentiment score to a DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain a 'title' column (headline text).

    Returns
    -------
    pd.DataFrame
        Includes new column: 'lexicon_score' ∈ [-1, 1]
    """
    d = df.copy()

    if "title" not in d.columns:
        raise ValueError("DataFrame must contain a 'title' column for lexicon sentiment scoring.")

    # VADER compound score is the summary sentiment
    d["lexicon_score"] = d["title"].apply(
        lambda text: vader.polarity_scores(str(text))["compound"]
    )

    return d


def aggregate_lexicon_timeseries(df: pd.DataFrame, freq: str = "1H") -> pd.DataFrame:
    """
    Aggregates lexicon sentiment into a time series (e.g., hourly mean sentiment).

    Parameters
    ----------
    df : pd.DataFrame
        Must contain:
        - 'Date Time' column as timestamp
        - 'lexicon_score' column

    freq : str
        Resample frequency (default '1H')

    Returns
    -------
    pd.DataFrame
        Time-indexed DataFrame with column 'lexicon_mean'
    """

    temp = df.copy().set_index("Date Time")

    ts = (
        temp["lexicon_score"]
        .resample(freq)
        .mean()
        .to_frame("lexicon_mean")
        .dropna()
    )

    return ts
