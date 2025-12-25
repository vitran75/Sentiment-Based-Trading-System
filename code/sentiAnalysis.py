# sentiAnalysis.py
import pandas as pd


class SentiAnalysis:
    """
    Base class for sentiment analysis models.
    Stores:
      - DataFrame to score
      - symbol (ticker)
    """

    def __init__(self):
        self.df: pd.DataFrame | None = None
        self.symbol: str | None = None

    def set_symbol(self, symbol: str):
        self.symbol = symbol

    def set_data(self, df: pd.DataFrame):
        self.df = df

    def get_sentiment_scores(self) -> pd.DataFrame:
        if self.df is None:
            raise ValueError("No DataFrame stored. Call set_data() first.")
        return self.df

    def detect_text_column(self) -> str:
        """
        Try to find the text field in the news DataFrame.
        """
        if self.df is None or self.df.empty:
            raise ValueError("DataFrame is empty. Did you call set_data()?")

        candidates = ["title", "headline", "text", "summary"]
        for col in candidates:
            if col in self.df.columns:
                return col

        raise ValueError(
            f"No text column found. Available columns: {list(self.df.columns)}"
        )
