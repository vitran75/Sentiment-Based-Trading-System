from transformers import pipeline
import plotly.express as px
import pandas as pd
import plotly.graph_objects as go

# Assuming SentiAnalysis is in a file named sentiAnalysis.py
from sentiAnalysis import SentiAnalysis


class FinBert(SentiAnalysis):
    """
    Wrapper around ProsusAI/finbert using the Hugging Face pipeline.
    Produces a numeric sentiment_score for each news item.
    """

    def __init__(self):
        super().__init__()
        # Initialize the pipeline
        self.model = pipeline("sentiment-analysis", model="ProsusAI/finbert")
        self.mean_df = None  # To store the aggregated data

    def predict(self, text: str) -> dict:
        if not isinstance(text, str) or not text.strip():
            return {"label": "neutral", "score": 0.0}

        # Truncate text to 512 chars to prevent model crashes on long articles
        result = self.model(text[:512])[0]
        return {"label": result["label"], "score": result["score"]}

    def calc_sentiment_score(self) -> None:
        """
        Run FinBERT on each row and create 'sentiment_score' column.
        positive → +score, negative → -score, neutral → 0
        """
        if self.df is None:
            raise ValueError("No DataFrame stored. Call set_data() first.")

        col = self.detect_text_column()

        def convert(text):
            res = self.predict(text)
            label = res["label"].lower()
            score = res["score"]
            if label == "positive":
                return score
            if label == "negative":
                return -score
            return 0.0

        self.df["sentiment_score"] = self.df[col].apply(convert)

    def calculate_mean_score(self, freq='h') -> None:
        """
        Calculates the mean sentiment score based on a time frequency.
        freq: 'H' for Hourly, 'min' for Minute, 'D' for Daily.
        """
        if self.df is None or "sentiment_score" not in self.df.columns:
            # Run calculation if it hasn't been done yet
            self.calc_sentiment_score()

        if "Date Time" not in self.df.columns:
            raise ValueError("Missing 'Date Time' column in DataFrame.")

        # Ensure Date Time is actually a datetime object for resampling
        self.df['Date Time'] = pd.to_datetime(self.df['Date Time'])

        # Group by time and calculate mean
        # We use .resample() on the index, so we set the index first
        self.mean_df = (
            self.df.set_index('Date Time')
            .resample(freq)['sentiment_score']
            .mean()
            .reset_index()
        )

        # Drop time slots with no data to avoid gaps in the chart
        self.mean_df = self.mean_df.dropna()


    def plot_sentiment(self, column="sentiment_score") -> go.Figure:
        """
        Plots the sentiment. If mean scores exist, plots those. 
        Otherwise plots raw data.
        """
        # If mean_df exists, use it. Otherwise use self.df
        if self.mean_df is not None and not self.mean_df.empty:
            df_plot = self.mean_df
            title = f"{self.symbol} Mean Sentiment Score (Hourly)"
        elif self.df is not None and not self.df.empty:
            df_plot = self.df.sort_values("Date Time")
            title = f"{self.symbol} Raw Sentiment Score Timeline"
        else:
            raise ValueError("No data to plot. Run calculate_mean_score() first.")

        fig = px.bar(
            df_plot,
            x="Date Time",
            y=column,
            title=title
        )

        # Add a horizontal line at 0 for visual clarity
        fig.add_hline(y=0, line_dash="dash", line_color="gray")

        return fig