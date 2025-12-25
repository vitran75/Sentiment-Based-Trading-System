import requests
import pandas as pd
from datetime import datetime
import pytz
import yfinance as yf

from config import Config

EST = pytz.timezone("US/Eastern")


class APIClient:

    # -------------------------------
    #  NEWS ENDPOINT
    # -------------------------------
    @staticmethod
    def fetch_news(ticker: str) -> pd.DataFrame:
        """
        Calls RapidAPI news endpoint.
        """
        url = f"{Config.NEWS_API_URL}?symbol={ticker}&items=20"

        try:
            resp = requests.get(url, headers=Config.headers)
            data = resp.json()

            if "body" not in data:
                print("No 'body' in news response:", data)
                return pd.DataFrame()

            body = data["body"]

            if isinstance(body, list):
                df = pd.DataFrame(body)
            elif isinstance(body, dict):
                df = pd.DataFrame([body])
            else:
                return pd.DataFrame()

            if "pubDate" not in df.columns:
                return pd.DataFrame()

            df["Date Time"] = df["pubDate"].apply(
                lambda x: datetime.strptime(x, "%a, %d %b %Y %H:%M:%S %z")
            )
            df["Date Time"] = df["Date Time"].dt.tz_convert(EST)

            return df

        except Exception as e:
            print("Error contacting news API:", e)
            return pd.DataFrame()

    # -------------------------------
    #  PRICE HISTORY ENDPOINT (YFinance)
    # -------------------------------
    @staticmethod
    def get_price_history(ticker: str, earliest_datetime: pd.Timestamp) -> pd.DataFrame:
        # 1. Fetch Data
        df = yf.download(ticker, interval="5m", period="7d", progress=False, auto_adjust=False)

        if df.empty: return pd.DataFrame()

        # 2. Fix MultiIndex
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        # 3. Handle Timezones
        if df.index.tz is None:
            df.index = df.index.tz_localize("US/Eastern")
        else:
            df.index = df.index.tz_convert("US/Eastern")

        # 4. Reset Index
        df = df.reset_index()

        # 5. Rename Date Column
        if "Datetime" in df.columns:
            df.rename(columns={"Datetime": "Date Time"}, inplace=True)
        elif "Date" in df.columns:
            df.rename(columns={"Date": "Date Time"}, inplace=True)

        # 6. Filter by Earliest Date
        if "Date Time" in df.columns:
            if earliest_datetime.tzinfo is None:
                earliest_datetime = EST.localize(earliest_datetime)

            df = df[df["Date Time"] >= earliest_datetime]
            df = df.sort_values("Date Time").reset_index(drop=True)

            # --- THE FIX IS HERE ---
            # Create the 'Price' column that main.py expects by copying 'Close'
            if "Close" in df.columns:
                df["Price"] = df["Close"]
            # -----------------------

            return df

        return pd.DataFrame()