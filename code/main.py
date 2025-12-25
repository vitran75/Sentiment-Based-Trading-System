import json
import numpy as np
import pandas as pd
import pytz
from flask import Flask, render_template, request, redirect
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from vader_sentiment import add_lexicon_sentiment
from api_client import APIClient
from FinBert import FinBert
import os

# ================================================
# File Paths
# ================================================
STATIC_DIR = os.path.join(os.path.dirname(__file__), "..", "static")
STATIC_DIR = os.path.abspath(STATIC_DIR)

if not os.path.exists(STATIC_DIR):
    os.makedirs(STATIC_DIR)

EST = pytz.timezone("US/Eastern")

app = Flask(
    __name__,
    template_folder=os.path.join(os.path.dirname(__file__), "templates"),
    static_folder=STATIC_DIR
)

sentimentAlgo = FinBert()
ticker_global = None


# ================================================
# NEWS HANDLING
# ================================================
def preprocess_news_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["Date Time"] = pd.to_datetime(df["pubDate"], utc=True).dt.tz_convert(EST)
    if "link" not in df.columns:
        df["link"] = ""

    df = df.sort_values("Date Time").reset_index(drop=True)
    return df


def get_news(ticker: str) -> pd.DataFrame:
    raw_df = APIClient.fetch_news(ticker)
    if raw_df.empty:
        return raw_df
    return preprocess_news_df(raw_df)


def score_news(df: pd.DataFrame) -> pd.DataFrame:
    sentimentAlgo.set_symbol(ticker_global or "")
    sentimentAlgo.set_data(df)
    sentimentAlgo.calc_sentiment_score()
    return sentimentAlgo.get_sentiment_scores()


def convert_headline_to_link(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["Headline"] = d.apply(
        lambda row: f'<a href="{row["link"]}" target="_blank">{row["title"]}</a>',
        axis=1
    )
    return d.drop(columns=["title", "link"], errors="ignore")


# ================================================
# PRICE PRINTING
# ================================================
def print_price_history(ticker: str):
    try:
        now = pd.Timestamp.now(tz=EST)
        df = APIClient.get_price_history(ticker, now - pd.Timedelta(days=1))

        if df is None or df.empty:
            print(f"\nNo price history for {ticker}\n")
            return

        df = df.sort_values("Date Time")

        print("\n==============================")
        print(f" PRICE HISTORY FOR {ticker}")
        print("==============================")

        for _, row in df.iterrows():
            dt = row["Date Time"]
            o = row["Open"]
            h = row["High"]
            l = row["Low"]
            c = row["Close"]
            print(f"{dt} | O:{o:.2f} H:{h:.2f} L:{l:.2f} C:{c:.2f}")

        print("==============================\n")

    except Exception as e:
        print("Price history error:", e)


# ================================================
# BACKTESTING UTILS
# ================================================
def compute_forward_returns(price_df: pd.DataFrame, horizon=1) -> pd.DataFrame:
    df = price_df.copy()
    df["future_open"] = df["Open"].shift(-horizon)
    df["forward_return"] = df["future_open"] / df["Open"] - 1
    return df.dropna(subset=["forward_return"])


def aggregate_sentiment_scores(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["finbert_mean", "lexicon_mean", "ensemble_mean"])

    s = df.copy()

    # Convert to datetime correctly
    s["Date Time"] = pd.to_datetime(s["Date Time"], utc=True).dt.tz_convert(EST)

    # Snap timestamp to 5-minute bucket
    s["bucket"] = s["Date Time"].dt.floor("5min")

    # Aggregate sentiment
    grouped = s.groupby("bucket").agg(
        finbert_mean=("sentiment_score", "mean"),      # <<< FIXED
        lexicon_mean=("lexicon_score", "mean"),
        ensemble_mean=("ensemble_score", "mean")
    )

    grouped.index.name = "Date Time"
    return grouped




def merge_price_and_sentiment(price_df, sentiment_df):
    # 1. PRICE: ensure proper datetime index
    p = price_df.copy()
    p["Date Time"] = pd.to_datetime(p["Date Time"])
    p = p.set_index("Date Time").sort_index()

    # 2. SENTIMENT: ensure proper datetime index
    s = sentiment_df.copy()
    s.index = pd.to_datetime(s.index)   # sentiment_ts already uses index called Date Time
    s = s.sort_index()

    # 3. MERGE by proper datetime
    merged = p.join(s, how="left")

    # 4. Forward-fill sentiment forward in time
    merged[["finbert_mean", "lexicon_mean", "ensemble_mean"]] = \
        merged[["finbert_mean", "lexicon_mean", "ensemble_mean"]].ffill()

    return merged




# ================================================
# STRATEGY LOGIC — DYNAMIC THRESHOLD
# ================================================
def apply_sentiment_strategy(df: pd.DataFrame):
    d = df.copy()

    mu = d["ensemble_mean"].mean()
    sigma = d["ensemble_mean"].std()

    if len(d["ensemble_mean"].dropna()) < 2:
        print("WARNING: Not enough sentiment data to compute dynamic thresholds.")
        # fallback thresholds
        upper = 0.05
        lower = -0.05
    else:
        mu = d["ensemble_mean"].mean()
        sigma = d["ensemble_mean"].std()
        upper = mu + 0.5 * sigma
        lower = mu - 0.5 * sigma

    print("\n=== DYNAMIC THRESHOLDS ===")
    print(f"μ (mean):  {mu:.4f}")
    print(f"σ (std):   {sigma:.4f}")
    print(f"Upper:     {upper:.4f}")
    print(f"Lower:     {lower:.4f}")
    print("==========================\n")

    d["position"] = 0
    d.loc[d["ensemble_mean"] > upper, "position"] = 1
    d.loc[d["ensemble_mean"] < lower, "position"] = -1

    d["strategy_return"] = d["position"] * d["forward_return"]

    # Start with $100,000 capital
    initial_capital = 100000

    d["equity_curve"] = initial_capital * (1 + d["strategy_return"]).cumprod()
    d["buy_hold_curve"] = initial_capital * (1 + d["forward_return"]).cumprod()

    return d


# ================================================
# METRICS
# ================================================
def compute_backtest_metrics(df: pd.DataFrame) -> dict:
    strat = df["strategy_return"]
    buyhold = df["forward_return"]

    strategy_total_return = float(df["equity_curve"].iloc[-1] / df["equity_curve"].iloc[0] - 1)
    buyhold_total_return = float(df["buy_hold_curve"].iloc[-1] / df["buy_hold_curve"].iloc[0] - 1)

    strategy_sharpe = float(np.sqrt(252) * strat.mean() / (strat.std() + 1e-9))
    buyhold_sharpe = float(np.sqrt(252) * buyhold.mean() / (buyhold.std() + 1e-9))

    sentiment_return_corr = float(df["ensemble_mean"].corr(buyhold))

    return {
        "strategy_total_return": strategy_total_return,
        "buyhold_total_return": buyhold_total_return,
        "strategy_sharpe": strategy_sharpe,
        "buyhold_sharpe": buyhold_sharpe,
        "sentiment_return_corr": sentiment_return_corr,
        "final_strategy_value": float(df["equity_curve"].iloc[-1]),
        "final_buyhold_value": float(df["buy_hold_curve"].iloc[-1]),
    }


# ================================================
# PLOTTING
# ================================================
def plot_strategy_vs_buyhold(df, ticker):
    from time import time
    ts = int(time())

    filename = f"strategy_{ticker}_{ts}.png"
    filepath = os.path.join(STATIC_DIR, filename)

    plt.figure(figsize=(10, 5))
    plt.plot(df.index, df["equity_curve"], label="Sentiment Strategy")
    plt.plot(df.index, df["buy_hold_curve"], label=f"{ticker} Buy & Hold")
    plt.title(f"{ticker}: Strategy vs Buy & Hold ($100k starting)")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(filepath)
    plt.close()

    return filename


def plot_price_chart(ticker: str):
    from time import time
    ts = int(time())

    now = pd.Timestamp.now(tz=EST)
    df = APIClient.get_price_history(ticker, now - pd.Timedelta(days=5))

    if df is None or df.empty:
        return None

    filename = f"price_{ticker}_{ts}.png"
    filepath = os.path.join(STATIC_DIR, filename)

    plt.figure(figsize=(10, 4))
    plt.plot(df["Date Time"], df["Close"], label=f"{ticker} Price")
    plt.title(f"{ticker} — Last 5 Days Price")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(filepath)
    plt.close()

    return filename


# ================================================
# BACKTEST PIPELINE
# ================================================
def run_backtest(ticker: str, scored_news_df: pd.DataFrame):

    now = pd.Timestamp.now(tz=EST)

    # 1. Load price data
    price_df = APIClient.get_price_history(ticker, now - pd.Timedelta(days=1))
    if price_df is None or price_df.empty:
        print("No price data for backtest.")
        return None, None, None

    # 2. Compute forward returns ON price_df
    price_with_ret = compute_forward_returns(price_df)

    # 3. Aggregate sentiment time series
    sentiment_ts = aggregate_sentiment_scores(scored_news_df)

    # 4. Merge price + sentiment properly
    merged = merge_price_and_sentiment(price_with_ret, sentiment_ts)

    if merged is None or merged.empty:
        print("ERROR: merged dataframe empty — cannot perform "
              "")
        return None, None, None

    # 5. Ensure DateTime index (merge already sets it, but safe)
    merged.index = pd.to_datetime(merged.index)
    merged = merged.sort_index()

    # 6. Run strategy
    results = apply_sentiment_strategy(merged)

    # 7. Compute metrics + plots
    metrics = compute_backtest_metrics(results)
    strategy_file = plot_strategy_vs_buyhold(results, ticker)

    # 8. Debug prints
    print("Price rows:", len(price_df))
    print("Sentiment rows (raw):", len(scored_news_df))
    print("Sentiment rows (agg):", len(sentiment_ts))
    print("Merged rows before drop:", len(merged))
    print("Merged rows after strategy:", len(results))
    print("PRICE DF ROWS:", len(price_df))

    return metrics, strategy_file, results


def make_backtest_output_table(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Map numeric position to human-readable signal
    df["signal"] = df["position"].map({
        1: "BUY",
        -1: "SELL",
        0: "HOLD"
    })

    cols = [
        "Open",
        "future_open",
        "forward_return",
        "ensemble_mean",
        "signal",
        "position",
        "strategy_return",
        "equity_curve",
        "buy_hold_curve",
    ]

    out = df[cols].copy()  # ← NO truncation, return full dataset

    out = out.round({
        "Open": 2,
        "future_open": 2,
        "forward_return": 5,
        "ensemble_mean": 4,
        "strategy_return": 5,
        "equity_curve": 2,
        "buy_hold_curve": 2
    })

    # Ensure index is datetime before formatting
    if not isinstance(out.index, pd.DatetimeIndex):
        out.index = pd.to_datetime(out.index, errors="coerce")

    out.index = out.index.strftime("%Y-%m-%d %H:%M")
    out.index.name = "Date Time"

    return out




# ================================================
# ROUTES
# ================================================
@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/analyze", methods=["GET", "POST"])
def analyze():
    if request.method == "GET":
        return redirect("/")  # redirect to main page
    global ticker_global

    ticker = request.form["ticker"].strip().upper()
    ticker_global = ticker

    news_df = get_news(ticker)
    if news_df.empty:
        return render_template("analysis.html", ticker=ticker, error="No news available.")

    scored_news = score_news(news_df)
    scored_news = add_lexicon_sentiment(scored_news)

    # Ensemble (FinBERT + VADER)
    scored_news["ensemble_score"] = (
        0.7 * scored_news["sentiment_score"] +
        0.3 * scored_news["lexicon_score"]
    )
    print_price_history(ticker)

    price_file = plot_price_chart(ticker)

    metrics, strategy_file, results = run_backtest(ticker, scored_news)

    if results is None or results.empty:
        return render_template(
            "analysis.html",
            ticker=ticker,
            error="Not enough sentiment data to run a backtest for this stock."
        )

    # Create dashboard-ready table
    backtest_table_df = make_backtest_output_table(results) #full day
    backtest_table_html = backtest_table_df.to_html(
        classes="table table-striped table-bordered table-sm",
        escape=False
    )

    display_df = convert_headline_to_link(scored_news)

    return render_template(
        "analysis.html",
        ticker=ticker,
        price_plot=price_file,
        strategy_plot=strategy_file,
        mean_sentiment=round(scored_news["sentiment_score"].mean(), 4),
        lex_mean=round(scored_news["lexicon_score"].mean(), 4),
        ensemble_mean=round(scored_news["ensemble_score"].mean(), 4),
        metrics=metrics,
        table=display_df.to_html(classes="mystyle", escape=False, render_links=True),
        backtest_table=backtest_table_html
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=81, debug=False)
