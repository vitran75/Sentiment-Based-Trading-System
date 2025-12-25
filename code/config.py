import os
from dotenv import load_dotenv

# Load .env file from project root
load_dotenv()

class Config:
    """
    Holds all configuration settings for external services.
    Loaded once and imported wherever needed.
    """

    NEWS_API_URL = "https://mboum-finance.p.rapidapi.com/v1/markets/news"
    HISTORY_API_URL = "https://mboum-finance.p.rapidapi.com/v1/markets/stock/history"
    # Load key from environment variables (now this works)
    RAPIDAPI_KEY = os.getenv("RAPIDAPI_KEY")
    RAPIDAPI_HOST = "mboum-finance.p.rapidapi.com"

    headers = {
        "X-RapidAPI-Key": RAPIDAPI_KEY,
        "X-RapidAPI-Host": RAPIDAPI_HOST,
    }
