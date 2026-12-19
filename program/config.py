import os
from pathlib import Path

TEAM_ID = 140
FIRST_SEASON = 2012
EXCLUDE_SEASONS = (2020,)
NEW_PARK_FROM = 2020
MIN_TRAIN_SEASONS = 3
SHRINK_GAMES = 30
RECENT_SHORT = 5
RECENT_LONG = 10
INTERVAL_LOW = 0.1
INTERVAL_HIGH = 0.9
MIN_INTERVAL_ROWS = 30
SEED = 7
HORIZONS = ("preseason", "gameday")
RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)
TREES = 120
RATE = 0.08
DEPTH = 3
MIN_LEAF = 15
LAMBDA = 1.0
BINS = 32
REPEATS = 10
API_URL = "https://statsapi.mlb.com"
PAUSE = 0.15
RETRIES = 3
TIMEOUT = 30
SAVE_EVERY = 50
FAIL_LIMIT = 5
FORECAST_ROWS = 40
EFFECT_MIN_GAMES = 5
HEAT_BAND = 0.08
PROMO_OPTIONS = 3
HOMESTAND_MAX_GAP = 10
COMPLETE_SEASON = 0.8
GRID_MIN_GAMES = 3
RECENT_SEASONS = 3
RECORD_BAND = 0.04
LEAGUE_WIN_PCT = 0.5
TREND_BAND = 0.03


def api_url():
    return os.environ.get("RA_API", API_URL)


def base_dir():
    return Path(os.environ.get("RA_HOME", Path(__file__).resolve().parent.parent))


def data_dir(team=TEAM_ID):
    return base_dir() / "data" / ("team_%d" % team)


def sample_dir():
    return base_dir() / "sample_data"


def out_dir():
    return base_dir() / "output"
