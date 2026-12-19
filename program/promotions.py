from pathlib import Path

import pandas as pd

import config
import features
from errors import DataError

NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def template(data, team=config.TEAM_ID, first_season=config.FIRST_SEASON):
    data = Path(data)
    target = data / "promotions.csv"
    if target.exists():
        raise DataError("%s already exists; rename or move it first" % target)
    league_path = data / "league_games.csv"
    if not league_path.exists():
        raise DataError("no data in %s; run fetch first" % data)
    league = pd.read_csv(league_path)
    league = league[(league["season"] >= first_season) & (league["home_id"] == team) & league["status"].isin(["final", "scheduled"])]
    if len(league) == 0:
        raise DataError("no home games found for team %d" % team)
    league = features.prepare(league).sort_values(["when", "game_pk"])
    attendance_path = data / "attendance.csv"
    crowd = pd.read_csv(attendance_path).drop_duplicates("game_pk") if attendance_path.exists() else pd.DataFrame(columns=["game_pk", "attendance"])
    league = league.merge(crowd, on="game_pk", how="left")
    dates = pd.to_datetime(league["date"])
    frame = pd.DataFrame({"date": dates.dt.strftime("%Y-%m-%d"), "day": [NAMES[i] for i in dates.dt.weekday], "opponent": league["away"], "attendance": league["attendance"], "promo": ""})
    frame.to_csv(target, index=False)
    return target, len(frame)
