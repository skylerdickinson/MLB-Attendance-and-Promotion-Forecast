from pathlib import Path

import numpy as np
import pandas as pd

import config


def heat(win_pct):
    gap = win_pct - config.LEAGUE_WIN_PCT
    if gap > config.RECORD_BAND:
        return "green"
    if gap < -config.RECORD_BAND:
        return "red"
    return "yellow"


def read_playoffs(data):
    path = Path(data) / "playoffs.csv"
    if not path.exists():
        return {}
    table = pd.read_csv(path)
    return {int(s): int(g) for s, g in zip(table["season"], table["games"])}


def build(league, team, seasons, data):
    known = read_playoffs(data)
    mine = (league["home_id"] == team) | (league["away_id"] == team)
    rows = []
    for season in seasons:
        season = int(season)
        part = league[mine & (league["season"] == season)]
        done = part[(part["status"] == "final") & part["home_score"].notna() & part["away_score"].notna()]
        own = np.where(done["home_id"] == team, done["home_score"], done["away_score"]).astype(float)
        other = np.where(done["home_id"] == team, done["away_score"], done["home_score"]).astype(float)
        wins = int((own > other).sum())
        losses = int((own < other).sum())
        played = wins + losses
        pct = wins / played if played else float("nan")
        open_season = bool((part["status"] == "scheduled").any())
        if open_season:
            playoffs = "in progress"
        elif season in known:
            playoffs = "yes" if known[season] > 0 else "no"
        else:
            playoffs = "unknown"
        rows.append({"season": season, "wins": wins, "losses": losses, "win_pct": pct, "heat": heat(pct) if played else "yellow", "playoffs": playoffs, "postseason_games": known.get(season, 0)})
    return pd.DataFrame(rows, columns=["season", "wins", "losses", "win_pct", "heat", "playoffs", "postseason_games"])
