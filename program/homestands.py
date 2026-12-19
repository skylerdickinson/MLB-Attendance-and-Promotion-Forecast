from types import SimpleNamespace

import numpy as np
import pandas as pd

import config

NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
LABELS = {"green": "Good night", "yellow": "Average night", "red": "Needs promotion"}


def reference(frame):
    data = frame[frame["label"]]
    counts = data.groupby("season").size()
    complete = counts[counts >= config.COMPLETE_SEASON * counts.max()]
    season = int(complete.index.max())
    return float(data.loc[data["season"] == season, "attendance"].mean()), season


def heat(ratio):
    if ratio > config.HEAT_BAND:
        return "green"
    if ratio < -config.HEAT_BAND:
        return "red"
    return "yellow"


def options(tiers):
    if tiers is None or len(tiers) == 0:
        return pd.DataFrame(columns=["promo_name", "lift", "std_error", "games"])
    weak = tiers[(tiers["tier"] == "low") & (tiers["promo_name"] != "none") & (tiers["games"] >= config.EFFECT_MIN_GAMES) & (tiers["lift"] > 0)]
    return weak.sort_values("lift", ascending=False)[["promo_name", "lift", "std_error", "games"]].reset_index(drop=True)


def split(forecast, league, team):
    dates = sorted(forecast["date"].unique())
    away = league[(league["away_id"] == team) & league["status"].isin(["final", "scheduled"])]["date"].astype(str).to_numpy()
    number = {}
    stand = 0
    previous = None
    for date in dates:
        if previous is not None:
            between = ((away > previous) & (away < date)).any()
            gap = (pd.Timestamp(date) - pd.Timestamp(previous)).days
            if between or gap > config.HOMESTAND_MAX_GAP:
                stand += 1
        number[date] = stand + 1
        previous = date
    return number


def build(result, league):
    forecast = result.forecast
    ref, season = reference(result.frame)
    empty = SimpleNamespace(reference=ref, season=season, band=config.HEAT_BAND, table=pd.DataFrame(), stands=pd.DataFrame())
    if len(forecast) == 0:
        return empty
    planned = result.frame.set_index("game_pk")["promo_name"]
    effects = result.opponents.set_index("opp")
    choices = options(result.tiers)
    number = split(forecast, league, result.spec.team)
    rows = []
    for game in forecast.sort_values(["date", "game_pk"]).itertuples():
        ratio = game.predicted / ref - 1
        color = heat(ratio)
        plan = str(planned.get(game.game_pk, ""))
        taken = set(plan.split("; "))
        row = {"homestand": number[game.date], "date": game.date, "day": NAMES[int(game.dow)], "opponent": game.opp, "opp_effect": np.nan, "opp_error": np.nan, "opp_games": np.nan, "forecast": game.predicted, "low": game.low, "high": game.high, "vs_average": ratio, "heat": color, "planned": plan}
        if game.opp in effects.index:
            row["opp_effect"] = effects.loc[game.opp, "lift"]
            row["opp_error"] = effects.loc[game.opp, "std_error"]
            row["opp_games"] = effects.loc[game.opp, "games"]
        pick = choices[~choices["promo_name"].isin(taken)].head(config.PROMO_OPTIONS) if color == "red" else choices.head(0)
        for k in range(config.PROMO_OPTIONS):
            have = k < len(pick)
            row["option_%d" % (k + 1)] = pick.iloc[k]["promo_name"] if have else ""
            row["lift_%d" % (k + 1)] = pick.iloc[k]["lift"] if have else np.nan
            row["error_%d" % (k + 1)] = pick.iloc[k]["std_error"] if have else np.nan
            row["games_%d" % (k + 1)] = pick.iloc[k]["games"] if have else np.nan
        rows.append(row)
    table = pd.DataFrame(rows)
    stands = table.groupby("homestand").agg(start=("date", "min"), end=("date", "max"), games=("date", "size"), average_forecast=("forecast", "mean"), green=("heat", lambda s: int((s == "green").sum())), yellow=("heat", lambda s: int((s == "yellow").sum())), red=("heat", lambda s: int((s == "red").sum()))).reset_index()
    return SimpleNamespace(reference=ref, season=season, band=config.HEAT_BAND, table=table, stands=stands)
