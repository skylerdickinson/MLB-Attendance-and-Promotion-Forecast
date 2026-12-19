import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

import config
import features
import grids
import homestands
import model
import records
from errors import DataError


def run(data, spec, log=print):
    spec.validate()
    league, attendance, promos = features.read(data, spec.promotions)
    log("building features")
    frame = features.build(league, attendance, promos, spec)
    labeled = model.labeled(frame)
    if len(labeled) == 0:
        raise DataError("no games with attendance found for team %d" % spec.team)
    seasons = sorted(labeled["season"].unique())
    parts = []
    for horizon in config.HORIZONS:
        log("backtesting %s" % horizon)
        parts.append(model.backtest(frame, horizon, min_train=spec.min_train))
    bt = pd.concat(parts, ignore_index=True)
    summary = model.summarize(bt)
    by_season = model.summarize(bt, ("horizon", "model", "season"))
    log("measuring drivers")
    drivers = model.importance(frame, "gameday", spec.min_train)
    log("forecasting")
    forecast = model.forecast(frame, bt, spec.horizon)
    log("measuring opponent effects")
    opponents = model.lift(frame, "opp_id", "opp", spec.min_train, min_games=1)
    promotions = None
    tiers = None
    plan = model.promo_plan(forecast, None)
    if frame["promo"].sum() > 0:
        log("measuring promotion effects")
        promotions = model.lift(frame, "promo", "promo_name", spec.min_train)
        tiers = model.promo_tiers(frame, spec.min_train)
        plan = model.promo_plan(forecast, tiers)
    weekday, month = model.calendar(frame)
    team_name = league.loc[league["home_id"] == spec.team, "home"].dropna().iloc[0] if (league["home_id"] == spec.team).any() else "team %d" % spec.team
    games = bt.merge(frame[["game_pk", "date", "opp", "dow"]], on="game_pk")
    result = SimpleNamespace(spec=spec, team=team_name, frame=frame, seasons=seasons, test_seasons=sorted(bt["season"].unique()), games=games, summary=summary, by_season=by_season, drivers=drivers, forecast=forecast, opponents=opponents, promotions=promotions, tiers=tiers, plan=plan, weekday=weekday, month=month, labeled=len(labeled), upcoming=int((frame["status"] == "scheduled").sum()), best=model.best_model(summary, spec.horizon))
    result.data = Path(data)
    result.info = json.loads((result.data / "team.json").read_text()) if (result.data / "team.json").exists() else {}
    result.homestands = homestands.build(result, league)
    result.grids = grids.build(frame)
    result.records = records.build(league, spec.team, sorted(result.grids["recent"]["season"].unique()), result.data)
    return result
