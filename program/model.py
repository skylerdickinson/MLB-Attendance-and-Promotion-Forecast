import numpy as np
import pandas as pd

import config
import features
import learners

MODELS = ("ridge", "boost", "blend")
BASELINES = ("last_season", "recent", "weekday_mean")


def columns(horizon, drop=()):
    num = [c for c in features.NUM + (features.FORM if horizon == "gameday" else []) if c not in drop]
    cat = [c for c in features.CAT if c not in drop]
    return num, cat


class Fitted:
    def __init__(self, train, horizon, drop=()):
        self.horizon = horizon
        self.num, self.cat = columns(horizon, drop)
        y = train["attendance"].to_numpy(float)
        groups = train["season"].to_numpy()
        self.ridge = learners.Ridge(self.num, self.cat).fit(train, y, groups)
        self.boost_columns = self.num + [c for c in self.cat if c != "opp_id"]
        self.boost = learners.Boost(self.boost_columns).fit(train, y)
        self.caps = train.groupby("new_park")["attendance"].max()
        self.cap_all = float(y.max())
        self.mean = float(y.mean())
        self.table = train.groupby(["dow", "night"])["attendance"].mean()

    def cap(self, frame):
        return frame["new_park"].map(self.caps).fillna(self.cap_all).to_numpy(float)

    def weekday(self, frame):
        keys = list(zip(frame["dow"], frame["night"]))
        return np.array([self.table.get(k, self.mean) for k in keys], dtype=float)

    def predict(self, frame):
        cap = self.cap(frame)
        ridge = np.clip(self.ridge.predict(frame), 0, cap)
        boost = np.clip(self.boost.predict(frame), 0, cap)
        out = {"ridge": ridge, "boost": boost, "blend": (ridge + boost) / 2}
        last = frame["prev_att"].fillna(self.mean).to_numpy(float)
        out["last_season"] = last
        if self.horizon == "gameday":
            out["recent"] = frame["att_long"].fillna(pd.Series(last, index=frame.index)).to_numpy(float)
        out["weekday_mean"] = self.weekday(frame)
        return out


def labeled(frame):
    return frame[frame["label"]]


def backtest(frame, horizon, drop=(), min_train=config.MIN_TRAIN_SEASONS):
    data = labeled(frame)
    seasons = sorted(data["season"].unique())
    tests = seasons[min_train:]
    if not tests:
        raise ValueError("need more than %d seasons with attendance, found %d" % (min_train, len(seasons)))
    parts = []
    for season in tests:
        train = data[data["season"] < season]
        if "promo" in drop:
            train = train[train["promo"] == 0]
        test = data[data["season"] == season]
        for name, pred in Fitted(train, horizon, drop).predict(test).items():
            parts.append(pd.DataFrame({"game_pk": test["game_pk"].to_numpy(), "season": season, "horizon": horizon, "model": name, "actual": test["attendance"].to_numpy(float), "pred": pred}))
    return add_intervals(pd.concat(parts, ignore_index=True))


def add_intervals(bt):
    bt = bt.copy()
    bt["low"] = np.nan
    bt["high"] = np.nan
    for model, group in bt.groupby("model"):
        for season in sorted(group["season"].unique()):
            past = group[group["season"] < season]
            if len(past) < config.MIN_INTERVAL_ROWS:
                continue
            resid = (past["actual"] - past["pred"]).to_numpy()
            rows = group.index[group["season"] == season]
            bt.loc[rows, "low"] = bt.loc[rows, "pred"] + np.quantile(resid, config.INTERVAL_LOW)
            bt.loc[rows, "high"] = bt.loc[rows, "pred"] + np.quantile(resid, config.INTERVAL_HIGH)
    return bt


def score(group):
    err = group["pred"] - group["actual"]
    inside = group["low"].notna()
    covered = ((group["actual"] >= group["low"]) & (group["actual"] <= group["high"]))[inside]
    total = ((group["actual"] - group["actual"].mean()) ** 2).sum()
    return pd.Series({
        "games": len(group),
        "mae": err.abs().mean(),
        "mape": (err.abs() / group["actual"]).mean(),
        "rmse": float(np.sqrt((err ** 2).mean())),
        "r2": 1 - (err ** 2).sum() / total if total > 0 else np.nan,
        "bias": err.mean(),
        "within_10pct": ((err.abs() / group["actual"]) <= 0.10).mean(),
        "interval_coverage": covered.mean() if inside.any() else np.nan,
    })


def summarize(bt, keys=("horizon", "model")):
    return bt.groupby(list(keys)).apply(score, include_groups=False).reset_index()


def best_model(summary, horizon):
    pool = summary[(summary["horizon"] == horizon) & summary["model"].isin(MODELS)]
    return pool.sort_values(["mae", "model"]).iloc[0]["model"]


def forecast(frame, bt, horizon, spec_exclude=()):
    data = labeled(frame)
    upcoming = frame[frame["status"] == "scheduled"]
    columns_out = ["game_pk", "date", "opp", "dow", "night", "predicted", "low", "high", "tier", "model", "horizon"]
    if len(upcoming) == 0:
        return pd.DataFrame(columns=columns_out)
    scores = summarize(bt)
    name = best_model(scores, horizon)
    fitted = Fitted(data, horizon)
    pred = fitted.predict(upcoming)[name]
    pool = bt[(bt["horizon"] == horizon) & (bt["model"] == name)]
    resid = (pool["actual"] - pool["pred"]).to_numpy()
    cap = fitted.cap(upcoming)
    out = pd.DataFrame({"game_pk": upcoming["game_pk"].to_numpy(), "date": upcoming["date"].to_numpy(), "opp": upcoming["opp"].to_numpy(), "dow": upcoming["dow"].to_numpy(), "night": upcoming["night"].to_numpy()})
    out["predicted"] = np.round(pred)
    out["low"] = np.round(np.clip(pred + np.quantile(resid, config.INTERVAL_LOW), 0, cap))
    out["high"] = np.round(np.clip(pred + np.quantile(resid, config.INTERVAL_HIGH), 0, cap))
    cuts = np.quantile(pred, [1 / 3, 2 / 3])
    out["tier"] = np.where(pred >= cuts[1], "high", np.where(pred >= cuts[0], "medium", "low"))
    out["model"] = name
    out["horizon"] = horizon
    return out


def importance(frame, horizon="gameday", min_train=config.MIN_TRAIN_SEASONS):
    data = labeled(frame)
    seasons = sorted(data["season"].unique())
    if len(seasons) <= min_train:
        raise ValueError("need more than %d seasons with attendance" % min_train)
    last = seasons[-1]
    train = data[data["season"] < last]
    test = data[data["season"] == last].reset_index(drop=True)
    fitted = Fitted(train, horizon)
    y = test["attendance"].to_numpy(float)
    base = np.abs(fitted.boost.predict(test) - y).mean()
    rng = np.random.default_rng(config.SEED)
    rows = []
    for name in fitted.boost_columns:
        rises = []
        for _ in range(config.REPEATS):
            shuffled = test.copy()
            shuffled[name] = rng.permutation(shuffled[name].to_numpy())
            rises.append(np.abs(fitted.boost.predict(shuffled) - y).mean() - base)
        rows.append({"feature": name, "mae_increase": float(np.mean(rises)), "spread": float(np.std(rises))})
    return pd.DataFrame(rows).sort_values("mae_increase", ascending=False).reset_index(drop=True)


def lift(frame, drop, group, min_train=config.MIN_TRAIN_SEASONS, min_games=config.EFFECT_MIN_GAMES):
    bt = backtest(frame, "preseason", drop=(drop,), min_train=min_train)
    bt = bt[bt["model"] == "blend"].merge(frame[["game_pk", "opp", "promo_name"]], on="game_pk")
    bt["residual"] = bt["actual"] - bt["pred"]
    if group == "promo_name":
        bt["residual"] = bt["residual"] - bt.loc[bt["promo_name"] == "", "residual"].mean()
        bt = bt[bt["promo_name"] != ""].copy()
        bt["promo_name"] = bt["promo_name"].str.split("; ")
        bt = bt.explode("promo_name")
    table = bt.groupby(group).agg(games=("actual", "size"), mean_attendance=("actual", "mean"), lift=("residual", "mean"), spread=("residual", "std")).reset_index()
    table["std_error"] = table["spread"] / np.sqrt(table["games"])
    table = table[table["games"] >= min_games].drop(columns="spread")
    return table.sort_values("lift", ascending=False).reset_index(drop=True)


def calendar(frame):
    data = labeled(frame)
    names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    by_day = data.groupby("dow")["attendance"].agg(["size", "mean"]).reset_index()
    by_day.columns = ["dow", "games", "mean_attendance"]
    by_day["day"] = [names[i] for i in by_day["dow"]]
    by_month = data.groupby("month")["attendance"].agg(["size", "mean"]).reset_index()
    by_month.columns = ["month", "games", "mean_attendance"]
    return by_day[["day", "games", "mean_attendance"]], by_month


def promo_tiers(frame, min_train=config.MIN_TRAIN_SEASONS):
    bt = backtest(frame, "preseason", drop=("promo",), min_train=min_train)
    bt = bt[bt["model"] == "blend"].merge(frame[["game_pk", "opp", "date", "promo_name"]], on="game_pk")
    bt["residual"] = bt["actual"] - bt["pred"]
    rank = bt.groupby("season")["pred"].rank(pct=True)
    bt["tier"] = np.where(rank > 2 / 3, "high", np.where(rank > 1 / 3, "medium", "low"))
    bt["promo_name"] = np.where(bt["promo_name"] == "", "none", bt["promo_name"])
    bt["promo_name"] = bt["promo_name"].str.split("; ")
    bt = bt.explode("promo_name")
    table = bt.groupby(["promo_name", "tier"]).agg(games=("actual", "size"), mean_attendance=("actual", "mean"), expected_without_promo=("pred", "mean"), lift=("residual", "mean"), spread=("residual", "std")).reset_index()
    table["std_error"] = table["spread"] / np.sqrt(table["games"])
    table = table.drop(columns="spread")
    table["raw_lift"] = table["lift"]
    quiet = table[table["promo_name"] == "none"].set_index("tier")["raw_lift"]
    table["lift"] = table["raw_lift"] - table["tier"].map(quiet).fillna(0)
    order = {"low": 0, "medium": 1, "high": 2}
    table["rank"] = table["tier"].map(order)
    return table.sort_values(["promo_name", "rank"]).drop(columns="rank").reset_index(drop=True)


def promo_plan(forecast, tiers):
    columns_out = ["date", "opp", "dow", "predicted", "best_promotion", "expected_lift", "std_error", "games_evidence", "expected_with_promo", "second_promotion", "second_lift"]
    if len(forecast) == 0 or tiers is None or len(tiers) == 0:
        return pd.DataFrame(columns=columns_out)
    weak = tiers[(tiers["tier"] == "low") & (tiers["promo_name"] != "none") & (tiers["games"] >= config.EFFECT_MIN_GAMES) & (tiers["lift"] > 0)].sort_values("lift", ascending=False)
    rows = []
    for game in forecast[forecast["tier"] == "low"].itertuples():
        if len(weak) == 0:
            continue
        best = weak.iloc[0]
        second = weak.iloc[1] if len(weak) > 1 else None
        rows.append({"date": game.date, "opp": game.opp, "dow": game.dow, "predicted": game.predicted, "best_promotion": best["promo_name"], "expected_lift": round(best["lift"]), "std_error": round(best["std_error"]), "games_evidence": int(best["games"]), "expected_with_promo": round(game.predicted + best["lift"]), "second_promotion": "" if second is None else second["promo_name"], "second_lift": np.nan if second is None else round(second["lift"])})
    return pd.DataFrame(rows, columns=columns_out)
