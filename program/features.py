from pathlib import Path

import numpy as np
import pandas as pd

import config
from errors import DataError

NUM = ["start_hour", "night", "opener", "holiday", "dh_second", "series_game", "series_len", "home_no", "days_rest", "prev_att", "tex_prev", "opp_prev", "new_park", "promo"]
CAT = ["opp_id", "dow", "month"]
FORM = ["tex_pct", "tex_l10", "tex_rd", "opp_pct", "opp_l10", "opp_rd", "att_short", "att_long"]


def read(data, promotions=None):
    data = Path(data)
    league_path = data / "league_games.csv"
    attendance_path = data / "attendance.csv"
    if not league_path.exists() or not attendance_path.exists():
        raise DataError("no data in %s; run fetch (or sample) first" % data)
    league = pd.read_csv(league_path)
    attendance = pd.read_csv(attendance_path)
    path = Path(promotions) if promotions else data / "promotions.csv"
    if promotions and not path.exists():
        raise DataError("promotions file not found: %s" % path)
    promos = pd.read_csv(path, encoding="utf-8-sig") if path.exists() else None
    if promos is not None and not {"date", "promo"} <= set(promos.columns):
        raise DataError("promotions file needs the columns date and promo")
    return league, attendance, promos


def prepare(league):
    league = league.copy()
    stamp = pd.to_datetime(league["start_utc"], utc=True, errors="coerce").dt.tz_localize(None)
    fallback = pd.to_datetime(league["date"]) + pd.Timedelta(hours=19)
    league["when"] = stamp.fillna(fallback).astype("datetime64[ns]")
    return league


def nanos(series):
    return series.to_numpy("datetime64[ns]").astype("int64")


def timeline(league):
    done = league[league["status"] == "final"].dropna(subset=["home_score", "away_score"])
    home = pd.DataFrame({"team": done["home_id"], "season": done["season"], "when": done["when"], "pk": done["game_pk"], "win": (done["home_score"] > done["away_score"]).astype(float), "diff": done["home_score"] - done["away_score"]})
    away = pd.DataFrame({"team": done["away_id"], "season": done["season"], "when": done["when"], "pk": done["game_pk"], "win": (done["away_score"] > done["home_score"]).astype(float), "diff": done["away_score"] - done["home_score"]})
    rows = pd.concat([home, away]).sort_values(["when", "pk"])
    book = {}
    for key, group in rows.groupby(["team", "season"], sort=False):
        book[key] = (nanos(group["when"]), np.concatenate([[0.0], np.cumsum(group["win"])]), np.concatenate([[0.0], np.cumsum(group["diff"])]))
    return book


def entering(book, team, season, stamp):
    entry = book.get((team, season))
    if entry is None:
        return 0, 0.0, 0.0, 0, 0.0
    times, wins, diff = entry
    k = int(np.searchsorted(times, stamp, side="left"))
    j = max(k - config.RECENT_LONG, 0)
    return k, wins[k], diff[k], k - j, wins[k] - wins[j]


def final_pct(book, team, season):
    entry = book.get((team, season))
    if entry is None or len(entry[0]) == 0:
        return np.nan
    return entry[1][-1] / len(entry[0])


def shrink(value, games, prior):
    prior = 0.5 if np.isnan(prior) else prior
    return (value + config.SHRINK_GAMES * prior) / (games + config.SHRINK_GAMES)


def holiday(date):
    month, day, weekday = date.month, date.day, date.weekday()
    memorial = month == 5 and weekday == 0 and day >= 25
    fourth = month == 7 and day == 4
    labor = month == 9 and weekday == 0 and day <= 7
    mothers = month == 5 and weekday == 6 and 8 <= day <= 14
    fathers = month == 6 and weekday == 6 and 15 <= day <= 21
    return int(memorial or fourth or labor or mothers or fathers)


def local_hour(when, night):
    try:
        local = when.dt.tz_localize("UTC").dt.tz_convert("America/Chicago")
        return local.dt.hour + local.dt.minute / 60.0
    except Exception:
        return pd.Series(np.where(night == 1, 19.0, 13.0), index=when.index)


def promo_map(promos):
    if promos is None or len(promos) == 0:
        return {}
    promos = promos.dropna(subset=["date", "promo"])
    promos = promos[promos["promo"].astype(str).str.strip() != ""]
    keys = pd.to_datetime(promos["date"]).dt.strftime("%Y-%m-%d")
    grouped = {}
    for key, name in zip(keys, promos["promo"].astype(str).str.strip()):
        grouped.setdefault(key, []).append(name)
    return {k: "; ".join(v) for k, v in grouped.items()}


def build(league, attendance, promos, spec):
    league = prepare(league[league["season"] >= spec.first_season])
    book = timeline(league)
    home = league[(league["home_id"] == spec.team) & league["status"].isin(["final", "scheduled"])]
    home = home.sort_values(["when", "game_pk"]).reset_index(drop=True)
    if len(home) == 0:
        raise DataError("no games found for team %d" % spec.team)
    home = home.merge(attendance.drop_duplicates("game_pk"), on="game_pk", how="left")
    stamps = nanos(home["when"])
    date = pd.to_datetime(home["date"])
    out = pd.DataFrame({"game_pk": home["game_pk"], "season": home["season"], "date": date.dt.strftime("%Y-%m-%d"), "when": home["when"], "status": home["status"], "opp_id": home["away_id"], "opp": home["away"], "attendance": home["attendance"]})
    out["dow"] = date.dt.weekday
    out["month"] = date.dt.month
    night = np.where(home["day_night"].isna(), 0, (home["day_night"] == "night").astype(int))
    out["night"] = night
    out["start_hour"] = local_hour(home["when"], out["night"]).to_numpy()
    out["home_no"] = out.groupby("season").cumcount() + 1
    out["opener"] = (out["home_no"] == 1).astype(int)
    out["holiday"] = date.map(holiday).to_numpy()
    out["dh_second"] = (home["doubleheader"].isin(["Y", "S"]) & (home["game_number"] == 2)).astype(int)
    out["series_game"] = home["series_game"].to_numpy(float)
    out["series_len"] = home["series_len"].to_numpy(float)
    rest = out.groupby("season")["when"].diff().dt.total_seconds() / 86400.0
    out["days_rest"] = rest
    out["new_park"] = int(spec.new_park_from > 0) * (out["season"] >= spec.new_park_from).astype(int)
    mapped = promo_map(promos)
    out["promo_name"] = out["date"].map(mapped).fillna("")
    out["promo"] = (out["promo_name"] != "").astype(int)
    columns = {name: [] for name in ["tex_prev", "opp_prev", "tex_pct", "tex_l10", "tex_rd", "opp_pct", "opp_l10", "opp_rd"]}
    for season, opp, stamp in zip(out["season"], out["opp_id"], stamps):
        for prefix, team in (("tex", spec.team), ("opp", opp)):
            prior = final_pct(book, team, season - 1)
            games, wins, diff, recent, recent_wins = entering(book, team, season, stamp)
            columns[prefix + "_prev"].append(prior)
            columns[prefix + "_pct"].append(shrink(wins, games, prior))
            columns[prefix + "_l10"].append(recent_wins / recent if recent else np.nan)
            columns[prefix + "_rd"].append(diff / (games + config.SHRINK_GAMES))
    for name, values in columns.items():
        out[name] = values
    out["label"] = (out["attendance"] > 0) & ~out["season"].isin(spec.exclude)
    known = out[out["label"]]
    season_mean = known.groupby("season")["attendance"].mean()
    ordered = list(season_mean.index)
    out["prev_att"] = [season_mean[[s for s in ordered if s < season][-1]] if any(s < season for s in ordered) else np.nan for season in out["season"]]
    short = np.full(len(out), np.nan)
    long = np.full(len(out), np.nan)
    for season, group in out.groupby("season"):
        k = known[known["season"] == season]
        times = nanos(k["when"])
        values = k["attendance"].to_numpy(float)
        for i in group.index:
            n = int(np.searchsorted(times, stamps[i], side="left"))
            if n == 0:
                short[i] = long[i] = out.at[i, "prev_att"]
            else:
                short[i] = values[max(n - config.RECENT_SHORT, 0):n].mean()
                long[i] = values[max(n - config.RECENT_LONG, 0):n].mean()
    out["att_short"] = short
    out["att_long"] = long
    return out
