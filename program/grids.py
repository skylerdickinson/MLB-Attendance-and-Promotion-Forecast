import numpy as np
import pandas as pd

import config
import homestands

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def summarize(data, key, names):
    table = data.groupby(key)["attendance"].agg(["size", "mean"]).reset_index()
    table.columns = ["key", "games", "average"]
    table["label"] = [names[int(k) - (0 if key == "dow" else 1)] for k in table["key"]]
    return table


def trend(recent, totals):
    seasons = sorted(recent["season"].unique())
    solid = recent[recent["games"] >= config.GRID_MIN_GAMES]
    common = set.intersection(*[set(solid[solid["season"] == k]["month_name"]) for k in seasons]) if seasons else set()
    like = len(common) > 0 and len(seasons) > 1
    values = {}
    for k in seasons:
        part = solid[(solid["season"] == k) & solid["month_name"].isin(common)] if like else None
        values[k] = float((part["average"] * part["games"]).sum() / part["games"].sum()) if like else float(totals[k])
    first, last = seasons[0], seasons[-1]
    change = values[last] / values[first] - 1 if len(seasons) > 1 else 0.0
    verdict = "up" if change > config.TREND_BAND else "down" if change < -config.TREND_BAND else "flat"
    months = [m for m in MONTHS if m in common]
    return {"seasons": seasons, "values": values, "first": first, "last": last, "change": change, "verdict": verdict, "months": months, "like_for_like": like}


def build(frame):
    data = frame[frame["label"]]
    overall = float(data["attendance"].mean())
    days = summarize(data, "dow", DAYS)
    months = summarize(data, "month", MONTHS)
    for table in (days, months):
        table["vs_average"] = table["average"] / overall - 1
        table["heat"] = [homestands.heat(v) for v in table["vs_average"]]
    cells = data.groupby(["dow", "month"])["attendance"].agg(["size", "mean"]).reset_index()
    cells.columns = ["dow", "month", "games", "average"]
    cells = cells[cells["games"] >= config.GRID_MIN_GAMES].copy()
    cells["vs_average"] = cells["average"] / overall - 1
    cells["heat"] = [homestands.heat(v) for v in cells["vs_average"]]
    cells["day"] = [DAYS[int(d)] for d in cells["dow"]]
    cells["month_name"] = [MONTHS[int(m) - 1] for m in cells["month"]]
    last = sorted(data["season"].unique())[-config.RECENT_SEASONS:]
    recent = data[data["season"].isin(last)].groupby(["season", "month"])["attendance"].agg(["size", "mean"]).reset_index()
    recent.columns = ["season", "month", "games", "average"]
    recent["month_name"] = [MONTHS[int(m) - 1] for m in recent["month"]]
    totals = data[data["season"].isin(last)].groupby("season")["attendance"].mean()
    return {"trend": trend(recent, totals), "recent": recent, "recent_totals": totals, "overall": overall, "games": len(data), "days": days.drop(columns="key"), "months": months.drop(columns="key"), "matrix": cells}
