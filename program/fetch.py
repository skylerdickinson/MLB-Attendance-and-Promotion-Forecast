import datetime
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

import config
from errors import FetchError

LEAGUE_COLUMNS = ["season", "game_pk", "date", "start_utc", "day_night", "state", "status", "home_id", "home", "away_id", "away", "home_score", "away_score", "venue", "doubleheader", "game_number", "series_game", "series_len"]
ATTENDANCE_COLUMNS = ["game_pk", "attendance"]
FINAL_STATES = ("Final", "Game Over", "Completed Early")


def get_json(path):
    url = config.api_url() + path
    last = None
    for attempt in range(config.RETRIES):
        try:
            with urllib.request.urlopen(url, timeout=config.TIMEOUT) as reply:
                return json.loads(reply.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, ValueError) as error:
            last = error
            time.sleep(0.5 * (attempt + 1))
    raise FetchError("could not read %s (%s)" % (url, last))


def classify(state, abstract):
    state = state or ""
    if state in FINAL_STATES or state.startswith("Completed"):
        return "final"
    if abstract == "P" and "Postponed" not in state and "Cancel" not in state:
        return "scheduled"
    return "other"


def parse_schedule(payload, season):
    rows = []
    for day in payload.get("dates", []):
        for game in day.get("games", []):
            home = game["teams"]["home"]
            away = game["teams"]["away"]
            status = game.get("status", {})
            state = status.get("detailedState")
            rows.append({
                "season": season,
                "game_pk": game["gamePk"],
                "date": game.get("officialDate") or day.get("date"),
                "start_utc": game.get("gameDate"),
                "day_night": game.get("dayNight"),
                "state": state,
                "status": classify(state, status.get("abstractGameCode")),
                "home_id": home["team"]["id"],
                "home": home["team"].get("name"),
                "away_id": away["team"]["id"],
                "away": away["team"].get("name"),
                "home_score": home.get("score"),
                "away_score": away.get("score"),
                "venue": game.get("venue", {}).get("name"),
                "doubleheader": game.get("doubleHeader"),
                "game_number": game.get("gameNumber"),
                "series_game": game.get("seriesGameNumber"),
                "series_len": game.get("gamesInSeries"),
            })
    return pd.DataFrame(rows, columns=LEAGUE_COLUMNS)


def parse_boxscore(payload):
    for item in payload.get("info", []):
        if str(item.get("label", "")).strip().lower() == "att":
            digits = re.sub(r"[^0-9]", "", str(item.get("value", "")))
            if digits:
                return int(digits)
    return None


def parse_feed(payload):
    value = payload.get("gameData", {}).get("gameInfo", {}).get("attendance")
    return int(value) if value else None


def attendance_of(game_pk):
    value = parse_boxscore(get_json("/api/v1/game/%d/boxscore" % game_pk))
    if value is None:
        value = parse_feed(get_json("/api/v1.1/game/%d/feed/live" % game_pk))
    return value


def teams():
    payload = get_json("/api/v1/teams?sportId=1")
    rows = [(t["id"], t["name"]) for t in payload.get("teams", [])]
    return sorted(rows, key=lambda r: r[1])


def read_or_empty(path, columns):
    path = Path(path)
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame(columns=columns)


POSTSEASON = "F,D,L,W,P,C"
PLAYOFF_COLUMNS = ["season", "games"]


def postseason_games(payload):
    return sum(len(day.get("games", [])) for day in payload.get("dates", []))


def update_playoffs(data, team, sports, seasons, refresh, log):
    path = Path(data) / "playoffs.csv"
    have = read_or_empty(path, PLAYOFF_COLUMNS)
    known = {int(s): int(g) for s, g in zip(have["season"], have["games"])}
    this_year = datetime.date.today().year
    for season in seasons:
        if season in known and season < this_year and not refresh:
            continue
        try:
            payload = get_json("/api/v1/schedule?sportId=%d&season=%d&gameType=%s&teamId=%d" % (sports(season), season, POSTSEASON, team))
        except FetchError:
            log("playoffs %d: not available" % season)
            continue
        known[season] = postseason_games(payload)
    pd.DataFrame(sorted(known.items()), columns=PLAYOFF_COLUMNS).to_csv(path, index=False)


def update(data, team=config.TEAM_ID, first_season=config.FIRST_SEASON, refresh=False, log=print):
    data = Path(data)
    data.mkdir(parents=True, exist_ok=True)
    league_path = data / "league_games.csv"
    attendance_path = data / "attendance.csv"
    league = read_or_empty(league_path, LEAGUE_COLUMNS)
    this_year = datetime.date.today().year
    have = set(league["season"].unique())
    open_seasons = set(league.loc[league["status"] == "scheduled", "season"].unique())
    todo = [s for s in range(first_season, this_year + 2) if refresh or s not in have or s in open_seasons or s >= this_year]
    for season in todo:
        fresh = parse_schedule(get_json("/api/v1/schedule?sportId=1&season=%d&gameType=R" % season), season)
        kept = league[league["season"] != season]
        league = pd.concat([part for part in (kept, fresh) if len(part)], ignore_index=True) if len(kept) or len(fresh) else fresh
        log("season %d: %d games" % (season, len(fresh)))
    league = league.sort_values(["season", "date", "game_pk"]).reset_index(drop=True)
    league.to_csv(league_path, index=False)
    update_playoffs(data, team, lambda season: 1, range(first_season, this_year + 1), refresh, log)
    cached = read_or_empty(attendance_path, ATTENDANCE_COLUMNS)
    if refresh:
        cached = cached.iloc[0:0]
    known = set(cached["game_pk"])
    need = league[(league["home_id"] == team) & (league["status"] == "final") & ~league["game_pk"].isin(known)]
    rows = cached.to_dict("records")
    failures = 0
    fetched = 0
    for pk in need["game_pk"]:
        try:
            value = attendance_of(int(pk))
            failures = 0
        except FetchError:
            failures += 1
            if failures >= config.FAIL_LIMIT:
                pd.DataFrame(rows, columns=ATTENDANCE_COLUMNS).to_csv(attendance_path, index=False)
                raise
            continue
        rows.append({"game_pk": int(pk), "attendance": value})
        fetched += 1
        if fetched % config.SAVE_EVERY == 0:
            pd.DataFrame(rows, columns=ATTENDANCE_COLUMNS).to_csv(attendance_path, index=False)
            log("attendance: %d of %d games" % (fetched, len(need)))
        time.sleep(config.PAUSE)
    pd.DataFrame(rows, columns=ATTENDANCE_COLUMNS).to_csv(attendance_path, index=False)
    return {"seasons": todo, "games": len(league), "attendance_fetched": fetched, "attendance_missing": int(len(need) - fetched)}
