import datetime
import json
from pathlib import Path

import numpy as np
import pandas as pd

import config
import features
from fetch import ATTENDANCE_COLUMNS, LEAGUE_COLUMNS

DOW = [-3000, -3500, -2500, -1000, 4500, 6500, 3000]
MONTH = {3: -2500, 4: -1500, 5: -500, 6: 1500, 7: 2500, 8: 1000, 9: -2000}
PROMOS = {"Fireworks": 4200, "Bobblehead": 3000, "Giveaway": 2500, "Kids free tickets": 6000, "Charity night": 1800}
RIVALS = {101: 5500, 102: 4000}
CAP_OLD = 48000
CAP_NEW = 40000
TEAMS = [config.TEAM_ID] + [100 + i for i in range(1, 30)]


def season_games(season, rng, strength, counter, cutoff):
    start = datetime.date(season, 4, 1)
    rows = []
    for block in range(54):
        first = start + datetime.timedelta(days=int(round(block * 179 / 53)))
        order = rng.permutation(TEAMS)
        for pair in range(15):
            home, away = int(order[2 * pair]), int(order[2 * pair + 1])
            if rng.random() < 0.5:
                home, away = away, home
            for k in range(3):
                rows.append((first + datetime.timedelta(days=k), pair, k + 1, home, away))
    rows.sort(key=lambda r: (r[0], r[1]))
    return rows


def generate(path, seed=config.SEED, seasons=range(2014, 2027)):
    rng = np.random.default_rng(seed)
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    league = []
    attendance = []
    promos = []
    level = 28000.0
    prev_pct = {}
    pk = 700000
    cutoff = datetime.date(max(seasons), 7, 31)
    for season in seasons:
        strength = {t: rng.normal(0, 0.3) for t in TEAMS}
        wins = {t: 0 for t in TEAMS}
        games = {t: 0 for t in TEAMS}
        level += rng.normal(0, 1200)
        home_no = 0
        for date, pair, series_game, home, away in season_games(season, rng, strength, pk, cutoff):
            pk += 1
            night = date.weekday() != 6 and rng.random() < 0.9
            stamp = (datetime.datetime.combine(date, datetime.time(0, 5)) + datetime.timedelta(days=1)) if night else datetime.datetime.combine(date, datetime.time(18, 5))
            final = not (season == max(seasons) and date > cutoff)
            row = {"season": season, "game_pk": pk, "date": date.isoformat(), "start_utc": stamp.strftime("%Y-%m-%dT%H:%M:%SZ"), "day_night": "night" if night else "day", "state": "Final" if final else "Scheduled", "status": "final" if final else "scheduled", "home_id": home, "home": "Sample Club" if home == config.TEAM_ID else "Opponent %02d" % (home - 100), "away_id": away, "away": "Sample Club" if away == config.TEAM_ID else "Opponent %02d" % (away - 100), "home_score": None, "away_score": None, "venue": "Sample Park", "doubleheader": "N", "game_number": 1, "series_game": series_game, "series_len": 3}
            if final:
                edge = strength[home] - strength[away]
                hs = int(rng.poisson(4.4 * np.exp(0.5 * edge + 0.04)))
                aws = int(rng.poisson(4.4 * np.exp(-0.5 * edge)))
                if hs == aws:
                    hs += 1
                row["home_score"], row["away_score"] = hs, aws
            if home == config.TEAM_ID:
                home_no += 1
                if final:
                    pct = (wins[home] + 10) / (games[home] + 20)
                    prev = prev_pct.get(season - 1, 0.5)
                    opener = 1 if home_no == 1 else 0
                    value = level + DOW[date.weekday()] + MONTH.get(date.month, 0)
                    value += (0 if night or date.weekday() >= 5 else -1500) + 8000 * opener + 4500 * features.holiday(pd.Timestamp(date))
                    value += RIVALS.get(away, 0) + 14000 * (pct - 0.5) + 5000 * (prev - 0.5) + rng.normal(0, 1700)
                    if rng.random() < 0.15:
                        name = list(PROMOS)[int(rng.integers(0, len(PROMOS)))]
                        value += PROMOS[name]
                        promos.append({"date": date.isoformat(), "promo": name})
                    cap = CAP_OLD if season < config.NEW_PARK_FROM else CAP_NEW
                    value = 0 if season in config.EXCLUDE_SEASONS else int(np.clip(value, 9000, cap * 0.99))
                    attendance.append({"game_pk": pk, "attendance": value})
            if final:
                for team, won in ((home, row["home_score"] > row["away_score"]), (away, row["away_score"] > row["home_score"])):
                    games[team] += 1
                    wins[team] += int(won)
            league.append(row)
        prev_pct[season] = wins[config.TEAM_ID] / max(games[config.TEAM_ID], 1)
    pd.DataFrame(league, columns=LEAGUE_COLUMNS).to_csv(path / "league_games.csv", index=False)
    pd.DataFrame(attendance, columns=ATTENDANCE_COLUMNS).to_csv(path / "attendance.csv", index=False)
    pd.DataFrame(promos).to_csv(path / "promotions.csv", index=False)
    truth = {"weekday": DOW, "month": MONTH, "promotions": PROMOS, "rivals": RIVALS, "opener": 8000, "holiday": 4500, "win_pct_slope": 14000, "last_season_slope": 5000, "noise": 1700}
    (path / "truth.json").write_text(json.dumps(truth, indent=1))
    return path
