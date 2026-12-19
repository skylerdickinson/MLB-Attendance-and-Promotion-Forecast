import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "program"))

import config
import engine
import fetch
import outputs
import promotions
import sample_data
from errors import DataError, FetchError
from spec import Spec


def seasons_arg(text):
    return tuple(int(x) for x in text.split(",") if x.strip())


def parser():
    p = argparse.ArgumentParser(prog="attendance.py", description="Home attendance forecasting for one MLB team")
    sub = p.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fetch", help="download schedules, scores and attendance from the MLB Stats API")
    f.add_argument("--team", type=int, default=config.TEAM_ID)
    f.add_argument("--first-season", type=int, default=config.FIRST_SEASON)
    f.add_argument("--data", default=None)
    f.add_argument("--refresh", action="store_true")
    sub.add_parser("teams", help="list team ids")
    s = sub.add_parser("sample", help="write a simulated data set")
    s.add_argument("--data", default=None)
    s.add_argument("--seed", type=int, default=config.SEED)
    q = sub.add_parser("promotions", help="write a promotions.csv listing every home game, ready to fill in")
    q.add_argument("--team", type=int, default=config.TEAM_ID)
    q.add_argument("--first-season", type=int, default=config.FIRST_SEASON)
    q.add_argument("--data", default=None)
    r = sub.add_parser("run", help="backtest, forecast and write reports")
    r.add_argument("--team", type=int, default=config.TEAM_ID)
    r.add_argument("--first-season", type=int, default=config.FIRST_SEASON)
    r.add_argument("--exclude-seasons", type=seasons_arg, default=config.EXCLUDE_SEASONS)
    r.add_argument("--new-park-from", type=int, default=config.NEW_PARK_FROM)
    r.add_argument("--horizon", default="preseason", choices=config.HORIZONS)
    r.add_argument("--min-train", type=int, default=config.MIN_TRAIN_SEASONS)
    r.add_argument("--promotions", default=None)
    r.add_argument("--data", default=None)
    r.add_argument("--out", default=None)
    r.add_argument("--quiet", action="store_true")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "teams":
            for team_id, name in fetch.teams():
                print("%d  %s" % (team_id, name))
            return 0
        if args.command == "sample":
            path = sample_data.generate(args.data or config.sample_dir(), args.seed)
            print("simulated data written to %s" % path)
            return 0
        if args.command == "promotions":
            data = Path(args.data) if args.data else config.data_dir(args.team)
            path, count = promotions.template(data, args.team, args.first_season)
            print("wrote %s with %d home games; type a promotion name in the promo column for the games that had one, then save it with the same name" % (path, count))
            return 0
        if args.command == "fetch":
            data = Path(args.data) if args.data else config.data_dir(args.team)
            info = fetch.update(data, args.team, args.first_season, args.refresh)
            print("%d games on file; %d attendance figures downloaded, %d missing; saved in %s" % (info["games"], info["attendance_fetched"], info["attendance_missing"], data))
            return 0
        spec = Spec(args.team, args.first_season, tuple(args.exclude_seasons), args.new_park_from, args.horizon, args.promotions, args.min_train)
        data = Path(args.data) if args.data else config.data_dir(args.team)
        out = Path(args.out) if args.out else config.out_dir() / ("team_%d" % args.team)
        log = (lambda *_: None) if args.quiet else (lambda m: print(m, file=sys.stderr))
        result = engine.run(data, spec, log)
        files = outputs.write_all(result, out)
        best = result.summary[(result.summary["horizon"] == args.horizon) & (result.summary["model"] == result.best)].iloc[0]
        base = result.summary[(result.summary["horizon"] == args.horizon) & (result.summary["model"] == "weekday_mean")].iloc[0]
        print("%s: %d games with attendance, seasons %d to %d" % (result.team, result.labeled, result.seasons[0], result.seasons[-1]))
        print("%s horizon, best model %s: average error %.0f fans (%.1f%%), simple weekday average %.0f fans" % (args.horizon, result.best, best["mae"], 100 * best["mape"], base["mae"]))
        print("forecast for %d upcoming home games" % len(result.forecast))
        for name in files:
            print("wrote %s" % (out / name))
        return 0
    except (DataError, FetchError, ValueError) as error:
        print("error: %s" % error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
