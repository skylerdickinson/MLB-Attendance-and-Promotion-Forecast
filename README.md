# Texas Rangers Attendance Forecast

A model that forecasts attendance for every Texas Rangers home game, shows how accurate that forecast was on past seasons, and estimates how much extra attendance promotions (bobbleheads, fireworks, Family Fun Tuesday, etc.) have drawn.

I built this to show the business analytics side of my work, alongside my player development and statistics projects. The question behind it is what a front office actually needs to decide: which dates will be weak, how much staff to schedule, and which nights need a promotion.

## How I approached it

1. **Pick a target that is public.** Attendance for every home game comes from the free MLB Stats API (2012 to 2026, with 2020 left out because of the pandemic).
2. **Use only what is known before the game.** Day of week, month, start time, opponent, holidays, and the team's record going into the game. Nothing from the future is allowed in.
3. **Compare against simple guesses.** A model only matters if it beats what a person would guess without it: last season's average, or the average for that day of the week.
4. **Test it honestly.** Each season is forecast using only the seasons before it (a walk-forward backtest), so the accuracy numbers are what it would have scored in real use.
5. **Measure promotions.** For each promotion, I compare the real crowd with what the model expected without knowing about it. The gap is the "lift."
6. **End with something usable.** Upcoming homestands are listed with a forecast range for each night, colored good, average, or needs a promotion.

## Results (real data)

- 891 home games forecast, 2015 to 2026, each forecast made before its season started.
- **The preseason forecast misses by about 4,900 fans per game (18%).** Guessing last season's average misses by about 5,900 (22%), and the weekday average misses by about 6,300 (26%). So the model is moderately better than the simple guesses, not dramatically.
- The model's edge shrinks in some seasons. In 2026 it beat the weekday average only slightly (about 2,990 vs. 3,060 fans).
- Day of the week is the biggest driver. Over all seasons, Tuesday is the weakest day and Saturday the strongest.

The full numbers for every method and season are in `output/team_140/accuracy_report.pdf`, and the readable report is `output/team_140/attendance_report.pdf`.

## Limits 

- **Attendance is tickets distributed, not revenue.** It counts free tickets too, and it is capped by stadium capacity. Real revenue decisions need the team's private ticket sales, pricing, and concessions data, which public sources don't have. This project shows the method; with that data the same approach would estimate dollars.
- **The promotions file is filled in by hand** from my own research into the team's promotions, and it has gaps. Some Family Fun Tuesdays and $1 Hot Dog Nights are not marked. Treat the promotion percentages as rough, and they show association, not cause.
- **Averages by day and month use all seasons since 2012.** Recent seasons can differ (for example, April has been the weakest month since 2023).
- Forecasts for the next season depend on that season's schedule and on promotions someone enters ahead of time.

## How to run it

Requires Python 3.

```
pip3 install -r requirements.txt
python3 attendance.py run
```

This reads the saved data in `data/team_140` and writes the PDF reports to `output/team_140`. To download newer games first, run `python3 attendance.py fetch`. To try it on simulated data with no download, run `python3 attendance.py sample`, then `python3 attendance.py run --data sample_data`.

More detail is in the `guides` folder.

## Running it for another team

The folder names use MLB's team number: `140` is the Texas Rangers. To see the number for every team, run:

```
python3 attendance.py teams
```

Then download and run any team by its number. For example, with a team number of 141:

```
python3 attendance.py fetch --team 141
python3 attendance.py run --team 141
```

The data and reports for that team are saved in their own `team_141` folders. Each team also needs its own promotions file, since MLB's data doesn't say which nights had promotions.

## What is in this folder

- `attendance.py` is the program you run.
- `program/` holds the code (data download, features, models, reports).
- `data/team_140/` holds the downloaded games, attendance, and the promotions file.
- `output/team_140/` holds the two PDF reports.
- `guides/` holds a how-to-run guide and a short conclusion.
