import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

import config
import grids
import homestands
import model

NAVY = colors.HexColor("#1f3a5f")
BLUE = "#2b6cb0"
ORANGE = "#d9822b"
GRAY = "#8a94a6"
SHEET = getSampleStyleSheet()
TITLE = ParagraphStyle("t", parent=SHEET["Title"], fontSize=20, textColor=NAVY)
HEAD = ParagraphStyle("h", parent=SHEET["Heading2"], fontSize=13, textColor=NAVY, spaceBefore=8, spaceAfter=4)
BODY = ParagraphStyle("b", parent=SHEET["BodyText"], fontSize=9.5, leading=13)
CELL = ParagraphStyle("c", parent=SHEET["BodyText"], fontSize=8, leading=10)
HCELL = ParagraphStyle("hc", parent=CELL, textColor=colors.white, fontName="Helvetica-Bold")

def figure_image(fig, width):
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    buffer.seek(0)
    ratio = fig.get_size_inches()[1] / fig.get_size_inches()[0]
    return Image(buffer, width=width, height=width * ratio)

def table(frame, widths):
    data = [[Paragraph(str(c), HCELL) for c in frame.columns]]
    for row in frame.itertuples(index=False):
        data.append([Paragraph(str(v), CELL) for v in row])
    t = Table(data, colWidths=[w * inch for w in widths], repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), NAVY), ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#999999")), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f4f6f9")]), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    return t

def whole(value):
    return "{:,.0f}".format(value)

def pct(value):
    return "" if value != value else "%.1f%%" % (100 * value)

def pick(result, horizon, model):
    s = result.summary
    return s[(s["horizon"] == horizon) & (s["model"] == model)].iloc[0]

def accuracy_table(result):
    rows = []
    for h in config.HORIZONS:
        r = pick(result, h, model.best_model(result.summary, h))
        rows.append(["Forecast %s" % TIMING[h].lower(), "%.1f%%" % (100 * (1 - r["mape"])), whole(r["mae"]), pct(r["mape"]), pct(r["within_10pct"]), pct(r["interval_coverage"])])
    h = result.spec.horizon
    for m, label in (("weekday_mean", "Simple guess: usual crowd for that day of the week"), ("last_season", "Simple guess: last season's average crowd")):
        r = pick(result, h, m)
        rows.append([label, "%.1f%%" % (100 * (1 - r["mape"])), whole(r["mae"]), pct(r["mape"]), pct(r["within_10pct"]), ""])
    return pd.DataFrame(rows, columns=["", "Accurate (100% minus average miss)", "Average miss (fans)", "Average miss (% of crowd)", "Games within 10%", "Real crowd inside the range"])


def accuracy_statement(result):
    h = result.spec.horizon
    best = pick(result, h, result.best)
    when = "before the season started" if h == "preseason" else "using the team's record and recent crowds up to the day of each game"
    return "Based on %d home games from %d to %d, with every game forecast %s and then compared with the crowd that really came, the forecast was %.1f%% accurate on average. It missed by about %s fans per game (%s of the crowd), and %s of games landed within 10%% of the forecast." % (int(best["games"]), result.test_seasons[0], result.test_seasons[-1], when, 100 * (1 - best["mape"]), whole(best["mae"]), pct(best["mape"]), pct(best["within_10pct"]))


def blue_box(text):
    cell = [Paragraph(text, ParagraphStyle("st", parent=BODY, fontSize=11, leading=15, spaceAfter=0))]
    t = Table([[cell]], colWidths=[7.2 * inch])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#eaf1fb")), ("BOX", (0, 0), (-1, -1), 1, NAVY), ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10), ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    return t


def statement_box(result):
    return blue_box(accuracy_statement(result))


def intro_text(result):
    return "This report projects attendance for every upcoming home game, breaks it down by day of the week and month using average attendance and opponent effect. Use it to plan promotional events, staffing and pricing."


def intro_box(result):
    return blue_box(intro_text(result))


def accuracy_story(result):
    h = result.spec.horizon
    best = pick(result, h, result.best)
    base = pick(result, h, "weekday_mean")
    story = [Paragraph("How accurate is the forecast?", HEAD), statement_box(result), Spacer(1, 8)]
    story.append(Paragraph("Accurate here means 100% minus the average miss as a share of the real crowd, so a forecast that is off by 8% on average is 92% accurate. The numbers below are the actual results of the test; nothing is estimated.", BODY))
    story.append(table(accuracy_table(result), [2.3, 1.1, 0.9, 0.9, 0.9, 1.1]))
    story.append(says_accuracy(result))
    if best["mae"] < base["mae"]:
        story.append(Paragraph("For comparison, simply guessing the usual crowd for that day of the week misses by %s fans, so this forecast is about %d%% closer than that guess." % (whole(base["mae"]), round(100 * (1 - best["mae"] / base["mae"]))), BODY))
    else:
        story.append(Paragraph("For comparison, simply guessing the usual crowd for that day of the week misses by %s fans, so on this data the forecast is not adding much." % whole(base["mae"]), BODY))
    story.append(season_chart(result))
    story.append(Paragraph("Blue is what really happened at each home game of the latest season tested; orange is what the forecast said beforehand. The closer the two lines, the better. Every method and season is in accuracy_report.pdf.", BODY))
    return story


def season_chart(result):
    games = result.games
    season = max(games["season"])
    fig, ax = plt.subplots(figsize=(10, 3.2))
    chosen = games[(games["season"] == season) & (games["horizon"] == result.spec.horizon) & (games["model"] == result.best)].sort_values("date")
    x = np.arange(len(chosen))
    ax.plot(x, chosen["actual"], color=BLUE, linewidth=1.8, label="What really happened")
    ax.plot(x, chosen["pred"], color=ORANGE, linewidth=1.8, label="What the forecast said")
    ax.set_title("%d home games: real attendance vs forecast" % season, fontsize=10)
    ax.set_xlabel("Home game number in the season", fontsize=8)
    ax.set_ylabel("Fans per game", fontsize=8)
    ax.legend(fontsize=8, frameon=False)
    ax.tick_params(labelsize=8)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    return figure_image(fig, 7.2 * inch)

def driver_chart(result):
    fig, ax = plt.subplots(figsize=(10, 3.4))
    d = result.drivers.head(10)
    ax.barh([FACTORS.get(f, f) for f in d["feature"]], d["mae_increase"], color=BLUE)
    ax.invert_yaxis()
    ax.set_title("What moves attendance the most (longer bar = bigger effect)", fontsize=9)
    ax.tick_params(labelsize=7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return figure_image(fig, 7.2 * inch)


def effects_table(frame, label):
    out = frame.copy()
    note = ["few games, rough" if g < config.EFFECT_MIN_GAMES else "" for g in out["games"]]
    out["mean_attendance"] = out["mean_attendance"].map(whole)
    out["lift"] = out["lift"].map(lambda v: "%+.0f" % v)
    out["std_error"] = out["std_error"].map(lambda v: "" if v != v else "%.0f" % v)
    out["games"] = out["games"].astype(int)
    out["note"] = note
    out.columns = [label, "Games", "Avg attendance", "Lift (fans)", "Give or take", "Note"]
    return out


def promo_table(frame):
    out = frame.copy()
    expected = out["mean_attendance"] - out["lift"]
    out["increase"] = out["lift"] / expected
    out = out.sort_values("increase", ascending=False).reset_index(drop=True)
    shown = pd.DataFrame({"Promotion": out["promo_name"], "Games": out["games"].astype(int), "Avg attendance": out["mean_attendance"].map(whole), "Lift (fans)": out["lift"].map(lambda v: "%+.0f" % v), "% increase": out["increase"].map(lambda v: "%+.1f%%" % (100 * v)), "Give or take": out["std_error"].map(lambda v: "" if v != v else "%.0f" % v), "Note": ["few games, rough" if g < config.EFFECT_MIN_GAMES else "" for g in out["games"]]})
    return out, shown


def heat_promotions(frame):
    out, shown = promo_table(frame)
    average = float((out["increase"] * out["games"]).sum() / out["games"].sum()) if len(out) else 0.0
    biggest = float((out["increase"] - average).abs().max()) if len(out) else 0.0
    data = [[Paragraph(str(c), HCELL) for c in shown.columns]] + [[Paragraph(str(v), CELL) for v in row] for row in shown.itertuples(index=False)]
    styles = [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#999999")), ("VALIGN", (0, 0), (-1, -1), "TOP")]
    for i, value in enumerate(out["increase"], start=1):
        styles.append(("BACKGROUND", (4, i), (4, i), lift_color(value - average, biggest)))
    t = Table(data, colWidths=[w * inch for w in (1.9, 0.6, 1.1, 0.9, 0.9, 0.9, 0.9)], repeatRows=1)
    t.setStyle(TableStyle(styles))
    return t


def blend(low, high, share):
    return colors.Color(*[a + (b - a) * share for a, b in zip(low.rgb(), high.rgb())])


def lift_color(value, biggest):
    share = 0 if biggest == 0 else max(-1.0, min(1.0, value / biggest))
    return blend(SHADE["yellow"], SHADE["green" if share >= 0 else "red"], abs(share))


def heat_effects(frame, label, widths):
    shown = effects_table(frame, label)
    biggest = float(frame["lift"].abs().max()) if len(frame) else 0.0
    data = [[Paragraph(str(c), HCELL) for c in shown.columns]] + [[Paragraph(str(v), CELL) for v in row] for row in shown.itertuples(index=False)]
    styles = [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#999999")), ("VALIGN", (0, 0), (-1, -1), "TOP")]
    for i, value in enumerate(frame["lift"], start=1):
        styles.append(("BACKGROUND", (3, i), (3, i), lift_color(value, biggest)))
    t = Table(data, colWidths=[w * inch for w in widths], repeatRows=1)
    t.setStyle(TableStyle(styles))
    return t


SHADE = {"green": colors.HexColor("#8fd19e"), "yellow": colors.HexColor("#ffe08a"), "red": colors.HexColor("#f28b82")}
TINT = {"green": colors.HexColor("#e6f5ea"), "yellow": colors.HexColor("#fff6d6"), "red": colors.HexColor("#fde3e1")}

def signed(value):
    return "%+.0f" % value

def effect_text(row):
    if row.opp_effect != row.opp_effect:
        return "no earlier home games against them"
    way = "more" if row.opp_effect >= 0 else "fewer"
    margin = "" if row.opp_error != row.opp_error else ", give or take %s" % whole(row.opp_error)
    return "%s %s fans than normal (%d %s%s)" % (whole(abs(row.opp_effect)), way, row.opp_games, "game" if row.opp_games == 1 else "games", margin)


def stand_table(group):
    head = ["Date", "Day", "Opponent", "Forecast (10%-90%)", "Vs average", "Night type"]
    data = [[Paragraph(h, HCELL) for h in head]]
    styles = [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#999999")), ("VALIGN", (0, 0), (-1, -1), "TOP")]
    for i, row in enumerate(group.itertuples(), start=1):
        data.append([Paragraph(v, CELL) for v in (pd.Timestamp(row.date).strftime("%b %d"), row.day, row.opponent, "%s (%s-%s)" % (whole(row.forecast), whole(row.low), whole(row.high)), "%+.0f%%" % (100 * row.vs_average), homestands.LABELS[row.heat])])
        styles.append(("BACKGROUND", (0, i), (-1, i), TINT[row.heat]))
        styles.append(("BACKGROUND", (3, i), (5, i), SHADE[row.heat]))
    t = Table(data, colWidths=[w * inch for w in (0.75, 0.55, 1.75, 2.0, 0.9, 1.25)], repeatRows=1)
    t.setStyle(TableStyle(styles))
    return t

def homestand_story(result):
    plan = result.homestands
    story = [Paragraph("Upcoming homestands: opponent effect and night heat map", HEAD)]
    if len(plan.table) == 0:
        story.append(Paragraph("No scheduled home games were found in the data. Run fetch again once the schedule is published.", BODY))
        return story
    story.append(Paragraph("Each night's forecast is compared with this team's average crowd of %s fans per home game in %d, the latest complete season. Green: more than %d%% above that average, a good night. Yellow: within %d%% of it, an average night. Red: more than %d%% below it, a night that needs a promotion. The opponent effect is how many more or fewer fans that opponent has drawn at home than a normal game on that date would have, averaged over the games played against them; give or take is how much that average could be off by chance, so a small number of games or a large give-or-take means treat it as a rough guide." % (whole(plan.reference), plan.season, round(100 * plan.band), round(100 * plan.band), round(100 * plan.band)), BODY))
    story.append(says_homestands(result))
    for stand in plan.stands.itertuples():
        group = plan.table[plan.table["homestand"] == stand.homestand]
        names = list(dict.fromkeys(group["opponent"]))
        title = "Homestand %d: %s to %s, %d games, average forecast %s" % (stand.homestand, stand.start, stand.end, stand.games, whole(stand.average_forecast))
        effects = []
        for name in names:
            row = group[group["opponent"] == name].iloc[0]
            effects.append("<b>%s</b>: %s" % (name, effect_text(row)))
        head = [Paragraph(title, HEAD), Paragraph("<br/>".join(effects), BODY)]
        story.append(KeepTogether(head))
        story.append(stand_table(group))
        story.append(Spacer(1, 8))
    return story

HEXES = {"green": "#8fd19e", "yellow": "#ffe08a", "red": "#f28b82"}


def heat_bars(table, overall, title):
    fig, ax = plt.subplots(figsize=(10, 2.1))
    x = np.arange(len(table))
    ax.bar(x, table["average"], color=[HEXES[h] for h in table["heat"]], edgecolor="#555555", linewidth=0.6, width=0.7)
    ax.axhline(overall, color="#333333", linewidth=1, linestyle="--", label="overall average %s" % whole(overall))
    for i, r in enumerate(table.itertuples()):
        ax.text(i, r.average / 2, "%s\n%+.0f%%" % (whole(r.average), 100 * r.vs_average), ha="center", va="center", fontsize=9, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8, frameon=False, ncol=2)
    ax.set_xticks(x)
    ax.set_xticklabels(["%s\n%d games" % (r.label, r.games) for r in table.itertuples()], fontsize=8)
    ax.set_ylim(0, max(table["average"].max(), overall) * 1.3)
    ax.set_ylabel("Average fans per game", fontsize=8)
    ax.set_title(title, fontsize=10)
    ax.tick_params(axis="y", labelsize=8)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    return figure_image(fig, 7.2 * inch)


def matrix_table(matrix, months):
    head = [Paragraph("", HCELL)] + [Paragraph(m, HCELL) for m in months]
    data = [head]
    styles = [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("GRID", (0, 0), (-1, -1), 1.5, colors.white), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]
    lookup = {(r.day, r.month_name): r for r in matrix.itertuples()}
    for i, day in enumerate(grids.DAYS, start=1):
        row = [Paragraph("<b>%s</b>" % day, CELL)]
        for j, month in enumerate(months, start=1):
            cell = lookup.get((day, month))
            if cell is None:
                row.append(Paragraph("-", CELL))
                styles.append(("BACKGROUND", (j, i), (j, i), colors.HexColor("#eeeeee")))
            else:
                row.append(Paragraph("<b>%s</b><br/>%d games" % (whole(cell.average), cell.games), CELL))
                styles.append(("BACKGROUND", (j, i), (j, i), SHADE[cell.heat]))
        data.append(row)
    width = 6.6 / len(months)
    t = Table(data, colWidths=[0.6 * inch] + [width * inch] * len(months))
    t.setStyle(TableStyle(styles))
    return t

def grid_story(result):
    g = result.grids
    story = [Paragraph("Attendance by day of the week and by month", HEAD)]
    story.append(Paragraph("Average attendance per home game across all %d games with attendance on file. Colors compare each cell with the overall average of %s fans: green is more than %d%% above it, yellow is within %d%%, red is more than %d%% below it. These averages mix all seasons on file; the homestand pages compare with the latest complete season instead." % (g["games"], whole(g["overall"]), round(100 * config.HEAT_BAND), round(100 * config.HEAT_BAND), round(100 * config.HEAT_BAND)), BODY))
    story.append(Paragraph("By day of the week", HEAD))
    story.append(heat_bars(g["days"], g["overall"], "Average attendance by day of the week"))
    story.append(says_days(result))
    story.append(Paragraph("By month", HEAD))
    story.append(heat_bars(g["months"], g["overall"], "Average attendance by month"))
    story.append(says_months(result))
    story.append(KeepTogether([Paragraph("Day of the week by month", HEAD), Paragraph("Cells with fewer than %d games are left blank." % config.GRID_MIN_GAMES, BODY), matrix_table(g["matrix"], list(g["months"]["label"])), says_matrix(result)]))
    return story

NAMES = {"ridge": "Ridge model", "boost": "Boosted trees model", "blend": "Blend of both models", "last_season": "Simple guess: last season's average", "recent": "Simple guess: last 10 home games", "weekday_mean": "Simple guess: same-weekday average"}
TIMING = {"preseason": "Before the season", "gameday": "On game day"}


def accuracy_full_table(result):
    s = result.summary.sort_values(["horizon", "mae"])
    rows = []
    for r in s.itertuples():
        used = " (used)" if r.horizon == result.spec.horizon and r.model == result.best else ""
        rows.append([TIMING[r.horizon], NAMES.get(r.model, r.model) + used, str(int(r.games)), whole(r.mae), pct(r.mape), whole(r.rmse), "%.2f" % r.r2, "%+.0f" % r.bias, pct(r.within_10pct), pct(r.interval_coverage)])
    return pd.DataFrame(rows, columns=["Forecast made", "Method", "Games", "Average miss (fans)", "Average miss (%)", "Big-miss size (fans)", "R squared", "Lean (fans)", "Within 10%", "Real crowd inside range"])


def accuracy_season_table(result):
    h = result.spec.horizon
    mine = result.by_season[(result.by_season["horizon"] == h) & (result.by_season["model"] == result.best)].set_index("season")
    base = result.by_season[(result.by_season["horizon"] == h) & (result.by_season["model"] == "weekday_mean")].set_index("season")
    rows = []
    for season, r in mine.iterrows():
        rows.append([str(int(season)), str(int(r["games"])), whole(r["mae"]), pct(r["mape"]), pct(r["within_10pct"]), "%+.0f" % r["bias"], whole(base.loc[season, "mae"]) if season in base.index else ""])
    return pd.DataFrame(rows, columns=["Season", "Games", "Average miss (fans)", "Average miss (%)", "Within 10%", "Lean (fans)", "Same-weekday guess misses by"])


def mascot_path(result):
    for name in ("mascot.png", "mascot.jpg", "mascot.jpeg"):
        path = result.data / name
        if path.exists():
            return path
    return None


def header_story(result, subtitle):
    info = result.info
    parts = [info.get("level"), info.get("league"), ("%s affiliate" % info["parent"]) if info.get("parent") else None]
    line = " | ".join(p for p in parts if p)
    block = [Paragraph(result.team, ParagraphStyle("name", parent=TITLE, alignment=0, fontSize=24, leading=28, spaceAfter=2))]
    if line:
        block.append(Paragraph(line, ParagraphStyle("line", parent=BODY, fontSize=11, textColor=colors.HexColor("#444444"), spaceAfter=2)))
    block.append(Paragraph(subtitle, ParagraphStyle("sub", parent=BODY, fontSize=10, textColor=NAVY)))
    path = mascot_path(result)
    if path is None:
        return block + [Spacer(1, 4)]
    picture = Image(str(path))
    scale = min(1.1 * inch / picture.imageHeight, 1.6 * inch / picture.imageWidth)
    picture.drawWidth, picture.drawHeight = picture.imageWidth * scale, picture.imageHeight * scale
    t = Table([[block, picture]], colWidths=[5.4 * inch, 1.8 * inch])
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("ALIGN", (1, 0), (1, 0), "RIGHT"), ("LINEBELOW", (0, 0), (-1, 0), 1.5, NAVY), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    return [t, Spacer(1, 6)]


SAYS = ParagraphStyle("says", parent=BODY, fontSize=9, leading=12.5, backColor=colors.HexColor("#f4f6f9"), borderPadding=5, spaceBefore=6, spaceAfter=10)
FACTORS = {"series_game": "which game of the series it is", "series_len": "how long the series is", "promo": "whether there is a promotion", "att_short": "how crowds have run lately", "att_long": "how crowds have run over a longer stretch", "home_no": "how far into the season it is", "month": "the month", "dow": "the day of the week", "night": "night versus day game", "start_hour": "the start time", "days_rest": "days since the last home game", "opener": "opening day", "holiday": "holidays", "dh_second": "second game of a doubleheader", "prev_att": "last season's crowds", "new_park": "a new ballpark", "opp_id": "the opponent"}
for prefix, who in (("tex", "the team's"), ("team", "the team's"), ("opp", "the opponent's")):
    FACTORS.update({prefix + "_rd": who + " run difference", prefix + "_pct": who + " winning percentage", prefix + "_l10": who + " last 10 games", prefix + "_prev": who + " record last season"})


def says(says_text, means_text):
    return Paragraph("<b>What it says:</b> %s <b>What it means:</b> %s" % (says_text, means_text), SAYS)


def says_drivers(result):
    top = [FACTORS.get(f, f) for f in result.drivers["feature"].head(3)]
    return says("the longer the bar, the more the forecast leans on that factor. The biggest three are %s, %s and %s." % tuple(top), "those are the things that move your crowd the most, so they are the first places to look when planning staffing, pricing and promotions.")


def extremes(table, label, average="average"):
    hi = table.loc[table[average].idxmax()]
    lo = table.loc[table[average].idxmin()]
    return hi, lo


FULL_DAYS = {"Mon": "Monday", "Tue": "Tuesday", "Wed": "Wednesday", "Thu": "Thursday", "Fri": "Friday", "Sat": "Saturday", "Sun": "Sunday"}
FULL_MONTHS = {"Jan": "January", "Feb": "February", "Mar": "March", "Apr": "April", "May": "May", "Jun": "June", "Jul": "July", "Aug": "August", "Sep": "September", "Oct": "October", "Nov": "November", "Dec": "December"}


SEASON_COLORS = ["#9db8d9", "#4f7fb8", "#1f3a5f"]


def recent_bars(result):
    g = result.grids
    recent = g["recent"]
    seasons = sorted(recent["season"].unique())
    months = [m for m in grids.MONTHS if m in set(recent["month_name"])]
    fig, ax = plt.subplots(figsize=(10, 3.0))
    width = 0.8 / len(seasons)
    for k, season in enumerate(seasons):
        part = recent[recent["season"] == season].set_index("month_name")
        xs = [i + (k - (len(seasons) - 1) / 2) * width for i, m in enumerate(months) if m in part.index]
        ys = [part.loc[m, "average"] for m in months if m in part.index]
        bars = ax.bar(xs, ys, width=width * 0.95, color=SEASON_COLORS[k + len(SEASON_COLORS) - len(seasons)], label=str(int(season)))
        for x, y in zip(xs, ys):
            ax.text(x, y, whole(y), ha="center", va="bottom", fontsize=6.5, rotation=90)
    ax.set_xticks(range(len(months)))
    ax.set_xticklabels(months, fontsize=8)
    ax.set_ylim(0, recent["average"].max() * 1.25)
    ax.set_ylabel("Average fans per game", fontsize=8)
    ax.set_title("Average attendance by month, last %d seasons" % len(seasons), fontsize=10)
    ax.legend(fontsize=8, frameon=False, ncol=len(seasons), loc="upper left")
    ax.tick_params(axis="y", labelsize=8)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    return figure_image(fig, 7.2 * inch)


def trend_text(result):
    t = result.grids["trend"]
    if len(t["seasons"]) < 2:
        return "There is only one season of data, so a trend cannot be measured yet."
    basis = "comparing the same months each year (%s to %s)" % (t["months"][0], t["months"][-1]) if t["like_for_like"] else "comparing season averages"
    first, last = int(t["first"]), int(t["last"])
    if t["verdict"] == "flat":
        return "Attendance is holding steady: average crowds went from %s fans a game in %d to %s in %d (%+.1f%%), %s." % (whole(t["values"][t["first"]]), first, whole(t["values"][t["last"]]), last, 100 * t["change"], basis)
    return "Attendance is trending %s: average crowds went from %s fans a game in %d to %s in %d (%+.1f%%), %s." % (t["verdict"].upper(), whole(t["values"][t["first"]]), first, whole(t["values"][t["last"]]), last, 100 * t["change"], basis)


def trend_box(result):
    cell = [Paragraph("Attendance trajectory", ParagraphStyle("tb", parent=HEAD, spaceBefore=0)), Paragraph(trend_text(result), ParagraphStyle("tt", parent=BODY, fontSize=11, leading=15))]
    colour = {"up": SHADE["green"], "down": SHADE["red"], "flat": SHADE["yellow"]}[result.grids["trend"]["verdict"]] if len(result.grids["trend"]["seasons"]) > 1 else colors.HexColor("#eeeeee")
    t = Table([[cell]], colWidths=[7.2 * inch])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colour), ("BOX", (0, 0), (-1, -1), 1, NAVY), ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10), ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    return t


PLAYOFF_TEXT = {"yes": "made the playoffs", "no": "missed the playoffs", "in progress": "season still in progress", "unknown": "playoff result not loaded yet"}
PLAYOFF_CELL = {"yes": "Made the playoffs", "no": "Missed the playoffs", "in progress": "Season in progress", "unknown": "Not loaded yet, run fetch"}


def win_text(value):
    return "%.3f" % value if value == value else "-"


def records_table(result):
    rec = result.records
    data = [[Paragraph(h, HCELL) for h in ("Season", "Record", "Win %", "Vs league average (%s)" % win_text(config.LEAGUE_WIN_PCT), "Playoffs")]]
    styles = [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#999999")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]
    for i, row in enumerate(rec.itertuples(index=False), start=1):
        gap = row.win_pct - config.LEAGUE_WIN_PCT
        data.append([Paragraph(str(row.season), CELL), Paragraph("%d-%d" % (row.wins, row.losses), CELL), Paragraph(win_text(row.win_pct), CELL), Paragraph("%s%.3f" % ("+" if gap >= 0 else "-", abs(gap)) if gap == gap else "-", CELL), Paragraph(PLAYOFF_CELL[row.playoffs], CELL)])
        for col in (1, 2, 3):
            styles.append(("BACKGROUND", (col, i), (col, i), SHADE[row.heat]))
        styles.append(("BACKGROUND", (4, i), (4, i), SHADE["green"] if row.playoffs == "yes" else colors.HexColor("#eeeeee")))
    t = Table(data, colWidths=[0.9 * inch, 1.1 * inch, 1.0 * inch, 2.1 * inch, 2.1 * inch])
    t.setStyle(TableStyle(styles))
    return t


def says_recent(result):
    totals = dict(result.grids["recent_totals"])
    parts = []
    for row in result.records.itertuples(index=False):
        parts.append("%d: %s fans a game, %d-%d (%s), %s" % (row.season, whole(totals[row.season]), row.wins, row.losses, win_text(row.win_pct), PLAYOFF_TEXT[row.playoffs]))
    return says("; ".join(parts) + ".", "the record colors compare each season's win percentage with the league average of %s: green is more than %s above it, yellow within %s, red more than %s below. Compare each season's crowd with its record to see whether attendance followed the team's results. A season still in progress only shows the months played so far, and a month with no home games has no bar." % (win_text(config.LEAGUE_WIN_PCT), win_text(config.RECORD_BAND), win_text(config.RECORD_BAND), win_text(config.RECORD_BAND)))


def says_days(result):
    hi, lo = extremes(result.grids["days"], "label")
    return says("your worst day of the week is %s, averaging %s fans (%+.0f%% against the overall average). Your best day is %s at %s fans (%+.0f%%)." % (FULL_DAYS[lo["label"]], whole(lo["average"]), 100 * lo["vs_average"], FULL_DAYS[hi["label"]], whole(hi["average"]), 100 * hi["vs_average"]), "red days are where the empty seats are, so that is where promotions and marketing earn the most; green days fill on their own.")


def says_months(result):
    hi, lo = extremes(result.grids["months"], "label")
    return says("your worst month of the season is %s, averaging %s fans a game (%+.0f%%). Your best month is %s at %s (%+.0f%%)." % (FULL_MONTHS[lo["label"]], whole(lo["average"]), 100 * lo["vs_average"], FULL_MONTHS[hi["label"]], whole(hi["average"]), 100 * hi["vs_average"]), "the weak months need the most help, and the strong months can carry higher prices or limited giveaways.")


def combo_list(rows):
    return "; ".join("%ss in %s (%s fans, %d games)" % (FULL_DAYS[r.day], FULL_MONTHS[r.month_name], whole(r.average), r.games) for r in rows.itertuples())


def says_matrix(result):
    m = result.grids["matrix"].sort_values("average")
    return says("your weakest attendance will be on %s. Your strongest will be on %s." % (combo_list(m.head(3)), combo_list(m.tail(3).iloc[::-1])), "the same weekday can be strong in one month and weak in another, so these are the exact stretches of the season to put promotions on, and the strongest stretches are the ones that need no help.")


def says_opponents(result):
    t = result.opponents
    hi = t.loc[t["lift"].idxmax()]
    lo = t.loc[t["lift"].idxmin()]
    return says("%s adds the most, %s fans more than a normal game on those dates, and %s the least, %s fans %s." % (hi["opp"], whole(abs(hi["lift"])), lo["opp"], whole(abs(lo["lift"])), "more" if lo["lift"] >= 0 else "fewer"), "green teams are draws worth building a night around and red teams usually need a promotion to fill the park; rows marked rough rest on only a few games.")


def says_promotions(result):
    out, _ = promo_table(result.promotions)
    hi = out.iloc[0]
    lo = out.iloc[-1]
    return says("%s has added the most, %+.1f%% (about %s extra fans a game over %d games), and %s the least at %+.1f%%." % (hi["promo_name"], 100 * hi["increase"], whole(hi["lift"]), int(hi["games"]), lo["promo_name"], 100 * lo["increase"]), "green promotions are the ones that fill seats, so lean on them for weak nights; compare the extra fans with what each costs to run before choosing.")


def says_homestands(result):
    t = result.homestands.table
    counts = t["heat"].value_counts()
    return says("of the %d upcoming home games, %d are good nights (green), %d are average (yellow) and %d need a promotion (red)." % (len(t), counts.get("green", 0), counts.get("yellow", 0), counts.get("red", 0)), "the red nights are where to spend promotion effort; the promotion effect table shows which promotions have added the most fans.")


def says_accuracy(result):
    best = pick(result, result.spec.horizon, result.best)
    return says("on past games the forecast was %.1f%% accurate on average, missing by about %s fans." % (100 * (1 - best["mape"]), whole(best["mae"])), "treat a forecast as a solid planning number for staffing and promotions, not an exact head count; the low-to-high range shows the likely spread.")


def write_accuracy_pdf(result, path):
    doc = SimpleDocTemplate(str(path), pagesize=letter, leftMargin=0.55 * inch, rightMargin=0.55 * inch, topMargin=0.6 * inch, bottomMargin=0.6 * inch, title="%s forecast accuracy" % result.team)
    h = result.spec.horizon
    best = pick(result, h, result.best)
    s = header_story(result, "Forecast accuracy: the actual numbers")
    s.append(statement_box(result))
    s.append(Spacer(1, 6))
    s.append(Paragraph("The forecast used in the report is the %s model, made %s. Accurate means 100%% minus the average miss as a share of the real crowd." % (NAMES[result.best].lower(), TIMING[h].lower()), BODY))
    s.append(Paragraph("The headline numbers", HEAD))
    s.append(Paragraph("Average miss: <b>%s fans per game</b> (%s of the crowd). Games within 10%% of the forecast: <b>%s</b>. Real crowd inside the forecast range: <b>%s</b> (the range is built to catch it 80%% of the time)." % (whole(best["mae"]), pct(best["mape"]), pct(best["within_10pct"]), pct(best["interval_coverage"])), BODY))
    s.append(season_chart(result))
    s.append(Paragraph("All methods and timings", HEAD))
    s.append(table(accuracy_full_table(result), [0.95, 1.75, 0.45, 0.65, 0.6, 0.65, 0.5, 0.55, 0.55, 0.75]))
    s.append(Spacer(1, 6))
    s.append(Paragraph("What the columns mean", HEAD))
    s.append(table(pd.DataFrame([
        ["Average miss (fans)", "How many fans the forecast was off by, on average, in either direction."],
        ["Average miss (%)", "The same miss as a share of the real crowd."],
        ["Big-miss size (fans)", "Like the average miss but it counts big misses extra, so it is always at least as large; a big gap between the two means a few games were badly off."],
        ["R squared", "How much of the ups and downs in attendance the forecast explains. 1.00 is perfect and 0.00 is no better than always guessing the overall average."],
        ["Lean (fans)", "Whether the forecast runs high or low on average. Plus means too high, minus means too low; near zero is best."],
        ["Within 10%", "The share of games where the forecast was within 10% of the real crowd."],
        ["Real crowd inside range", "How often the real crowd fell between the low and high numbers. The range is meant to catch it 80% of the time."],
    ], columns=["Column", "Meaning"]), [1.7, 5.6]))
    s.append(Spacer(1, 6))
    s.append(Paragraph("Season by season: %s, %s" % (NAMES[result.best], TIMING[h].lower()), HEAD))
    s.append(table(accuracy_season_table(result), [0.8, 0.7, 1.2, 1.2, 1.0, 1.0, 1.4]))
    s.append(Spacer(1, 6))
    s.append(Paragraph("The three simple guesses are what a person would do without the model. The model is only worth using where its average miss is clearly lower than theirs.", BODY))
    doc.build(s)
    return path


def write_pdf(result, path):
    doc = SimpleDocTemplate(str(path), pagesize=letter, leftMargin=0.6 * inch, rightMargin=0.6 * inch, topMargin=0.6 * inch, bottomMargin=0.6 * inch, title="%s attendance forecast" % result.team)
    s = []
    s += header_story(result, "Attendance forecast and what drives it")
    s.append(intro_box(result))
    s.append(Spacer(1, 6))
    s.append(trend_box(result))
    s.append(Spacer(1, 6))
    s.append(recent_bars(result))
    s.append(records_table(result))
    s.append(says_recent(result))
    s.append(KeepTogether([Paragraph("What drives attendance", HEAD), driver_chart(result)]))
    s.append(says_drivers(result))
    s.append(Paragraph("Opponent effect", HEAD))
    s.append(Paragraph("Every team faced at home. Lift is average attendance minus what the model without opponent information expected; positive means the opponent draws more than the date and context explain. The lift column is shaded from red (draws the fewest extra fans) through yellow (no effect) to green (adds the most). Teams with fewer than %d games are marked as rough." % config.EFFECT_MIN_GAMES, BODY))
    s.append(heat_effects(result.opponents, "Opponent", [1.8, 0.6, 1.2, 1.0, 0.9, 1.3]))
    s.append(says_opponents(result))
    if result.promotions is not None and len(result.promotions):
        s.append(Paragraph("Promotion effect", HEAD))
        s.append(Paragraph("Lift is average attendance minus what the model without promotion information expected, for games with that promotion. % increase is that lift as a share of the expected crowd. The column is shaded against the average % increase of all promotions, weighted by how many games each had: yellow is near that average, green is above it, red is below it.", BODY))
        s.append(heat_promotions(result.promotions))
        s.append(says_promotions(result))
    s.append(PageBreak())
    s += grid_story(result)
    s.append(PageBreak())
    s += homestand_story(result)
    s.append(PageBreak())
    s += accuracy_story(result)
    s.append(Paragraph("Limits", HEAD))
    s.append(Paragraph("Attendance here is tickets distributed as reported by the league, not tickets sold at a price, and it is capped by stadium capacity. Promotion and opponent effects are averages with the standard errors shown and say nothing about cause. Games before the current season are used as they were reported.", BODY))
    doc.build(s)
    return path
