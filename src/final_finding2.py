"""Final report, Finding 2: how users' popularity and genre choices change over their rating histories.

Late v3 (joined Nov 2012 - Oct 2014) vs early v4 (joined Nov 2014 - Oct 2016), users with >= 100 ratings,
each history split into ten equal parts ("tenths") by rating order.

Run after src/checkpoint1.py has built data/processed/eda.duckdb (tables `seqp` and `pop_rank`):
    python src/final_finding2.py
Writes:
    figures/final_f2_main.png           Figure 2: (A) share of ratings on popular movies, (B-D) genre gaps vs popularity-only expectation
    figures/final_f2_depletion.png      Figure A1: top-100 movies not yet rated
    figures/final_f2_n_sensitivity.png  Figure A2: minimum-ratings threshold
    reports/final_f2.json               every number used in the text (popularity, genre, depletion, threshold, stars)

Where the code comes from (all merged here so this file runs on its own):
    checkpoint2_taste.py          run_sql, users_sql, load_cohort_counts, mean_shares
    checkpoint3_popularity_null.py  BIN_SQLS, load_strata, load_user_bins, null_counts, observed_counts, to_share,
                                  summarize (renamed summarize_null), load_unrated_cached, not_depleted
    checkpoint3_depletion.py      load_unrated, summarize (renamed summarize_depletion), depletion figure
    checkpoint3_n_sensitivity.py  cohort_gaps (now takes the counts as an argument)
New in this file:
    load_pop_per_user, summarize_pop, pop_gap, accounted_share, stars_summary, make_main_figure, make_n_figure
"""
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
POP_DB = ROOT / "data/processed/eda.duckdb"  # built by src/checkpoint1.py
MOVIES = ROOT / "data/processed/movies.parquet"
V4 = "2014-11-01"
COHORT_START, COHORT_END = "2012-11-01", "2016-11-01"  # 2 years before / after the v4 launch
COHORT_COLORS = {"late v3": "#eb6834", "early v4": "#1baf7a"}
BANDS = ["100-299", "300-999", "1000+"]
MIN_RATINGS = 100  # main analysis
MIN_UNRATED = 50  # depletion check: keep user-tenths that start with at least this many top-100 movies not yet rated
THRESHOLDS = (40, 60, 100)  # minimum-ratings sensitivity check
GENRES = ["Comedy", "Adventure", "Action", "Sci-Fi", "Romance", "Crime"]
GENRES_SHOWN = ["Comedy", "Action", "Crime"]
GENRE_COLORS = {"Comedy": "#2a78d6", "Action": "#eb6834", "Crime": "#1baf7a"}
UNRATED_CACHE = ROOT / "data/processed/cp3_unrated_top100.parquet"  # reused from CP3; data/ is untracked
BIN_SQLS = {  # popularity group of a movie in the month it was rated (trail_rank = rank by ratings in the previous 12 months)
    "coarse": """case when p.trail12 = 0 then 'no recent ratings'
                      when p.trail_rank <= 100 then 'top 100'
                      when p.trail_rank <= 1000 then 'rank 101-1000'
                      else 'rank > 1000' end""",
    "fine": """case when p.trail12 = 0 then 'no recent ratings'
                    when p.trail_rank <= 10 then 'top 10'
                    when p.trail_rank <= 30 then 'rank 11-30'
                    when p.trail_rank <= 100 then 'rank 31-100'
                    when p.trail_rank <= 300 then 'rank 101-300'
                    when p.trail_rank <= 1000 then 'rank 301-1000'
                    when p.trail_rank <= 3000 then 'rank 1001-3000'
                    else 'rank > 3000' end""",
}


# ---------------------------------------------------------------------------
# Shared helpers (from checkpoint2_taste.py)
# ---------------------------------------------------------------------------
def users_sql(min_ratings=MIN_RATINGS):
    return f"""
with u as (
    select userId, count(*) as n, min(ts) as first_ts
    from seqp
    group by userId
    having count(*) >= {min_ratings} and min(ts) >= epoch(timestamp '1998-01-01')
)
"""


def run_sql(q):
    con = duckdb.connect(str(POP_DB), read_only=True)
    df = con.execute(q).fetchdf()
    con.close()
    return df


def load_cohort_counts(min_ratings):
    """One row per (user, tenth, popular flag, genre): number of ratings in that genre.

    popular = 1 if the movie was in the top 100 of the previous 12 months (checkpoint1's top100_trail).
    n = the user's total number of ratings, so callers can filter by a minimum-ratings threshold.
    """
    q = users_sql(min_ratings) + f""",
picked as (
    select s.userId, s.movieId, s.top100_trail as popular, u.n,
           floor((s.ord - 1) * 10.0 / u.n)::int + 1 as tenth,
           case when u.first_ts < epoch(timestamp '{V4}') then 'late v3' else 'early v4' end as cohort
    from seqp s
    join u using (userId)
    where u.first_ts >= epoch(timestamp '{COHORT_START}')
      and u.first_ts <  epoch(timestamp '{COHORT_END}')
),
tagged as (
    select p.userId, p.cohort, p.tenth, p.popular, p.n, unnest(string_split(m.genres, '|')) as genre
    from picked p
    join '{MOVIES}' m using (movieId)
)
select userId, cohort, tenth, popular, genre, n, count(*) as c
from tagged
where genre not in ('(no genres listed)', 'IMAX')
group by all
"""
    return run_sql(q)


def mean_shares(counts):
    """Mean share (%) of each genre per user and tenth, averaged within cohort, with 95% CI.

    Returns (mean, ci, n_users), each indexed by (cohort, tenth).
    """
    d = counts.groupby(["userId", "cohort", "tenth", "genre"], as_index=False)["c"].sum()
    d["share"] = 100 * d["c"] / d.groupby(["userId", "tenth"])["c"].transform("sum")
    wide = d.pivot_table(index=["cohort", "tenth", "userId"], columns="genre", values="share", fill_value=0)
    g = wide.groupby(["cohort", "tenth"])
    n = g.size()
    mean = g.mean()
    ci = 1.96 * g.std().div(np.sqrt(n), axis=0)
    return mean, ci, n


# ---------------------------------------------------------------------------
# A. Popularity over the user's history (new)
# ---------------------------------------------------------------------------
def load_pop_per_user():
    """One row per (user, tenth): share (%) of the user's ratings in that tenth that are on top-100 movies."""
    q = users_sql(MIN_RATINGS) + f"""
select s.userId, u.n,
       case when u.first_ts < epoch(timestamp '{V4}') then 'late v3' else 'early v4' end as cohort,
       floor((s.ord - 1) * 10.0 / u.n)::int + 1 as tenth,
       100.0 * sum(cast(s.top100_trail as integer)) / count(*) as pop_share
from seqp s
join u on u.userId = s.userId
where u.first_ts >= epoch(timestamp '{COHORT_START}') and u.first_ts < epoch(timestamp '{COHORT_END}')
group by all
"""
    df = run_sql(q)
    df["band"] = pd.cut(df["n"], [0, 299, 999, np.inf], labels=BANDS)
    return df


def summarize_pop(df, by):
    """Mean popular share with 95% CI per group (by = list of column names)."""
    g = df.groupby(by, observed=True)["pop_share"]
    out = g.agg(users="size", mean="mean", sd="std").reset_index()
    out["ci95"] = 1.96 * out["sd"] / np.sqrt(out["users"])
    return out


def pop_gap(pop):
    """Early v4 minus late v3 popular share (pp) per tenth, with 95% CI."""
    e = pop[pop["cohort"] == "early v4"].set_index("tenth")
    l = pop[pop["cohort"] == "late v3"].set_index("tenth")
    return pd.DataFrame({"gap_pp": e["mean"] - l["mean"], "ci95": np.hypot(e["ci95"], l["ci95"])})


# ---------------------------------------------------------------------------
# B. Genre gaps vs the popularity-only expectation (from checkpoint3_popularity_null.py)
# ---------------------------------------------------------------------------
def strata_path(spec):
    return ROOT / f"data/processed/cp3_strata_{spec}.parquet"  # reused from CP3; data/ is untracked


def load_strata(spec):
    """Expected genre labels per rating for every (month, popularity group): the popularity-only reference. Cached."""
    if strata_path(spec).exists():
        return pd.read_parquet(strata_path(spec))
    q = f"""
with r as (
    select strftime(s.ym, '%Y-%m') as ym, {BIN_SQLS[spec]} as bin, s.movieId
    from seqp s join pop_rank p on p.movieId = s.movieId and p.ym = s.ym
),
n as (select ym, bin, count(*) as n_ratings from r group by all),
g as (
    select r.ym, r.bin, unnest(string_split(m.genres, '|')) as genre
    from r join '{MOVIES}' m on m.movieId = r.movieId
)
select g.ym, g.bin, g.genre, count(*)::double / n.n_ratings as exp_per_rating
from g join n on n.ym = g.ym and n.bin = g.bin
where g.genre not in ('(no genres listed)', 'IMAX')
group by g.ym, g.bin, g.genre, n.n_ratings
"""
    df = run_sql(q)
    df.to_parquet(strata_path(spec))
    return df


def load_user_bins(spec):
    """Number of each cohort user's ratings in every (tenth, month, popularity group)."""
    q = users_sql(MIN_RATINGS) + f"""
select s.userId,
       case when u.first_ts < epoch(timestamp '{V4}') then 'late v3' else 'early v4' end as cohort,
       floor((s.ord - 1) * 10.0 / u.n)::int + 1 as tenth,
       strftime(s.ym, '%Y-%m') as ym, {BIN_SQLS[spec]} as bin, count(*) as k
from seqp s
join pop_rank p on p.movieId = s.movieId and p.ym = s.ym
join u on u.userId = s.userId
where u.first_ts >= epoch(timestamp '{COHORT_START}') and u.first_ts < epoch(timestamp '{COHORT_END}')
group by all
"""
    return run_sql(q)


def null_counts(user_bins, strata):
    """Expected genre labels per (user, tenth) under the popularity-only reference: sum over the user's ratings of their stratum's expectation."""
    exp = strata.pivot_table(index=["ym", "bin"], columns="genre", values="exp_per_rating", fill_value=0)
    keys = pd.MultiIndex.from_frame(user_bins[["ym", "bin"]])
    e = pd.DataFrame(exp.reindex(keys).fillna(0).to_numpy() * user_bins["k"].to_numpy()[:, None], columns=exp.columns)
    for c in ["userId", "cohort", "tenth"]:
        e[c] = user_bins[c].to_numpy()
    return e.groupby(["userId", "cohort", "tenth"]).sum()


def observed_counts(counts):
    """Observed genre-label counts per (user, tenth); counts must already be filtered to the main users."""
    return counts.groupby(["userId", "cohort", "tenth", "genre"])["c"].sum().unstack("genre", fill_value=0)


def to_share(counts):
    return 100 * counts.div(counts.sum(axis=1), axis=0)


def summarize_null(obs_share, null_share):
    """Early-v4 minus late-v3 gap in genre share: observed, expected from popularity alone, and the excess (observed - expected)."""
    resid = obs_share - null_share  # per-user excess over the popularity-only expectation
    cohort = obs_share.index.get_level_values("cohort").to_numpy()
    tenth = obs_share.index.get_level_values("tenth").to_numpy()
    rows = []
    for g in GENRES:
        for t in range(1, 11):
            row = {"genre": g, "tenth": t}
            for name, df in [("observed", obs_share), ("null", null_share), ("excess", resid)]:
                a = df.loc[(cohort == "early v4") & (tenth == t), g]
                b = df.loc[(cohort == "late v3") & (tenth == t), g]
                row[f"{name}_gap"] = float(a.mean() - b.mean())
                row[f"{name}_ci95"] = float(1.96 * np.hypot(a.std() / np.sqrt(len(a)), b.std() / np.sqrt(len(b))))
            rows.append(row)
    return pd.DataFrame(rows)


def accounted_share(res):
    """First tenth: how much of the observed gap the popularity-only expectation reproduces, and what is left over."""
    d = res[(res["tenth"] == 1) & (res["subset"] == "all users")]
    out = pd.DataFrame({
        "genre": d["genre"], "spec": d["spec"],
        "observed_pp": d["observed_gap"], "popularity_only_pp": d["null_gap"],
        "accounted_pct": 100 * d["null_gap"] / d["observed_gap"],
        "left_over_pp": d["excess_gap"], "left_over_ci95": d["excess_ci95"],
    })
    return out.sort_values(["spec", "genre"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# C. Depletion (from checkpoint3_depletion.py, plus the cached loader and filter from checkpoint3_popularity_null.py)
# ---------------------------------------------------------------------------
def load_unrated():
    """One row per (user, tenth): number of the month's top-100 movies the user has not rated before that tenth."""
    q = users_sql(MIN_RATINGS) + f""",
t0 as (
    select s.userId, u.n, u.first_ts,
           floor((s.ord - 1) * 10.0 / u.n)::int + 1 as tenth, min(s.ord) as ord0
    from seqp s join u on u.userId = s.userId
    where u.first_ts >= epoch(timestamp '{COHORT_START}') and u.first_ts < epoch(timestamp '{COHORT_END}')
    group by all
),
t as (
    select t0.*, s0.ym as ym0
    from t0 join seqp s0 on s0.userId = t0.userId and s0.ord = t0.ord0
),
top_m as (select movieId, ym from pop_rank where trail12 > 0 and trail_rank <= 100),
top_n as (select ym, count(*) as n_top from top_m group by ym),
hit as (
    select t.userId, t.tenth, count(*) as rated_top
    from t
    join seqp prev on prev.userId = t.userId and prev.ord < t.ord0
    join top_m on top_m.movieId = prev.movieId and top_m.ym = t.ym0
    group by all
)
select t.userId, t.n, t.first_ts, t.tenth, top_n.n_top - coalesce(hit.rated_top, 0) as unrated_top100
from t
join top_n on top_n.ym = t.ym0
left join hit on hit.userId = t.userId and hit.tenth = t.tenth
"""
    return run_sql(q)


def load_unrated_cached():
    """Top-100 movies not yet rated at the start of each (user, tenth); slow once, then cached."""
    if UNRATED_CACHE.exists():
        return pd.read_parquet(UNRATED_CACHE)
    df = load_unrated()
    df.to_parquet(UNRATED_CACHE)
    return df


def not_depleted(index):
    """Boolean array over (userId, cohort, tenth) rows: True if the tenth starts with >= MIN_UNRATED unrated top-100."""
    u = load_unrated_cached()
    ok = pd.MultiIndex.from_frame(u.loc[u["unrated_top100"] >= MIN_UNRATED, ["userId", "tenth"]])
    return index.droplevel("cohort").isin(ok)


def summarize_depletion(df):
    df = df.copy()
    df["cohort"] = np.where(pd.to_datetime(df["first_ts"], unit="s") < pd.Timestamp(V4), "late v3", "early v4")
    df["band"] = pd.cut(df["n"], [0, 299, 999, np.inf], labels=BANDS)
    g = df.groupby(["cohort", "band", "tenth"], observed=True)["unrated_top100"]
    return g.agg(users="size", mean="mean", p10=lambda s: s.quantile(0.10)).reset_index()


# ---------------------------------------------------------------------------
# D. Minimum-ratings sensitivity (from checkpoint3_n_sensitivity.py, left panel only)
# ---------------------------------------------------------------------------
def cohort_gaps(counts):
    """Pooled early v4 minus late v3 gap (pp) in genre share for each threshold n; counts are loaded at the lowest n."""
    rows = []
    for t in THRESHOLDS:
        mean, ci, n = mean_shares(counts[counts["n"] >= t])
        for g in GENRES_SHOWN:
            for tenth in (1, 10):
                late, early = ("late v3", tenth), ("early v4", tenth)
                rows.append({
                    "n_min": t, "genre": g, "tenth": tenth,
                    "gap_pp": float(mean.loc[early, g] - mean.loc[late, g]),
                    "ci95": float(np.hypot(ci.loc[early, g], ci.loc[late, g])),
                    "users_late_v3": int(n.loc[late]), "users_early_v4": int(n.loc[early]),
                })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# E. Star ratings (new: the instructor asked how stars relate to popularity and how they are distributed)
# ---------------------------------------------------------------------------
def stars_summary():
    """Star ratings of the cohort users: distribution, popular vs other movies, and mean star by tenth.

    Reference for stars (same idea as the genre reference, 4-group scheme only): the mean star of all ratings made in
    the same month on movies in the same popularity group. leftover = observed gap - expected gap, with its own CI.
    """
    coarse = BIN_SQLS["coarse"]
    con = duckdb.connect(str(POP_DB), read_only=True)
    con.execute("create temp table picked as" + users_sql(MIN_RATINGS) + f""",
strata as (
    select p.ym, {coarse} as bin, avg(s.rating) as exp_star
    from seqp s
    join pop_rank p on p.movieId = s.movieId and p.ym = s.ym
    group by 1, 2
)
select s.userId, s.rating, s.top100_trail as popular,
       floor((s.ord - 1) * 10.0 / u.n)::int + 1 as tenth,
       case when u.first_ts < epoch(timestamp '{V4}') then 'late v3' else 'early v4' end as cohort,
       st.exp_star
from seqp s
join u using (userId)
join pop_rank p on p.movieId = s.movieId and p.ym = s.ym
join strata st on st.ym = p.ym and st.bin = {coarse}
where u.first_ts >= epoch(timestamp '{COHORT_START}')
  and u.first_ts <  epoch(timestamp '{COHORT_END}')
""")
    dist = con.execute("select cohort, rating, count(*) as c from picked group by all").fetchdf()
    by_pop = con.execute("""select cohort, popular, avg(rating) as mean_star, count(*) as ratings
                            from picked group by all order by 1, 2""").fetchdf()
    ut = con.execute("""select userId, cohort, tenth, avg(rating) as star, avg(exp_star) as exp
                        from picked group by all""").fetchdf()
    con.close()

    # Distribution of star values, and the two numbers quoted in the text
    dist["share"] = 100 * dist["c"] / dist.groupby("cohort")["c"].transform("sum")
    share = dist.pivot(index="cohort", columns="rating", values="share")
    mid = (share.columns >= 3.0) & (share.columns <= 4.5)
    prem = by_pop.pivot(index="cohort", columns="popular", values="mean_star")
    summary = pd.DataFrame({
        "share_3_to_4_5_pct": share.loc[:, mid].sum(axis=1),
        "share_5_pct": share[5.0],
        "popular_minus_other_stars": prem[1] - prem[0],
    })
    share.columns = [str(c) for c in share.columns]

    # Mean star by tenth: observed gap, gap expected from popularity (and month) alone, and what is left over
    ut["left"] = ut["star"] - ut["exp"]  # per-user excess over the popularity-only expectation
    rows = []
    for t in range(1, 11):
        a = ut[(ut["cohort"] == "early v4") & (ut["tenth"] == t)]
        b = ut[(ut["cohort"] == "late v3") & (ut["tenth"] == t)]

        def gap_ci(col):
            return a[col].mean() - b[col].mean(), 1.96 * np.sqrt(a[col].var(ddof=1) / len(a) + b[col].var(ddof=1) / len(b))

        gap, ci = gap_ci("star")
        exp_gap, _ = gap_ci("exp")
        left, left_ci = gap_ci("left")
        rows.append({"tenth": t, "late_v3": b["star"].mean(), "early_v4": a["star"].mean(), "gap": gap, "ci95": ci,
                     "expected_gap": exp_gap, "leftover": left, "leftover_ci95": left_ci})
    return {"distribution": share, "summary": summary, "by_popularity": by_pop, "by_tenth": pd.DataFrame(rows)}


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def style(ax):
    ax.set_xticks(range(1, 11))
    ax.tick_params(labelsize=7)
    ax.grid(axis="y", color="#e6e6e3", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)


def make_main_figure(pop, res, path):
    """Figure 2. A: share of ratings on popular movies per cohort. B-D: early v4 minus late v3 genre gap, observed vs popularity-only."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 4, figsize=(9.8, 2.7))
    ax = axes[0]
    for cohort, color in COHORT_COLORS.items():
        d = pop[pop["cohort"] == cohort].sort_values("tenth")
        ax.plot(d["tenth"], d["mean"], color=color, lw=2, marker="o", ms=3, label=f"{cohort} (n={int(d['users'].iloc[0]):,})")
        ax.fill_between(d["tenth"], d["mean"] - d["ci95"], d["mean"] + d["ci95"], color=color, alpha=0.2, lw=0)
    ax.set_title("A. Popular movies", loc="left", fontsize=9)
    ax.set_ylabel("Ratings on top-100 movies (%)", fontsize=8)
    ax.legend(frameon=False, fontsize=6.5)
    style(ax)

    r = res[res["subset"] == "all users"]
    for i, (ax, g) in enumerate(zip(axes[1:], GENRES_SHOWN)):
        d = r[r["genre"] == g]
        o = d[d["spec"] == "coarse"].sort_values("tenth")  # observed does not depend on the grouping
        ax.plot(o["tenth"], o["observed_gap"], color="#104281", lw=2, marker="o", ms=3, label="Observed")
        ax.fill_between(o["tenth"], o["observed_gap"] - o["observed_ci95"], o["observed_gap"] + o["observed_ci95"],
                        color="#104281", alpha=0.2, lw=0)
        for spec, ls, color, label in [("coarse", "--", "#9c9a92", "Popularity only, 4 groups"),
                                       ("fine", ":", "#eb6834", "Popularity only, 8 groups")]:
            n = d[d["spec"] == spec].sort_values("tenth")
            ax.plot(n["tenth"], n["null_gap"], color=color, ls=ls, lw=2, label=label)
        ax.axhline(0, color="#73726c", lw=0.8, ls=":")
        ax.set_title(f"{'BCD'[i]}. {g}", loc="left", fontsize=9)
        style(ax)
    axes[1].set_ylabel("Early v4 minus late v3,\nshare of ratings (pp)", fontsize=8)
    fig.supxlabel("Tenth of the user's rating history", fontsize=8, x=0.43)
    handles, labels = axes[1].get_legend_handles_labels()  # one shared legend for B-D, stacked to the right of panel D
    axes[3].legend(handles, labels, loc="center left", bbox_to_anchor=(1.03, 0.5), frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_depletion_figure(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7), sharey=True)
    for ax, band in zip(axes, BANDS):
        for cohort, color in COHORT_COLORS.items():
            d = res[(res["band"] == band) & (res["cohort"] == cohort)].sort_values("tenth")
            ax.plot(d["tenth"], d["mean"], color=color, lw=2, marker="o", ms=3, label=f"{cohort} mean")
            ax.plot(d["tenth"], d["p10"], color=color, lw=1.5, ls=":", label=f"{cohort} 10th pct")
        ax.set_title(f"Users with {band} ratings", loc="left", fontsize=8.5)
        ax.set_ylim(0, 105)
        style(ax)
    axes[0].set_ylabel("Top-100 movies not yet rated", fontsize=8)
    axes[0].legend(frameon=False, fontsize=6)
    fig.supxlabel("Tenth of the user's rating history (at its first rating)", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_n_figure(cg, path):
    """Figure A2: gap by minimum-ratings threshold, first tenth (left) and last tenth (right)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.0))
    for ax, tenth, title in zip(axes, (1, 10), ("A. First tenth", "B. Last tenth")):
        for i, g in enumerate(GENRES_SHOWN):
            d = cg[(cg["genre"] == g) & (cg["tenth"] == tenth)].sort_values("n_min")
            ax.errorbar(np.arange(len(d)) + (i - 1) * 0.2, d["gap_pp"], yerr=d["ci95"], fmt="o", ms=4, capsize=2,
                        color=GENRE_COLORS[g], label=g)
        ax.set_xticks(range(len(THRESHOLDS)), [f"n ≥ {t}" for t in THRESHOLDS])
        ax.set_xlim(-0.6, len(THRESHOLDS) - 0.4)
        ax.axhline(0, color="#73726c", lw=0.8, ls=":")
        ax.set_title(title, loc="left", fontsize=8.5)
        ax.tick_params(labelsize=7.5)
        ax.grid(axis="y", color="#e6e6e3", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Early v4 minus late v3,\nshare of ratings (pp)", fontsize=8)
    axes[0].legend(frameon=False, fontsize=7, loc="center right")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    (ROOT / "figures").mkdir(exist_ok=True)
    (ROOT / "reports").mkdir(exist_ok=True)

    # A. Popularity over the history
    pop_user = load_pop_per_user()
    pop = summarize_pop(pop_user, ["cohort", "tenth"])
    pop_band = summarize_pop(pop_user, ["cohort", "band", "tenth"])
    gap = pop_gap(pop)
    print("A. Share of ratings on top-100 movies (%), by cohort and tenth:")
    print(pop.pivot(index="tenth", columns="cohort", values="mean").round(1), "\n")
    print("A. Early v4 minus late v3 (pp), with 95% CI:")
    print(gap.round(2), "\n")

    # B. Genre gaps vs the popularity-only expectation (all genre counts are loaded once, at the lowest threshold)
    counts = load_cohort_counts(min(THRESHOLDS))
    obs = observed_counts(counts[counts["n"] >= MIN_RATINGS])
    ok = not_depleted(obs.index)
    kept = obs[ok].reset_index().groupby(["cohort", "tenth"]).size().unstack("tenth")
    print(f"user-tenths kept with >= {MIN_UNRATED} unrated top-100 movies: {int(ok.sum()):,} of {len(obs):,}")
    print(kept.to_string(), "\n")
    frames = []
    for spec in BIN_SQLS:
        null = null_counts(load_user_bins(spec), load_strata(spec)).reindex(
            index=obs.index, columns=obs.columns, fill_value=0)
        keep = null.sum(axis=1) > 0
        for subset, mask in [("all users", keep), (f"unrated >= {MIN_UNRATED}", keep & ok)]:
            r = summarize_null(to_share(obs[mask]), to_share(null[mask]))
            r["spec"], r["subset"] = spec, subset
            frames.append(r)
    res = pd.concat(frames, ignore_index=True)
    acc = accounted_share(res)
    print("B. First tenth: how much of the early-v4 minus late-v3 gap does popularity alone reproduce?")
    print("   (coarse = 4 popularity groups, fine = 8 groups; pp = percentage points)")
    print(acc.round(2).to_string(index=False), "\n")

    # C. Depletion
    dep = summarize_depletion(load_unrated_cached())
    print("C. Top-100 movies not yet rated at the start of tenths 1, 5, 10:")
    print(dep[dep["tenth"].isin([1, 5, 10])].round(1).to_string(index=False), "\n")

    # D. Minimum-ratings sensitivity
    cg = cohort_gaps(counts)
    print("D. Early v4 minus late v3 (pp) by minimum ratings n:")
    print(cg.round(2).to_string(index=False), "\n")

    # E. Star ratings
    stars = stars_summary()
    print("E. Share of ratings (%) at each star value:")
    print(stars["distribution"].round(1).to_string(), "\n")
    print("E. Mean star on popular (1) vs other (0) movies:")
    print(stars["by_popularity"].round(3).to_string(index=False), "\n")
    print("E. Numbers quoted in the text (share of ratings at 3-4.5 stars and at 5 stars; popular minus other movies):")
    print(stars["summary"].round(3).to_string(), "\n")
    print("E. Mean star by tenth (gap = early v4 minus late v3, in stars; leftover = gap - expected_gap):")
    print(stars["by_tenth"].round(3).to_string(index=False), "\n")

    make_main_figure(pop, res, ROOT / "figures/final_f2_main.png")
    make_depletion_figure(dep, ROOT / "figures/final_f2_depletion.png")
    make_n_figure(cg, ROOT / "figures/final_f2_n_sensitivity.png")
    out = {
        "popularity": pop.to_dict("records"),
        "popularity_by_band": pop_band.to_dict("records"),
        "popularity_gap": gap.reset_index().to_dict("records"),
        "genre_vs_popularity_null": res.to_dict("records"),
        "accounted_share_first_tenth": acc.to_dict("records"),
        "depletion": dep.to_dict("records"),
        "n_sensitivity": cg.to_dict("records"),
        "stars": {
            "distribution": stars["distribution"].reset_index().to_dict("records"),
            "summary": stars["summary"].reset_index().to_dict("records"),
            "by_popularity": stars["by_popularity"].to_dict("records"),
            "by_tenth": stars["by_tenth"].to_dict("records"),
        },
    }
    (ROOT / "reports/final_f2.json").write_text(json.dumps(out, indent=2, default=str))
    print("Written: figures/final_f2_*.png, reports/final_f2.json")


if __name__ == "__main__":
    main()