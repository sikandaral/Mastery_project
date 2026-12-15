"""Final report: what stays the same in a user's ratings and what changes (v4+ users, v3 as replication).

Reuses the CP3 self-rank test (src/checkpoint3_self_similarity.py): for each user, 50 donors who joined in the same
month and are in the same rating-volume band; self-rank = share of donors whose later ratings are less close to the
user's first 20 than the user's own later ratings (0.5 = chance). Both users' first-20 movies are dropped from both
later profiles (no-repeat correction), and a placebo (a random donor in place of the user) must average 0.5.

Runs (all v4+ unless noted):
  main         n >= 100, later = ratings 21+. Must reproduce CP3 Table 2 exactly (regression check, asserted).
               The stronger null (donors also in the same fifth of first-20 popular share) is reported for genre,
               stars and movie space only: for popularity it fixes the very profile being tested, so ~0.5 is built in.
  persistence  n >= 160; later = four equal 20-rating windows (21-40, 41-60, 81-100, 141-160), same users in each,
               so differences come from distance in the history, not window size. Also within v3.
  check 21-40  n >= 40, later = ratings 21-40 (Sikandar's window, on the self-rank scale).
  check 4+     n >= 40, early = first-20 ratings of 4+ stars, later = ratings 21-40 of 4+ stars; genre and movie
               space only (Sikandar's four-star check, on the self-rank scale).
  held-out SVD n >= 100, users with odd userId; movie space refit on even-userId users only, compared with the
               main movie space on the same users and donors (CP3 commitment).
Description (no test):
  drift        per user and tenth of their history (v4+, n >= 100): popular share, mean stars, genre spread
               (normalized entropy of genre labels, 0 = one genre, 1 = all equally), and movie-space similarity of
               each tenth to the user's own first tenth.
  stars        star distribution; within-user star gap between popular and other movies; star gap by genre.

Run after src/checkpoint1.py has built data/processed/eda.duckdb (about 15 minutes):
    python src/final_user_evolution.py
Writes:
    reports/final_self_rank.csv        every self-rank run (mean, 95% CI, z, p, users, placebo)
    reports/final_drift.csv            drift by tenth (mean and 95% CI per property)
    reports/final_stars.json           star distribution and star gaps
    figures/final_fig1_self_rank.png   Finding 1 figure (self-rank distributions)
    figures/final_fig2_evolution.png   Finding 2 figure (persistence + drift)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import norm
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import checkpoint2_taste as taste
import checkpoint3_self_similarity as cp3  # sample_donors, similarity, self_rank, unit, K, EARLY, DIMS

ALL = ["genre", "popularity", "stars", "movie space"]
WINDOWS = [(21, 40), (41, 60), (81, 100), (141, 160)]
PERSIST_MIN = 160
COLORS = {"genre": "#2a78d6", "popularity": "#eb6834", "stars": "#1baf7a", "movie space": "#7b4fb5"}
LABELS = {"genre": "genre", "popularity": "popularity", "stars": "stars", "movie space": "co-rating profile"}  # names shown in figures


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load():
    """Same users and SVD as CP3 (v3 + v4+, >= 40 ratings), plus each rating's position (ord)."""
    users_sql = f"""
with u as (
    select userId, count(*) as n, min(ts) as first_ts from seqp group by userId
    having count(*) >= {min(cp3.THRESHOLDS)} and min(ts) >= epoch(timestamp '{taste.V3}')
)"""
    u = taste.run_sql(users_sql + " select * from u order by userId").set_index("userId")
    r = taste.run_sql(users_sql + f"""
select s.userId, s.movieId, s.ord, s.ts >= u.first_ts + {cp3.DAY} as d1,
       s.top100_trail::tinyint as pop, s.rating::float as stars
from seqp s join u using (userId) order by s.userId, s.ord""")
    start = pd.to_datetime(u["first_ts"], unit="s")
    u["era"] = np.where(start < taste.V4, "v3", "v4+")
    u["month"] = start.dt.year * 12 + start.dt.month
    u["band"] = pd.cut(u["n"], [0, 99, 299, np.inf], labels=False).astype(int)

    D = {"u": u, "ui": u.index.get_indexer(r["userId"]), "mid": r["movieId"].to_numpy(),
         "ord": r["ord"].to_numpy(), "d1": r["d1"].to_numpy(), "pop": r["pop"].to_numpy(float),
         "stars": r["stars"].to_numpy(float)}
    m = pd.read_parquet(taste.MOVIES, columns=["movieId", "genres"])
    N, ncol = len(u), int(max(D["mid"].max(), m["movieId"].max())) + 1
    early = D["ord"] <= cp3.EARLY
    D["E"] = D["mid"][early].reshape(N, cp3.EARLY)
    assert (D["ui"][early].reshape(N, cp3.EARLY) == np.arange(N)[:, None]).all()
    u["early_pop"] = D["pop"][early].reshape(N, cp3.EARLY).mean(1)
    u["pop_bin"] = np.minimum((u["early_pop"] * 5).astype(int), 4)

    g = m.assign(genre=m["genres"].str.split("|")).explode("genre")
    g = g[~g["genre"].isin(["(no genres listed)", "IMAX"])]
    D["gcols"] = pd.Index(sorted(g["genre"].unique()))
    gm = csr_matrix((np.ones(len(g)), (g["movieId"].to_numpy(), D["gcols"].get_indexer(g["genre"]))),
                    shape=(ncol, len(D["gcols"]))).toarray()
    D["ncol"] = ncol
    D["vecs"] = {"genre": gm, "movie space": fit_svd(D, ~early)}
    print(f"{N:,} users, {len(r):,} ratings")
    return D


def fit_svd(D, mask):
    """Movie x 50 SVD components from the 0/1 matrix of the masked ratings (rows scaled to length 1), as in CP3."""
    B = csr_matrix((np.ones(mask.sum()), (D["ui"][mask], D["mid"][mask])), shape=(len(D["u"]), D["ncol"]))
    svd = TruncatedSVD(n_components=cp3.DIMS, random_state=0).fit(normalize(B))
    vm = svd.components_.T.copy()
    assert np.isfinite(vm).all()
    return vm


def early_profiles(D, mask, vecs):
    """Profiles of the masked early ratings (any subset of the first 20). Returns (profiles, count per user)."""
    N, ui = len(D["u"]), D["ui"][mask]
    cnt = np.bincount(ui, minlength=N).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        prof = {"popularity": np.bincount(ui, D["pop"][mask], N) / cnt,
                "stars": np.bincount(ui, D["stars"][mask], N) / cnt}
    B = csr_matrix((np.ones(mask.sum()), (ui, D["mid"][mask])), shape=(N, D["ncol"]))
    for m, v in vecs.items():
        prof[m] = cp3.unit(B @ v)
    return prof, cnt


def later_profiles(D, mask, vecs):
    """Sorted later-rating table and per-user sums (what cp3.similarity needs), for any set of later ratings."""
    N, lu, lm = len(D["u"]), D["ui"][mask], D["mid"][mask]
    key = lu.astype(np.int64) * D["ncol"] + lm
    o = np.argsort(key, kind="stable")
    t = {"u": lu[o], "m": lm[o], "key": key[o], "popularity": D["pop"][mask][o], "stars": D["stars"][mask][o]}
    B = csr_matrix((np.ones(len(lu)), (lu, lm)), shape=(N, D["ncol"]))
    sums = {"n": np.bincount(lu, minlength=N).astype(float),
            "popularity": np.bincount(lu, D["pop"][mask], N),
            "stars": np.bincount(lu, D["stars"][mask], N),
            **{m: B @ v for m, v in vecs.items()}}
    return t, sums


# ---------------------------------------------------------------------------
# The test (same logic as cp3.run, with any early / later definition)
# ---------------------------------------------------------------------------
def self_rank_run(D, name, keep, early, t, sums, vecs, rng, measures=ALL, stronger=True):
    u = D["u"]
    sub = np.flatnonzero(keep)
    sim = lambda idx, d, drop: sim_with(early, sums, t, vecs, D, idx, d, drop)
    rows, ranks = [], {}
    nulls = {"month + volume": False, "+ first-20 popularity": True} if stronger else {"month + volume": False}
    for null, by_pop in nulls.items():
        key = (u["month"].to_numpy() * 10 + u["band"].to_numpy()) * 10 + (u["pop_bin"].to_numpy() if by_pop else 0)
        donors, ok = cp3.sample_donors(key[sub], rng)
        idx, donors = sub[ok], sub[donors[ok]]
        me = np.repeat(idx[:, None], cp3.K, axis=1)
        own, others = sim(idx, me, [donors]), sim(idx, donors, [me])
        f = np.repeat(donors[np.arange(len(idx)), rng.integers(0, cp3.K, len(idx))][:, None], cp3.K, axis=1)
        fake, others_f = sim(idx, f, [me, donors]), sim(idx, donors, [me, f])
        for m in measures:
            if by_pop and m == "popularity":
                continue  # matching on the tested profile itself: ~0.5 by construction, not informative
            r = cp3.self_rank(own[m], others[m])
            pr = cp3.self_rank(fake[m], others_f[m])
            assert abs(pr.mean() - 0.5) < 0.02, (name, null, m, pr.mean())
            se = r.std() / np.sqrt(len(r))
            rows.append({"run": name, "null": null, "measure": m, "users": len(idx), "mean_self_rank": r.mean(),
                         "ci95": 1.96 * se, "z": (r.mean() - 0.5) / se, "p": 2 * norm.sf(abs(r.mean() - 0.5) / se),
                         "share_top_tenth": (r >= 0.895).mean(), "share_below_half": (r < 0.5).mean(),
                         "placebo_mean": pr.mean()})
            ranks[(null, m)] = r
    return rows, ranks


def sim_with(early, sums, t, vecs, D, idx, d, drop):
    return cp3.similarity(early, sums, t, vecs, D["E"], D["ncol"], idx, d, drop)


# ---------------------------------------------------------------------------
# Description: drift by tenth, stars
# ---------------------------------------------------------------------------
def drift(D, keep):
    """Per user and tenth: popular share, mean stars, genre spread, movie-space similarity to the first tenth."""
    u, ui = D["u"], D["ui"]
    sel = keep[ui]
    n = u["n"].to_numpy()[ui[sel]]
    tenth = np.floor((D["ord"][sel] - 1) * 10.0 / n).astype(int)  # 0..9, same rule as Findings 1-2 of CP3
    cell = ui[sel] * 10 + tenth
    cells, inv = np.unique(cell, return_inverse=True)
    cnt = np.bincount(inv).astype(float)
    df = pd.DataFrame({"user": cells // 10, "tenth": cells % 10 + 1,
                       "popular share": np.bincount(inv, D["pop"][sel]) / cnt,
                       "mean stars": np.bincount(inv, D["stars"][sel]) / cnt})
    B = csr_matrix((np.ones(sel.sum()), (inv, D["mid"][sel])), shape=(len(cells), D["ncol"]))
    G = B @ D["vecs"]["genre"]
    P = G / np.maximum(G.sum(1, keepdims=True), 1)  # a tenth with no genre labels gets spread 0
    with np.errstate(divide="ignore", invalid="ignore"):
        H = -np.nansum(np.where(P > 0, P * np.log(P), 0), axis=1)
    df["genre spread"] = H / np.log(G.shape[1])
    Z = cp3.unit(B @ D["vecs"]["movie space"])
    first = pd.Series(np.arange(len(cells)), index=cells)[(cells // 10) * 10].to_numpy()  # row of the user's tenth 1
    df["similarity to own first tenth"] = (Z * Z[first]).sum(1)
    assert (df.groupby("user").size() == 10).all()
    out = df.drop(columns="user").groupby("tenth").agg(["mean", "std", "count"])
    rows = []
    for col in ["popular share", "mean stars", "genre spread", "similarity to own first tenth"]:
        for tn, s in out[col].iterrows():
            rows.append({"property": col, "tenth": tn, "mean": s["mean"], "ci95": 1.96 * s["std"] / np.sqrt(s["count"]),
                         "users": int(s["count"])})
    return pd.DataFrame(rows)


def stars_summary(D, keep):
    u, ui = D["u"], D["ui"]
    sel = keep[ui]
    st, pop, mid, who = D["stars"][sel], D["pop"][sel], D["mid"][sel], ui[sel]
    dist = pd.Series(st).value_counts(normalize=True).sort_index()
    df = pd.DataFrame({"u": who, "s": st, "p": pop})
    g = df.groupby(["u", "p"])["s"].mean().unstack()
    both = g.dropna()
    gap_pop = both[1] - both[0]
    user_mean = df.groupby("u")["s"].transform("mean")
    dev = st - user_mean.to_numpy()
    gm = D["vecs"]["genre"]
    by_genre = pd.Series({gname: dev[gm[mid, j] > 0].mean() for j, gname in enumerate(D["gcols"])}).sort_values()
    return {"users": int(keep.sum()), "ratings": int(sel.sum()),
            "distribution": {f"{k:g}": round(float(v), 4) for k, v in dist.items()},
            "share_3_to_4.5": float(dist[(dist.index >= 3) & (dist.index <= 4.5)].sum()),
            "share_5": float(dist.get(5.0, 0)),
            "mean_star": float(st.mean()),
            "popular_minus_other_within_user": {"users": int(len(gap_pop)), "mean": float(gap_pop.mean()),
                                                "ci95": float(1.96 * gap_pop.std() / np.sqrt(len(gap_pop)))},
            "genre_minus_user_mean": {k: round(float(v), 3) for k, v in by_genre.items()}}


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def style(ax):
    ax.tick_params(labelsize=7)
    ax.grid(axis="y", color="#e6e6e3", lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def fig1(ranks, path):
    """Self-rank distributions, v4+ main run. The stronger null is drawn for genre, stars and movie space only."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"month + volume": "#2a78d6", "+ first-20 popularity": "#eb6834"}
    labels = {"month + volume": "Matched on month and volume", "+ first-20 popularity": "Also on early popular share"}
    fig, axes = plt.subplots(1, 4, figsize=(8.4, 2.6), sharey=True)
    for ax, m in zip(axes, ["movie space", "genre", "stars", "popularity"]):
        for null in colors:
            if (null, m) not in ranks:
                continue
            r = ranks[(null, m)]
            h, _ = np.histogram(r, bins=cp3.BINS)
            ax.stairs(100 * h / len(r), cp3.BINS, color=colors[null], lw=2, label=labels[null])
            ax.axvline(r.mean(), color=colors[null], lw=1, ls=":")
        ax.axhline(10, color="#73726c", lw=1, ls="--")
        ax.set_title(f"{LABELS[m].capitalize()} (mean {ranks[('month + volume', m)].mean():.3f})", loc="left", fontsize=8.5)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xlabel("Self-rank", fontsize=7.5)
        style(ax)
    axes[0].set_ylabel("Users (%)", fontsize=8)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=7, ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.04))
    fig.text(0.5, -0.09, "Dotted: mean. Gray dashed: chance (10% of users per bin).", ha="center", fontsize=6.5,
             color="#73726c")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig2(res, dr, path):
    """A: self-rank by later window (persistence). B-D: drift by tenth."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 4, figsize=(9.6, 2.7), gridspec_kw={"width_ratios": [1.5, 1, 1, 1]})
    a = axes[0]
    p = res[(res["run"].str.startswith("persistence v4+")) & (res["null"] == "month + volume")]
    x = np.arange(len(WINDOWS))
    ends = {}
    for m in ALL:
        s = p[p["measure"] == m].set_index("run").loc[[f"persistence v4+ {w[0]}-{w[1]}" for w in WINDOWS]]
        a.errorbar(x, s["mean_self_rank"], yerr=s["ci95"], color=COLORS[m], lw=2, marker="o", ms=4, capsize=2)
        ends[m] = s["mean_self_rank"].iloc[-1]
    last = -1
    for m, y in sorted(ends.items(), key=lambda kv: kv[1]):  # direct labels, nudged apart so they never overlap
        y = max(y, last + 0.022)
        a.text(x[-1] + 0.12, y, LABELS[m], color="#30302e", fontsize=7, va="center")
        last = y
    a.axhline(0.5, color="#73726c", lw=1, ls="--")
    a.text(0, 0.51, "chance", fontsize=6.5, color="#73726c")
    a.set_xticks(x, [f"{w[0]}-{w[1]}" for w in WINDOWS], fontsize=7)
    a.set_xlim(-0.2, len(WINDOWS) + 0.9)
    a.set_ylim(0.45, 0.85)
    a.set_xlabel("Later ratings compared with ratings 1-20", fontsize=7.5)
    a.set_ylabel("Mean self-rank", fontsize=8)
    a.set_title("A. How long the first 20 describe a user", loc="left", fontsize=8.5)
    style(a)
    for ax, (col, title, scale, ylim) in zip(axes[1:], [("popular share", "B. Popular share (%)", 100, (0, 60)),
                                                        ("mean stars", "C. Mean stars", 1, (3.0, 4.2)),
                                                        ("genre spread", "D. Genre spread (0-1)", 1, (0, 1))]):
        s = dr[dr["property"] == col]
        ax.plot(s["tenth"], scale * s["mean"], color="#30302e", lw=2, marker="o", ms=3)
        ax.fill_between(s["tenth"], scale * (s["mean"] - s["ci95"]), scale * (s["mean"] + s["ci95"]),
                        color="#30302e", alpha=0.15, lw=0)
        ax.set_title(title, loc="left", fontsize=8.5)
        ax.set_ylim(*ylim)  # honest scales: genre spread is nearly flat, and the y axes say so
        ax.set_xticks([1, 5, 10])
        ax.set_xlabel("Tenth of history", fontsize=7.5)
        style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
def main():
    pd.set_option("display.width", 250)
    D = load()
    u, ui, ordv, vecs = D["u"], D["ui"], D["ord"], D["vecs"]
    v4 = (u["era"] == "v4+").to_numpy()
    n = u["n"].to_numpy()
    early_all, _ = early_profiles(D, ordv <= cp3.EARLY, vecs)
    rows = []

    # main: must reproduce CP3 (same users, SVD, seed and run order as CP3's first run)
    rng = np.random.default_rng(0)
    t, sums = later_profiles(D, ordv > cp3.EARLY, vecs)
    r, ranks_main = self_rank_run(D, "main v4+ n>=100", v4 & (n >= 100), early_all, t, sums, vecs, rng)
    rows += r
    old = pd.read_csv(ROOT / "reports/checkpoint3_self_similarity.csv")
    old = old[(old.era == "v4+") & (old.n_min == 100) & (old.later == "all")].set_index(["null", "measure"])
    for x in r:
        assert abs(x["mean_self_rank"] - old.loc[(x["null"], x["measure"]), "mean_self_rank"]) < 1e-9, x
    print("  regression check passed: main run reproduces CP3 Table 2")

    rng = np.random.default_rng(1)
    for era, keep_era in [("v4+", v4), ("v3", ~v4)]:
        for a, b in WINDOWS:
            t, sums = later_profiles(D, (ordv >= a) & (ordv <= b), vecs)
            r, _ = self_rank_run(D, f"persistence {era} {a}-{b}", keep_era & (n >= PERSIST_MIN), early_all, t, sums,
                                 vecs, rng)
            rows += r
            print(f"  done: persistence {era} {a}-{b}")

    t, sums = later_profiles(D, (ordv > 20) & (ordv <= 40), vecs)
    rows += self_rank_run(D, "check 21-40 v4+ n>=40", v4 & (n >= 40), early_all, t, sums, vecs, rng)[0]
    hi = D["stars"] >= 4
    early_hi, cnt_hi = early_profiles(D, (ordv <= 20) & hi, vecs)
    t, sums = later_profiles(D, (ordv > 20) & (ordv <= 40) & hi, vecs)
    keep = v4 & (n >= 40) & (cnt_hi >= 1) & (sums["n"] >= 1)
    rows += self_rank_run(D, "check 4+ stars v4+ n>=40", keep, early_hi, t, sums, vecs, rng,
                          measures=["genre", "movie space"])[0]
    print("  done: Sikandar's checks")

    odd = (u.index.to_numpy() % 2 == 1)
    later_mask = ordv > cp3.EARLY
    vm_even = fit_svd(D, later_mask & ~odd[ui])
    for label, v in [("main SVD", vecs), ("held-out SVD", {"genre": vecs["genre"], "movie space": vm_even})]:
        e, _ = early_profiles(D, ordv <= cp3.EARLY, v)
        t, sums = later_profiles(D, later_mask, v)
        rows += self_rank_run(D, f"{label} v4+ n>=100 odd ids", v4 & (n >= 100) & odd, e, t, sums, v,
                              np.random.default_rng(2), measures=["movie space"], stronger=False)[0]
    print("  done: held-out SVD")

    res = pd.DataFrame(rows)
    res.to_csv(ROOT / "reports/final_self_rank.csv", index=False)
    show = res.assign(mean=res.mean_self_rank.round(3), ci=res.ci95.round(3), top=(100 * res.share_top_tenth).round(1),
                      below=(100 * res.share_below_half).round(1), z=res.z.round(1))
    print(show[["run", "null", "measure", "users", "mean", "ci", "z", "p", "top", "below", "placebo_mean"]]
          .to_string(index=False))

    dr = drift(D, v4 & (n >= 100))
    dr.to_csv(ROOT / "reports/final_drift.csv", index=False)
    print(dr.pivot(index="tenth", columns="property", values="mean").round(3).to_string())
    stars = stars_summary(D, v4 & (n >= 100))
    (ROOT / "reports/final_stars.json").write_text(json.dumps(stars, indent=2))
    print(json.dumps(stars, indent=1))

    fig1(ranks_main, ROOT / "figures/final_fig1_self_rank.png")
    fig2(res, dr, ROOT / "figures/final_fig2_evolution.png")
    print("All checks passed. Written: reports/final_self_rank.csv, final_drift.csv, final_stars.json, "
          "figures/final_fig1_self_rank.png, final_fig2_evolution.png")


if __name__ == "__main__":
    main()
