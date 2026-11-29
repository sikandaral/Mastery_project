"""Final report, Finding 3 (platform context): does the movie-based grouping result survive when the movie columns
are limited to movies that existed in both joining periods?

Why: the matrix groups of checkpoint3_groupings.py are built from the movies users rated after their first 20
ratings. Late-v3 and early-v4 users joined two years apart, so a movie released in between can only show up in one of
the two periods, and the groups may partly reflect calendar time. Here the columns are limited to movies that had
already received a rating before the late-v3 window opened (before 2012-11-01), so every user in both periods could
have rated them. Everything else is as in checkpoint3_groupings.py (same users, 50 dimensions, same k-means settings,
same decomposition). The all-movies run is repeated first, as a baseline that must reproduce the saved numbers.

Run after src/checkpoint1.py and src/checkpoint3_groupings.py (this file reads reports/checkpoint3_groupings.json):
    python src/final_finding3.py
Writes:
    reports/final_f3_shared_movies.json

Imports from src/checkpoint2_profiles.py and src/checkpoint3_groupings.py (neither is changed).
"""
import json
import sys
import warnings
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import checkpoint2_profiles as p
import checkpoint3_groupings as g

DIMS = g.MAIN_DIMS  # 50, as in the main run
CUTOFF = p.WINDOW_START  # movies first rated before this date existed for every user in both windows
warnings.simplefilter("ignore", RuntimeWarning)  # spurious matmul warnings seen in CP2; labels are checked in g.matrix_groups


def load_later_ratings(u):
    """Ratings 21 onward of the users in u, with a flag for movies first rated before the cutoff (`shared`)."""
    con = duckdb.connect(str(p.POP_DB), read_only=True)
    con.register("users", u[["userId"]])
    r = con.execute(f"""
        with first_seen as (select movieId, min(ts) as t0 from seqp group by movieId)
        select s.userId, s.movieId, (f.t0 < epoch(timestamp '{CUTOFF}'))::int as shared
        from seqp s
        join users using (userId)
        join first_seen f using (movieId)
        where s.ord > 20
    """).df()
    con.close()
    return r


def build_matrix(u, r, n_cols):
    """User x movie 0/1 matrix (rows in the order of u), each row scaled to length 1 as in g.movie_matrix.
    Returns the matrix and the number of users whose row is empty (no rating left)."""
    row = pd.Index(u["userId"]).get_indexer(r["userId"])
    X = csr_matrix((np.ones(len(r), dtype="float32"), (row, r["movieId"].to_numpy())), shape=(len(u), n_cols))
    empty = int((X.getnnz(axis=1) == 0).sum())
    return normalize(X), empty


def period_masks(u):
    late = (u["start"] >= p.WINDOW_START) & (u["start"] < p.V4)
    early = (u["start"] >= p.V4) & (u["start"] < p.WINDOW_END)
    return late, early


def group_summary(u, labels):
    """Two numbers per grouping: the largest difference between the periods in a group's share of users (pp), and the
    smallest rise in first-20 popular share among groups present in both periods (pp)."""
    late, early = period_masks(u)
    d = pd.DataFrame({"label": np.asarray(labels), "y": u[p.OUTCOME].to_numpy()}, index=u.index)
    share_late = d[late].groupby("label").size() / late.sum()
    share_early = d[early].groupby("label").size() / early.sum()
    gap = (share_early.sub(share_late, fill_value=0)).abs().max()
    rise = (d[early].groupby("label")["y"].mean() - d[late].groupby("label")["y"].mean()).dropna()
    return {"largest share difference (pp)": 100 * float(gap), "smallest rise (pp)": 100 * float(rise.min())}


def run_grouping(u, X, name):
    """Matrix groups for every k on X, with decomposition and summaries."""
    labels, Z, variance = g.matrix_groups(X, DIMS)
    out = {}
    for k in p.KS:
        dec = g.decompose_labels(u, labels[k])
        out[k] = {**dec, **group_summary(u, labels[k])}
    print(f"{name}: SVD keeps {100 * variance:.1f}% of the variance")
    return labels, out, variance


def main():
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    (ROOT / "reports").mkdir(exist_ok=True)
    u = p.load_users().sort_values("userId").reset_index(drop=True)  # same users and order as checkpoint3_groupings.py
    late, early = period_masks(u)

    # Ratings 21+ and how many of them are on shared movies
    r = load_later_ratings(u)
    n_cols = int(r["movieId"].max()) + 1
    movies_all = r["movieId"].nunique()
    movies_shared = r.loc[r["shared"] == 1, "movieId"].nunique()
    period = np.where(late.to_numpy(), "late v3", np.where(early.to_numpy(), "early v4", "other"))
    r["period"] = pd.Series(period, index=u["userId"]).reindex(r["userId"]).to_numpy()
    kept = r[r["period"] != "other"].groupby("period")["shared"].mean() * 100
    print(f"Movies in ratings 21+: {movies_all:,}; shared (first rated before {CUTOFF}): {movies_shared:,}")
    print("Share of ratings 21+ on shared movies (%):", kept.round(1).to_dict())

    # Baseline (all movies) and restricted (shared movies only)
    X_all, empty_all = build_matrix(u, r, n_cols)
    X_shared, empty_shared = build_matrix(u, r[r["shared"] == 1], n_cols)
    print(f"Users with no rating left on shared movies: {empty_shared:,} of {len(u):,}")
    labels_all, base, var_all = run_grouping(u, X_all, "all movies")
    labels_shared, shared, var_shared = run_grouping(u, X_shared, "shared movies")

    # The baseline must reproduce the numbers saved by checkpoint3_groupings.py
    saved = {d["grouping"]: d for d in json.loads((ROOT / "reports/checkpoint3_groupings.json").read_text())["decomposition"]}
    for k in p.KS:
        s = saved[f"matrix, k = {k}"]
        for col in ("composition (pp)", "within (pp)"):
            diff = abs(base[k][col] - s[col])
            if diff > 0.01:
                print(f"WARNING: baseline k = {k} {col} differs from the saved run by {diff:.3f} pp")

    rows = []
    for k in p.KS:
        for name, res in [("all movies", base), ("shared movies", shared)]:
            rows.append({"k": k, "movie columns": name, "mix (pp)": res[k]["composition (pp)"],
                         "within (pp)": res[k]["within (pp)"], "empty groups": res[k]["empty groups"],
                         "largest share difference (pp)": res[k]["largest share difference (pp)"],
                         "smallest rise (pp)": res[k]["smallest rise (pp)"]})
    table = pd.DataFrame(rows)
    ari = pd.DataFrame({"k": p.KS, "ARI, all vs shared movies":
                        [adjusted_rand_score(labels_all[k], labels_shared[k]) for k in p.KS]})
    print("\nDecomposition of the late v3 -> early v4 change in first-20 popular share, matrix groups (pp):")
    print(table.round(2).to_string(index=False))
    print("\nAdjusted Rand Index between the two sets of groups (1 = identical, 0 = unrelated):")
    print(ari.round(2).to_string(index=False))

    out = {"cutoff": CUTOFF, "movies_in_ratings_21plus": movies_all, "movies_shared": movies_shared,
           "share_of_ratings_on_shared_movies_pct": kept.to_dict(), "users_without_shared_ratings": empty_shared,
           "variance_kept": {"all movies": var_all, "shared movies": var_shared},
           "decomposition": table.to_dict("records"), "ari": ari.to_dict("records")}
    (ROOT / "reports/final_f3_shared_movies.json").write_text(json.dumps(out, indent=2, default=float))
    print("\nWritten: reports/final_f3_shared_movies.json")


if __name__ == "__main__":
    main()