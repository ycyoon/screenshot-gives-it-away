"""Post-review additional analysis (exploratory): click-model baselines for the OPeRA page-wide task (316 decisions).

Each decision has the N cards of the results page in page (DOM) order, exactly one of which is clicked. Inputs are
label-free: card attributes, the pre-action screen's OCR visibility of each card, and the session exposure features
of 25_exposure_features.py (screens up to the pre-action screen on which the card's title was read; estimated in-view
time). Attractiveness features are those of the visible-candidate logistic regression (06), minus the position terms:
log rating count, rating, has-rating, BM25(query, title), TF-IDF cosine(history, title), sponsored, price relative to
the page median; standardized on the training rows.

Models (all fit by maximum likelihood with L-BFGS and a small L2 penalty, 1e-2, on all weights):
  PBM            P(C_i = 1) = sigmoid(theta_b(i)) * sigmoid(w.x_i + w0); b(i) = page-position bucket (ranks 1..10, 11-15,
                 16-20, 21-30, 31-45, 46+). Every card of a decision is an observation (click / no click), the usual PBM
                 likelihood; cards are ranked by P(C_i = 1).
  PBM-position   PBM with constant attractiveness (examination by page position only).
  VPBM           viewport-aware PBM: logit examination = theta_b(i) + beta_on * on_screen_i.
  VPBM+history   + beta_above * (card above the current viewport in page order, i.e. scrolled past)
                 + beta_seen * (title read on an earlier screenshot and not on the current screen) + beta_t * log(1 + in-view s).
  Cascade        scan in page order, click the first attractive card: P(click i) = a_i * prod_{j before i} (1 - a_j),
                 a = sigmoid(w.x + w0). Only the clicked card is observed, so the likelihood of a decision is
                 a_c * prod_{j before c}(1 - a_j) (cards after the click are unobserved). Ranked by P(click i).
  V-Cascade      cascade whose scan starts at the first card of the current viewport (page order), continues down to the
                 end of the page and then wraps to the cards above the viewport. If no card is visible, page order.
Reference: logistic regression over cards on attractiveness + log DOM rank (LR), and LR + on_screen (LR+vis).

Protocols: (1) fit on development users (149 decisions) and evaluate on held-out users (167), as the pre-registered
page-wide comparisons; (2) user-grouped 5-fold CV over all 316 decisions, averaged over 10 fold seeds (as 26_page_lr).
Reported with the paper's conditions at the same decisions (DOM rank, Page text, Visibility, Visibility + screenshot,
Qwen3-VL 2B-32B). MRR / Hit@1 with 95% cluster-bootstrap CIs by user; the on-screen vs off-screen split of
(VPBM - PBM) mirrors the paper's (Visibility - Page text) split. The split is defined from the label (diagnostic).
Output: results/postreview_click_models.json
Run from the repository root: PYTHONPATH=src python scripts/64_click_models.py
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from scipy.optimize import minimize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, "src")
from sightrec.paths import PROCESSED, RESULTS  # noqa: E402
from sightrec.task import sample_metrics, tokenize  # noqa: E402

try:
    from sightrec import stats as ST
except ImportError:
    _spec = importlib.util.spec_from_file_location("st", Path(__file__).resolve().parents[1] / "src" / "sightrec" / "stats.py")
    ST = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(ST)
OUTS = {RESULTS, Path(__file__).resolve().parents[1] / "results"}
ATTR = ["log_rating_count", "rating", "has_rating", "query_rel", "history_sim", "sponsored", "rel_price"]
L2 = 1e-2
EDGES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 30, 45]  # bucket = number of edges < rank (1-based rank)


def price_val(p):
    try:
        return float(p.replace("$", "").replace(",", "").split()[0])
    except Exception:
        return np.nan


def build():
    S = [json.loads(l) for l in open(PROCESSED / "opera_prehover_input.jsonl")]
    F = {json.loads(l)["sample_id"]: json.loads(l) for l in open(PROCESSED / "opera_prehover_screen_features.jsonl")}
    E = {json.loads(l)["sample_id"]: json.loads(l) for l in open(PROCESSED / "opera_traj_exposure.jsonl")}
    rows = []
    for s in S:
        cands = sorted(s["candidate_items"], key=lambda c: c["dom_rank"])
        titles = [c["title"] for c in cands]
        vis = {c["slug"] for c in F[s["sample_id"]]["candidates"] if c["visible"]}
        q = tokenize(s["search_query"])
        rel = BM25Okapi([tokenize(t) or ["_"] for t in titles]).get_scores(q) if q else np.zeros(len(cands))
        h = s["history_before_decision"]
        hist = " ".join(e["text"] for e in h["in_session"] + h["prior_sessions"])
        if hist.strip():
            vec = TfidfVectorizer().fit(titles + [hist])
            hs = cosine_similarity(vec.transform(titles), vec.transform([hist]))[:, 0]
        else:
            hs = np.zeros(len(cands))
        prices = np.array([price_val(c["price"]) for c in cands])
        med = np.nanmedian(prices) if np.isfinite(prices).any() else np.nan
        vis_pos = [i for i, c in enumerate(cands) if c["slug"] in vis]
        first_vis = min(vis_pos) if vis_pos else None
        for i, c in enumerate(cands):
            e = E[s["sample_id"]]["cards"][c["slug"]]
            on = int(c["slug"] in vis)
            rows.append({"sample_id": s["sample_id"], "user_id": s["user_id"], "split": s["split"], "pos": i, "rank": i + 1,
                         "is_target": int(c["slug"] == s["observed_choice"]), "dom_rank": c["dom_rank"],
                         "log_rating_count": np.log1p(c["rating_count"] or 0), "rating": c["rating"] or 0.0, "has_rating": int(c["rating"] is not None),
                         "query_rel": float(rel[i]), "history_sim": float(hs[i]), "sponsored": int(bool(c["sponsored_link"])),
                         "rel_price": float(prices[i] / med) if np.isfinite(prices[i]) and med and np.isfinite(med) else 1.0,
                         "on_screen": on, "above": int(first_vis is not None and i < first_vis and not on),
                         "seen_before_off": int(e["ocr_seen"] > 0 and not on), "log_inview": float(np.log1p(e["inview_s"] or 0.0)),
                         "scan_start": first_vis if first_vis is not None else 0})
    d = pd.DataFrame(rows)
    d["bucket"] = np.searchsorted(EDGES, d["rank"].to_numpy(), side="left")
    return d


def sig(z):
    return 1 / (1 + np.exp(-z))


class Data:
    def __init__(self, d, mu=None, sd=None, exam=()):
        X = d[ATTR].to_numpy(float)
        self.mu = X.mean(0) if mu is None else mu
        self.sd = X.std(0) + 1e-6 if sd is None else sd
        self.X = np.hstack([(X - self.mu) / self.sd, np.ones((len(d), 1))])
        nb = len(EDGES) + 1
        self.B = np.eye(nb)[d.bucket.to_numpy()]
        self.Ex = d[list(exam)].to_numpy(float) if exam else np.zeros((len(d), 0))
        self.c = d.is_target.to_numpy(float)
        self.sid = d.sample_id.to_numpy()
        # scan order for cascades
        self.groups = [np.flatnonzero(self.sid == s) for s in pd.unique(self.sid)]


def pbm_fit(D, use_attr=True):
    nb, ne, na = D.B.shape[1], D.Ex.shape[1], D.X.shape[1]

    def unpack(p):
        return p[:nb], p[nb:nb + ne], (p[nb + ne:] if use_attr else np.zeros(na))

    def f(p):
        th, be, w = unpack(p)
        u = D.B @ th + D.Ex @ be
        v = D.X @ w if use_attr else np.zeros(len(D.c))
        g, a = sig(u), sig(v)
        P = np.clip(g * a, 1e-12, 1 - 1e-12)
        ll = D.c * np.log(P) + (1 - D.c) * np.log(1 - P)
        dP = D.c / P - (1 - D.c) / (1 - P)  # d ll / d P
        du = dP * a * g * (1 - g)
        dv = dP * g * a * (1 - a)
        grad = np.concatenate([D.B.T @ du, D.Ex.T @ du] + ([D.X.T @ dv] if use_attr else []))
        n = len(D.groups)
        return -(ll.sum() / n) + L2 * (p @ p), -(grad / n) + 2 * L2 * p

    p0 = np.zeros(nb + ne + (na if use_attr else 0))
    if use_attr:
        p0[-1] = -1.0
    r = minimize(f, p0, jac=True, method="L-BFGS-B", options={"maxiter": 5000})
    return unpack(r.x), r


def pbm_score(D, params, use_attr=True):
    th, be, w = params
    return sig(D.B @ th + D.Ex @ be) * (sig(D.X @ w) if use_attr else 1.0)


def scan_orders(D, d, viewport):
    orders = []
    pos = d.pos.to_numpy()
    start = d.scan_start.to_numpy()
    for g in D.groups:
        o = g[np.argsort(pos[g])]
        if viewport:
            k = int(start[g[0]])
            o = np.concatenate([o[k:], o[:k]])
        orders.append(o)
    return orders


def cascade_fit(D, orders):
    na = D.X.shape[1]
    # observed part of each decision: cards scanned up to and including the click
    obs, clk = [], []
    for o in orders:
        t = int(np.flatnonzero(D.c[o] == 1)[0])
        obs.append(o[:t])
        clk.append(o[t])
    skip = np.concatenate(obs) if obs else np.array([], int)
    clk = np.array(clk)
    n = len(orders)

    def f(w):
        a_c = sig(D.X[clk] @ w)
        a_s = sig(D.X[skip] @ w)
        ll = np.log(np.clip(a_c, 1e-12, 1)).sum() + np.log(np.clip(1 - a_s, 1e-12, 1)).sum()
        grad = D.X[clk].T @ (1 - a_c) - D.X[skip].T @ a_s
        return -ll / n + L2 * (w @ w), -grad / n + 2 * L2 * w

    w0 = np.zeros(na)
    w0[-1] = -2.0
    return minimize(f, w0, jac=True, method="L-BFGS-B", options={"maxiter": 5000}).x


def cascade_score(D, orders, w):
    a = sig(D.X @ w)
    s = np.zeros(len(a))
    for o in orders:
        surv = np.concatenate([[1.0], np.cumprod(1 - a[o])[:-1]])
        s[o] = a[o] * surv
    return s


MODELS = ["PBM-position", "PBM", "VPBM", "VPBM+history", "Cascade", "V-Cascade", "LR", "LR+vis"]
EXAM = {"VPBM": ["on_screen"], "VPBM+history": ["on_screen", "above", "seen_before_off", "log_inview"]}


def fit_predict(tr, te):
    """Returns {model: scores for te rows} and fitted parameters for reporting."""
    out, params = {}, {}
    for m in ["PBM-position", "PBM", "VPBM", "VPBM+history"]:
        ex = EXAM.get(m, [])
        Dtr = Data(tr, exam=ex)
        Dte = Data(te, Dtr.mu, Dtr.sd, exam=ex)
        ua = m != "PBM-position"
        p, r = pbm_fit(Dtr, ua)
        out[m] = pbm_score(Dte, p, ua)
        params[m] = {"theta_buckets": p[0].round(3).tolist(), "beta_exam": dict(zip(ex, p[1].round(3).tolist())),
                     "w_attr": dict(zip(ATTR + ["bias"], p[2].round(3).tolist())), "converged": bool(r.success)}
    for m, vp in [("Cascade", False), ("V-Cascade", True)]:
        Dtr, = (Data(tr),)
        Dte = Data(te, Dtr.mu, Dtr.sd)
        w = cascade_fit(Dtr, scan_orders(Dtr, tr, vp))
        out[m] = cascade_score(Dte, scan_orders(Dte, te, vp), w)
        params[m] = {"w_attr": dict(zip(ATTR + ["bias"], w.round(3).tolist()))}
    for m, cols in [("LR", ATTR + ["log_rank"]), ("LR+vis", ATTR + ["log_rank", "on_screen"])]:
        Xtr, Xte = tr[cols].to_numpy(float), te[cols].to_numpy(float)
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        clf = LogisticRegression(C=1.0, max_iter=3000).fit((Xtr - mu) / sd, tr.is_target)
        out[m] = clf.decision_function((Xte - mu) / sd)
    return out, params


def per_decision(te, scores):
    rec = []
    te = te.reset_index(drop=True)
    for sid, g in te.groupby("sample_id", sort=False):
        idx = g.index.to_numpy()
        t = int(np.argmax(g.is_target.to_numpy()))
        r = {"sample_id": sid, "user_id": g.user_id.iloc[0], "split": g.split.iloc[0], "target_visible": bool(g.on_screen.iloc[t]),
             "n_cands": len(g)}
        for m, s in scores.items():
            mm = sample_metrics(np.asarray(s)[idx], t)
            r[f"{m}:rr"], r[f"{m}:hit1"] = mm["rr"], mm["hit1"]
        rec.append(r)
    return pd.DataFrame(rec)


def level(x, users):
    return {"mean": float(np.mean(x)), "CI95": ST.boot_ci(np.asarray(x, float), np.asarray(users))}


def report(P, vlm):
    """P: per-decision metrics of click models; vlm: per-decision rr/hit1 of the paper's conditions (same decisions)."""
    J = P.merge(vlm, on=["sample_id", "user_id"], how="left")
    out = {"n": int(len(J)), "users": int(J.user_id.nunique()), "MRR": {}, "Hit@1": {}}
    conds = [f"{m}:" for m in MODELS] + sorted({c.rsplit(":", 1)[0] + ":" for c in vlm.columns if c.endswith(":rr")})
    for c in conds:
        out["MRR"][c[:-1]] = level(J[c + "rr"], J.user_id)
        out["Hit@1"][c[:-1]] = level(J[c + "hit1"], J.user_id)
    diffs = {}
    pairs = [("VPBM", "PBM"), ("VPBM+history", "VPBM"), ("VPBM+history", "PBM"), ("PBM", "DOM rank"), ("VPBM", "DOM rank"),
             ("V-Cascade", "Cascade"), ("LR+vis", "LR")]
    pairs += [(f"{m} Visibility", f"{m} Page text") for m in ["2B", "4B", "8B", "32B"]]
    pairs += [("VPBM", f"{m} Visibility") for m in ["2B", "4B", "8B", "32B"]]
    for a, b in pairs:
        d = (J[f"{a}:rr"] - J[f"{b}:rr"]).to_numpy()
        r = {"all": ST.summarize(d, J.user_id.to_numpy(), equiv=False)}
        for lab, m in [("clicked card on screen", J.target_visible.to_numpy()), ("not on screen", ~J.target_visible.to_numpy())]:
            r[lab] = ST.summarize(d[m], J.user_id.to_numpy()[m], equiv=False)
        diffs[f"{a} - {b}"] = r
    out["diffs_MRR"] = diffs
    out["MRR_by_target_on_screen"] = {c[:-1]: {"on": float(J.loc[J.target_visible, c + "rr"].mean()), "off": float(J.loc[~J.target_visible, c + "rr"].mean())}
                                     for c in conds}
    out["n_target_on_screen"] = int(J.target_visible.sum())
    return out


def vlm_table():
    rows = []
    for m, tag in [("2B", "q2b"), ("4B", "q4b"), ("8B", "q8b"), ("32B", "q32b")]:
        d = pd.read_csv(RESULTS / f"page_metrics_{tag}_per_sample.csv")
        for cond, name in [("P1", "Page text"), ("P1_vis", "Visibility"), ("P3_raw", "Visibility + screenshot"), ("P0_dom_rank", "DOM rank")]:
            x = d[d.condition == cond][["sample_id", "user_id", "rr", "hit1"]]
            nm = name if cond == "P0_dom_rank" else f"{m} {name}"
            if cond == "P0_dom_rank" and m != "2B":
                continue
            rows.append(x.rename(columns={"rr": f"{nm}:rr", "hit1": f"{nm}:hit1"}).set_index(["sample_id", "user_id"]))
    return pd.concat(rows, axis=1).reset_index()


def main():
    d = build()
    d["log_rank"] = np.log(d["rank"])
    vlm = vlm_table()
    res = {"label": "post-review additional analysis (exploratory)", "attractiveness_features": ATTR, "rank_buckets_upper_edges": EDGES + ["inf"], "L2": L2}
    # (1) dev -> held-out
    tr, te = d[d.split == "dev_pilot"].reset_index(drop=True), d[d.split == "holdout_users"].reset_index(drop=True)
    sc, params = fit_predict(tr, te)
    P_hold = per_decision(te, sc)
    res["dev_to_holdout"] = {"n_train_decisions": int(tr.sample_id.nunique()), "params": params, **report(P_hold, vlm)}
    # (2) grouped 5-fold CV over all 316, 10 seeds, metrics averaged over seeds per decision
    users = np.array(sorted(d.user_id.unique()))
    allp = []
    for seed in range(10):
        u = users.copy()
        np.random.default_rng(seed).shuffle(u)
        fold = d.user_id.map({x: i % 5 for i, x in enumerate(u)})
        for k in range(5):
            tr, te = d[fold != k].reset_index(drop=True), d[fold == k].reset_index(drop=True)
            s, _ = fit_predict(tr, te)
            allp.append(per_decision(te, s).assign(seed=seed))
    A = pd.concat(allp)
    num = [c for c in A.columns if c.endswith(":rr") or c.endswith(":hit1")]
    A = A.groupby(["sample_id", "user_id", "split", "target_visible", "n_cands"])[num].mean().reset_index()
    res["cv_316"] = report(A, vlm)
    for o in OUTS:
        o.mkdir(exist_ok=True)
        json.dump(res, open(o / "postreview_click_models.json", "w"), indent=1)
    for k in ["dev_to_holdout", "cv_316"]:
        r = res[k]
        print(f"== {k} n={r['n']} (target on screen {r['n_target_on_screen']})")
        for c, v in r["MRR"].items():
            oo = r["MRR_by_target_on_screen"][c]
            print(f"  {c:32s} MRR {v['mean']:.3f} [{v['CI95'][0]:.3f}, {v['CI95'][1]:.3f}]  Hit@1 {r['Hit@1'][c]['mean']:.3f}  on {oo['on']:.3f} off {oo['off']:.3f}")
        for c, v in r["diffs_MRR"].items():
            s = "  ".join(f"{lab[:6]} {x['mean']:+.3f} [{x['CI95'][0]:+.3f}, {x['CI95'][1]:+.3f}]" for lab, x in v.items())
            print(f"  {c:40s} {s}")
    print(json.dumps(res["dev_to_holdout"]["params"], indent=0)[:3000])


if __name__ == "__main__":
    main()
