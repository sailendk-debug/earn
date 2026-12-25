"""Extra results for the EARN paper from files that are ALREADY saved. Trains nothing, changes nothing.

Run in the folder that holds run_market.py and work/ (no GPU needed):
    python earn_extra.py [--members "/content/d/sp500/S&P 500 Historical Components.csv"]

Writes earn_extra_results.txt:
  A  the kappa = 0 row (EARN's own price anchor)
  B  results by test year
  C  half-life H and prior lambda of each test year
  D  H1-H3 for every finished seed, and averaged over seeds
  E  which prices are missing
"""
import argparse, glob, os
import numpy as np, pandas as pd

YEARS = (2020, 2021, 2022, 2023); GRID = [(h, p) for h in (5, 10, 20, 40, 80) for p in (5., 20., 80.)]
RENAMES = {"FB": "META", "ANTM": "ELV", "BBT": "TFC", "WLTW": "WTW", "RE": "EG", "PKI": "RVTY", "FISV": "FI", "ABC": "COR", "BLL": "BALL",
           "CTL": "LUMN", "SYMC": "GEN", "NLOK": "GEN", "LB": "BBWI", "COG": "CTRA", "KORS": "CPRI", "COH": "TPR", "HRS": "LHX", "TMK": "GL",
           "JEC": "J", "PCLN": "BKNG", "UTX": "RTX", "HCN": "WELL", "HCP": "DOC", "PEAK": "DOC", "CBS": "PARA", "VIAC": "PARA", "DISCA": "WBD",
           "ADS": "BFH", "FBHS": "FBIN", "GPS": "GAP"}
LINES = []


def say(*x):
    s = " ".join(map(str, x)); print(s, flush=True); LINES.append(s)


lg = lambda p: np.log(p) - np.log1p(-p)
sg = lambda z: 1 / (1 + np.exp(-z))
clip = lambda p: np.asarray(p, np.float64).clip(1e-6, 1 - 1e-6)
ll = lambda p, y: -(y * np.log(clip(p)) + (1 - y) * np.log(1 - clip(p)))


def nw_t(x, lag=5):                                     # same formula as run_market.py
    x = np.asarray(x); e = x - x.mean(); v = e @ e / len(x)
    for k in range(1, lag + 1): v += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / len(x)
    return x.mean() / (max(v, 1e-30) / len(x)) ** .5


def pval(t):
    from scipy.stats import norm
    return 2 * norm.sf(abs(t))


def anchor(z, mu):
    """Price-anchor probability rebuilt from EARN's saved ablations, and the two scaled corrections.
    Without news the "news only" forecast IS the anchor (exact). With news:
    logit(news only) + logit(charts only) - logit(no adjustment), exact up to the small adjustment for conditions."""
    n, c, f = (lg(clip(z[k])) for k in ("earn_news", "earn_chart", "earn_nomod"))
    b = np.where(mu, n + c - f, n)
    return b, f - c, np.where(mu, f - n, f - b), np.abs((n + c - f) - n)[~mu]


def recover(day, y, b, A, B, mu, ka):
    """Find (H, lambda) whose trust recursion reproduces the saved daily average coefficients.
    The state at the start of each usable stretch is unknown and is fitted by least squares."""
    days = np.unique(day); p = sg(b); rows = {}
    for j, (corr, name) in enumerate(((A, "news"), (B, "chart"))):
        k = ka[name].reindex(days).values; s = np.full(len(days), np.nan); f = s.copy()
        for i, d in enumerate(days):
            r = (day == d) & (mu if j == 0 else True)
            if not r.any(): s[i] = f[i] = 0; continue
            if not np.isfinite(k[i]) or k[i] < .05: continue
            de = corr[r] / k[i]; s[i] = ((y[r] - p[r]) * de).sum(); f[i] = (p[r] * (1 - p[r]) * de ** 2).sum()
        rows[name] = (k, s, f)
    res = []
    for H, lam in GRID:
        g = .5 ** (1 / H); sse = n = 0
        for k, s, f in rows.values():
            i = 0
            while i < len(k):
                if not np.isfinite(s[i]): i += 1; continue
                e = i
                while e < len(k) and np.isfinite(s[e]): e += 1
                if e - i >= 15:
                    S = np.zeros(e - i); F_ = S.copy()
                    for t in range(1, e - i): S[t] = g * S[t - 1] + s[i + t - 1]; F_[t] = g * F_[t - 1] + f[i + t - 1]
                    q = k[i:e]; ok = np.isfinite(q) & (q > .05) & (q < 2.8); w = g ** np.arange(e - i); den = lam + F_
                    if ok.sum() >= 10:
                        # q*(lam+F+w*F0) = lam+S+w*S0  ->  linear in S0, F0; F0 >= 0
                        X = np.stack([w, -q * w], 1)[ok] / den[ok, None]; Y = (q * den - lam - S)[ok] / den[ok]
                        co = np.linalg.lstsq(X, Y, rcond=None)[0]
                        if co[1] < 0: co = np.array([(X[:, 0] @ Y) / (X[:, 0] @ X[:, 0]), 0.])
                        fit = (lam + S + w * co[0]) / (den + w * co[1]); sse += ((fit - q)[ok] ** 2).sum(); n += ok.sum()
                i = e
        res.append(((sse / n) ** .5 if n else np.inf, H, lam, n))
    return sorted(res)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--work", default="work"); ap.add_argument("--members"); a = ap.parse_args()
    W, out = a.work, f"{a.work}/full"
    z = np.load(f"{W}/panel.npz"); valid, ret, names = z["valid"], z["ret"], z["names"]; days = pd.DatetimeIndex(z["days"]); yr = days.year.values
    key = np.load(f"{W}/text.npz")["key"]; MU = np.zeros(valid.shape, bool); MU[key[:, 0], key[:, 1]] = True
    F = {}
    for Y in YEARS:
        te = np.arange(len(days))[yr == Y]; t, n = np.nonzero(valid[te]); t = te[t]
        F[Y] = dict(t=t, y=(ret[t, n] > 0).astype(float), mu=MU[t, n])
    load = lambda k, Y, s=0: np.load(f"{out}/{k}_{Y}_{s}.npz")
    from sklearn.metrics import roc_auc_score, matthews_corrcoef, balanced_accuracy_score

    say("A. KAPPA = 0 ROW (seed 0)"); base, parts = {}, {}
    for Y in YEARS:
        e, f = load("earn", Y), F[Y]; assert len(e["earn"]) == len(f["y"]), "saved forecasts do not match panel.npz"
        ex = f"{out}/extra_{Y}_0.npz"
        if os.path.exists(ex): base[Y] = np.load(ex)["anchor"].astype(float); say(f"  {Y}: anchor read from file (exact)")
        else:
            b, A, B, err = anchor(e, f["mu"]); base[Y] = sg(b); parts[Y] = (b, A, B)
            say(f"  {Y}: exact for {100 * (~f['mu']).mean():.1f}% of stock-days; check of the formula where the exact value is known: "
                f"mean |error| {err.mean():.6f}, 99th pct {np.quantile(err, .99):.6f} (log-odds)")
    cat = lambda fn: np.concatenate([fn(Y) for Y in YEARS])
    y, mu, day = cat(lambda Y: F[Y]["y"]), cat(lambda Y: F[Y]["mu"]), cat(lambda Y: F[Y]["t"])
    P = {"EARN": cat(lambda Y: load("earn", Y)["earn"]), "EARN, kappa=0 (own anchor)": cat(lambda Y: base[Y]), "Price-only LSTM": cat(lambda Y: load("price", Y)["price"]),
         "Fixed trust (kappa=1)": cat(lambda Y: load("earn", Y)["earn_fixed"]), "No surprise step": cat(lambda Y: load("earn_nosurprise", Y)["earn_nosurprise"]),
         "AAF": cat(lambda Y: load("aaf", Y)["aaf"]), "Online expert weighting": cat(lambda Y: load("experts", Y)["experts"]), "Majority class": cat(lambda Y: load("majority", Y)["majority"])}
    dm = lambda p, q, m=slice(None): pd.Series((ll(p, y) - ll(q, y))[m]).groupby(day[m]).mean().values
    say(f"  {'model':<30}{'Acc':>7}{'BalAcc':>8}{'AccNews':>9}{'AUC':>8}{'MCC':>9}{'LogLoss':>9}{'gain e-4':>10}{'t':>7}{'p':>7}")
    for k, p in P.items():
        c = p > .5; g = dm(p, P["EARN"]); t = nw_t(g) if k != "EARN" else np.nan
        say(f"  {k:<30}{100 * (c == y).mean():7.2f}{100 * balanced_accuracy_score(y, c):8.2f}{100 * (c == y)[mu].mean():9.2f}{roc_auc_score(y, p):8.4f}{matthews_corrcoef(y, c):9.4f}{ll(p, y).mean():9.5f}{1e4 * g.mean():+10.2f}{t:7.2f}{pval(t):7.3f}")

    say("\nB. BY TEST YEAR: log loss of EARN, then gain of EARN (x1e-4) with t in brackets")
    for Y in YEARS:
        m = np.isin(day, F[Y]["t"]); say(f"  {Y}: EARN {ll(P['EARN'], y)[m].mean():.5f}, constant 0.69315")
        for k in P:
            if k != "EARN": g = dm(P[k], P["EARN"], m); say(f"      vs {k:<30}{1e4 * g.mean():+8.1f} ({nw_t(g):.2f})")

    say("\nC. SELECTED H AND LAMBDA (seed 0)")
    for Y in YEARS:
        ex = f"{out}/extra_{Y}_0.npz"
        if os.path.exists(ex): q = np.load(ex); say(f"  {Y}: H = {int(q['half_life'])}, lambda = {float(q['prior']):g} (saved)"); continue
        ka = pd.read_csv(f"{out}/kappa_{Y}_0.csv", parse_dates=["date"]).set_index("date"); ka.index = days.get_indexer(ka.index)
        r = recover(F[Y]["t"], F[Y]["y"], *parts[Y], F[Y]["mu"], ka)
        if not np.isfinite(r[0][0]): say(f"  {Y}: cannot be recovered (trust was zero too often)"); continue
        ratio = r[1][0] / max(r[0][0], 1e-12)
        say(f"  {Y}: H = {r[0][1]}, lambda = {r[0][2]:g}; fit error {r[0][0]:.4f} on {r[0][3]} points; next best H = {r[1][1]}, lambda = {r[1][2]:g} with {r[1][0]:.4f} -> {'CLEAR' if ratio > 2 else 'NOT CLEAR, do not report'}")

    say("\nD. H1-H3 BY SEED: gain of EARN (x1e-4), t in brackets")
    for lab, fn, k in (("H1 vs price-only LSTM", "price", "price"), ("H2 vs fixed trust", "earn", "earn_fixed"), ("H3 vs no surprise", "earn_nosurprise", "earn_nosurprise")):
        G = {}
        for s in range(20):
            if all(os.path.exists(f"{out}/{q}_{Y}_{s}.npz") for Y in YEARS for q in {fn, "earn"}):
                G[s] = dm(cat(lambda Y: load(fn, Y, s)[k]), cat(lambda Y: load("earn", Y, s)["earn"]))
        say(f"  {lab}: " + "; ".join(f"seed {s}: {1e4 * g.mean():+.1f} ({nw_t(g):.2f})" for s, g in G.items()))
        if len(G) > 1: g = np.mean(list(G.values()), 0); say(f"      averaged over {len(G)} seeds: {1e4 * g.mean():+.1f} (t = {nw_t(g):.2f}, p = {pval(nw_t(g)):.3f})")

    say("\nE. MISSING PRICES"); has = np.isfinite(z["ohlcv"][..., 3]).any(0); H_ = set(names[has]); miss = [s for s in names if s not in H_]
    ren = [s for s in miss if RENAMES.get(s) in H_]
    say(f"  tickers {len(names)}, with prices {has.sum()}, without {len(miss)}"); say(f"  without prices, but the company has prices under a newer symbol: {len(ren)}: " + ", ".join(f"{s}->{RENAMES[s]}" for s in ren))
    if a.members:
        m = pd.read_csv(a.members); m["date"] = pd.to_datetime(m["date"]); m = m.sort_values("date"); nm = lambda s: str(s).strip().upper().replace("-", ".").replace("/", ".")
        sets = [set(map(nm, q.split(","))) for q in m.tickers]; md = m.date.values; cnt = {}; tot = 0; last = sets[np.searchsorted(md, np.datetime64("2023-12-31"), "right") - 1]
        fin = np.isfinite(z["ohlcv"][..., 3]); col = {s: i for i, s in enumerate(names)}
        for i in np.nonzero((yr >= 2015) & (yr <= 2023))[0]:
            for s in sets[np.searchsorted(md, days.values[i], "right") - 1]:
                tot += 1
                if s not in col or not fin[i, col[s]]: cnt[s] = cnt.get(s, 0) + 1
        c = pd.Series(cnt).sort_values(ascending=False); M = c.sum(); gone = c[[s not in last for s in c.index]]
        rr = c[c.index.isin(ren)].sum(); say(f"  missing member stock-days: {M:,} of {tot:,} ({100 * M / tot:.1f}%)")
        say(f"  of these: symbol no longer in the index at the end of 2023: {100 * gone.sum() / M:.1f}% (this includes renamed companies); known renames with prices under the new symbol: {100 * rr / M:.1f}%")
        say("  largest gaps (days): " + ", ".join(f"{s} {v}" for s, v in c.head(40).items()))
    open("earn_extra_results.txt", "w").write("\n".join(LINES) + "\n"); print("\nSaved: earn_extra_results.txt")


if __name__ == "__main__":
    main()
