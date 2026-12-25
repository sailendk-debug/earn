"""Real-market experiments for the EARN paper (Tables 6-8, hypotheses H1-H5).

Keep earn_model.py in the same folder. Steps, run in this order:
  python run_market.py prepare --news FILE [FILE ...] --prices FOLDER --members FILE --vix FILE
  python run_market.py embed
  python run_market.py train --pilot        # small trial first
  python run_market.py train                # full run; safe to stop and restart
  python run_market.py tables               # add --pilot for the trial's tables

--news     FNSPID news CSVs (columns Date, Article_title, Stock_symbol)
--prices   folder of one CSV per stock: date, open, high, low, close, adj close, volume
--members  "S&P 500 Historical Components.csv" (columns date, tickers)
--vix      CSV with columns date, close
"""
import argparse, glob, os, zlib
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from earn_model import EARN, TrackRecord, PriceEncoder, ChartEncoder, AUX, stage1_loss, stage2_parameters

W = "work"; L = 20; GAP = 20; KMAX = 16; YEARS = (2020, 2021, 2022, 2023)
dev = "cuda" if torch.cuda.is_available() else "cpu"
bce = F.binary_cross_entropy_with_logits
norm = lambda s: str(s).strip().upper().replace("-", ".").replace("/", ".")


# ------------------------------------------------------------------ 1. prepare
def prepare(a):
    os.makedirs(W, exist_ok=True)
    mem = pd.read_csv(a.members); mem["date"] = pd.to_datetime(mem["date"]); mem = mem.sort_values("date")
    m0 = mem[mem.date <= "2015-01-01"].tail(1); mem = pd.concat([m0, mem[(mem.date > "2015-01-01") & (mem.date <= "2023-12-31")]])
    sets = [set(map(norm, t.split(","))) for t in mem.tickers]; names = sorted(set().union(*sets))
    px = {}
    for f in glob.glob(os.path.join(a.prices, "**", "*.csv"), recursive=True):
        s = norm(os.path.splitext(os.path.basename(f))[0])
        if s not in names: continue
        d = pd.read_csv(f); d.columns = [c.strip().lower() for c in d.columns]
        d["date"] = pd.to_datetime(d["date"], errors="coerce", utc=True).dt.tz_localize(None).dt.normalize()
        d = d.dropna(subset=["date"]).drop_duplicates("date").set_index("date").sort_index().loc["2014-06-01":"2024-01-31"]
        if len(d): px[s] = d
    vix = pd.read_csv(a.vix); vix.columns = [c.strip().lower() for c in vix.columns]
    vix["date"] = pd.to_datetime(vix["date"], errors="coerce", utc=True).dt.tz_localize(None).dt.normalize()
    vix = vix.dropna(subset=["date"]).set_index("date")["close"].astype(float).sort_index()
    cnt = pd.concat([pd.Series(1, d.index) for d in px.values()], axis=1).sum(axis=1)
    days = cnt[cnt > .3 * cnt.max()].index; T, N = len(days), len(names)
    O = {k: np.full((T, N), np.nan, np.float32) for k in ("open", "high", "low", "close", "volume")}
    for j, s in enumerate(names):
        if s not in px: continue
        d = px[s].reindex(days); adj = (d["adj close"] / d["close"]).values
        for k in ("open", "high", "low", "close"): O[k][:, j] = d[k].values * adj
        O["volume"][:, j] = d["volume"].values
    member = np.zeros((T, N), bool); md = mem.date.values
    for t, day in enumerate(days):
        i = np.searchsorted(md, np.datetime64(day), "right") - 1
        if i >= 0: member[t] = [n in sets[i] for n in names]
    # features (all use data up to day t only)
    C = pd.DataFrame(O["close"]); lr = np.log(C / C.shift(1)); V = np.log(pd.DataFrame(O["volume"]).clip(lower=1))
    up = lr.clip(lower=0).rolling(14).mean(); dn = (-lr.clip(upper=0)).rolling(14).mean()
    ema = lambda x, n: x.ewm(span=n, min_periods=n, adjust=False).mean()
    macd = (ema(C, 12) - ema(C, 26)) / C; ma20, sd20 = C.rolling(20).mean(), C.rolling(20).std(); rv = lr.rolling(20).std() * 252 ** .5
    fs = [lr, np.log(C / C.shift(5)), np.log(C / C.shift(20)), up / (up + dn + 1e-12), macd, ema(macd, 9), (C - ma20 + 2 * sd20) / (4 * sd20 + 1e-12),
          C / C.rolling(5).mean() - 1, C / ma20 - 1, C / C.rolling(50).mean() - 1, rv, (V - V.rolling(20).mean()) / (V.rolling(20).std() + 1e-12)]
    X = np.stack([f.values for f in fs], -1).astype(np.float32); X[~np.isfinite(X)] = np.nan
    ret = np.log(C.shift(-1) / C).values.astype(np.float32)
    v = vix.reindex(days).ffill(); vv = np.stack([np.log(v), v.diff(5)], -1).astype(np.float32)
    ok = np.isfinite(X).all(-1); win = pd.DataFrame(ok.astype(float)).rolling(L).sum().values == L
    ohlcv = np.stack([O[k] for k in ("open", "high", "low", "close", "volume")], -1)
    okp = pd.DataFrame(np.isfinite(ohlcv).all(-1).astype(float)).rolling(L).sum().values == L
    valid = member & win & okp & np.isfinite(ret) & np.isfinite(vv).all(-1)[:, None] & (days.values >= np.datetime64("2015-01-01"))[:, None]
    rvr = rv.where(member).rank(axis=1, pct=True).fillna(.5).values.astype(np.float32)
    rev = -lr.values.astype(np.float32); trend = (C / ma20 - 1).values.astype(np.float32)
    np.savez(f"{W}/panel.npz", X=np.nan_to_num(X), ohlcv=ohlcv, ret=ret, valid=valid, vix=vv, rvr=rvr, rev=rev, trend=trend, days=days.values, names=np.array(names))
    y15 = days.values >= np.datetime64("2015-01-01"); y15 &= days.values <= np.datetime64("2023-12-31")
    cov = np.isfinite(O["close"])[y15][member[y15]].mean()
    print(f"stocks ever in index: {len(names)}; with prices: {len(px)}; index stock-days with a price: {cov:.1%}")
    if cov < .98: print("WARNING: missing prices are mostly removed companies. Report this as survivorship bias, or use CRSP.")
    # news: a headline may be used at the close of day t only if it was surely public by then
    close_utc = (pd.DatetimeIndex(days) + pd.Timedelta(hours=16)).tz_localize("America/New_York").tz_convert("UTC")
    col = {n: i for i, n in enumerate(names)}; out = []; n_all = n_date = 0
    for f in a.news:
        for ch in pd.read_csv(f, usecols=["Date", "Article_title", "Stock_symbol"], dtype=str, chunksize=500_000, on_bad_lines="skip"):
            ch["Stock_symbol"] = ch.Stock_symbol.map(norm); ch = ch[ch.Stock_symbol.isin(col)].dropna()
            ts = pd.to_datetime(ch.Date, errors="coerce", utc=True, format="mixed"); keep = ts.notna() & (ts >= "2014-12-01") & (ts < "2024-01-01")
            ch, ts = ch[keep], ts[keep]
            if not len(ch): continue
            donly = (ts == ts.dt.normalize()).values; n_all += len(ch); n_date += donly.sum()
            # date-only records (00:00:00) hide the hour, so they count as public only at the END of that date
            eff = ts.where(~donly, ts + pd.Timedelta(hours=28, minutes=59))
            t = np.searchsorted(close_utc.asi8 if close_utc.unit == "ns" else close_utc.as_unit("ns").asi8, pd.DatetimeIndex(eff).as_unit("ns").asi8, "left")
            out.append(pd.DataFrame(dict(t=t, n=ch.Stock_symbol.map(col).values, ts=eff.values, title=ch.Article_title.str.strip().values)))
    h = pd.concat(out); h = h[h.t < T].drop_duplicates(["t", "n", "title"]).sort_values(["t", "n", "ts"])
    h = h.groupby(["t", "n"]).tail(KMAX); h = h[valid[h.t.values, h.n.values]]
    h[["t", "n", "title"]].to_pickle(f"{W}/news.pkl")
    print(f"headlines read: {n_all:,}; without a time of day: {n_date/max(n_all,1):.1%} (moved to the next close); kept: {len(h):,}")
    print(f"valid stock-days: {valid.sum():,}; with news: {h.groupby(['t','n']).ngroups/valid.sum():.1%}")


# -------------------------------------------------------------------- 2. embed
def embed(a):
    h = pd.read_pickle(f"{W}/news.pkl").reset_index(drop=True); u, inv = np.unique(h.title.values.astype(str), return_inverse=True)
    E = np.zeros((len(u), 768), np.float32); S = np.zeros(len(u), np.float32)
    if a.fake:                                  # software test only: random vectors, NOT FinBERT
        for i, t in enumerate(u): E[i] = np.random.default_rng(zlib.crc32(t.encode())).normal(size=768)
        S = np.tanh(E[:, 0])
    else:
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        tk = AutoTokenizer.from_pretrained("ProsusAI/finbert"); m = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert").to(dev).eval()
        lab = {v.lower(): k for k, v in m.config.id2label.items()}; order = np.argsort([len(t) for t in u])
        with torch.no_grad():
            for b in range(0, len(u), 256):
                ix = order[b:b + 256]; z = tk([u[i] for i in ix], padding=True, truncation=True, max_length=64, return_tensors="pt").to(dev)
                o = m(**z, output_hidden_states=True); p = o.logits.softmax(-1)
                E[ix] = o.hidden_states[-1][:, 0].float().cpu(); S[ix] = (p[:, lab["positive"]] - p[:, lab["negative"]]).float().cpu()
                if b // 256 % 200 == 0: print(f"{b:,}/{len(u):,}", flush=True)
    k = pd.DataFrame(dict(t=h.t, n=h.n, i=inv)); g = k.groupby(["t", "n"]).ngroup().values; G = g.max() + 1
    c = np.bincount(g, minlength=G); D = np.zeros((G, 768), np.float32); np.add.at(D, g, E[inv]); D /= c[:, None]
    s = np.bincount(g, S[inv], G) / c; key = k.groupby(["t", "n"]).size().reset_index()[["t", "n"]].values
    np.savez(f"{W}/text.npz", emb=D.astype(np.float16), key=key, count=c, sent=s.astype(np.float32)); print("stock-days with news:", G)


# --------------------------------------------------------------------- 3. data
class Data:
    def __init__(s, pilot):
        z = np.load(f"{W}/panel.npz"); q = np.load(f"{W}/text.npz"); s.days = pd.DatetimeIndex(z["days"]); s.valid = z["valid"].copy(); T, N = s.valid.shape
        s.names = z["names"]
        if pilot:
            top = np.argsort(-np.bincount(q["key"][:, 1], q["count"], N))[:50]; k = np.zeros(N, bool); k[top] = True; s.valid &= k
        s.ret = z["ret"]; s.y = (s.ret > 0).astype(np.float32); s.Xraw = z["X"]; t, n = q["key"].T
        K = np.zeros((T, N), np.float32); K[t, n] = q["count"]; s.mu = (K > 0).astype(np.float32)
        s.row = np.zeros((T, N), np.int64); s.row[t, n] = np.arange(len(t)) + 1
        s.emb = torch.tensor(np.concatenate([np.zeros((1, 768), np.float16), q["emb"]]), device=dev)
        # context: 0-2 volatility, 3-4 information arrival, 5-7 signal reliability (days up to t-1)
        ab = np.log1p(K) - pd.DataFrame(np.log1p(K)).shift(1).rolling(60, min_periods=1).mean().fillna(0).values
        nov = np.zeros((T, N), np.float32); em = q["emb"].astype(np.float32); hist = {}
        for r, (tt, nn_) in enumerate(q["key"]):
            past = [x for x in hist.get(nn_, []) if x[0] >= tt - 20]
            nov[tt, nn_] = 1 if not past else 1 - max(np.dot(em[r], em[x[1]]) / (np.linalg.norm(em[r]) * np.linalg.norm(em[x[1]]) + 1e-9) for x in past)
            hist[nn_] = past + [(tt, r)]
        se = np.full((T, N), np.nan, np.float32); se[t, n] = q["sent"]; rel = []
        for sig in (z["rev"], se, z["trend"]):
            a = pd.DataFrame(np.where(s.valid, sig, np.nan)); b = pd.DataFrame(np.where(s.valid & np.isfinite(sig), s.ret, np.nan))
            ic = a.rank(axis=1).corrwith(b.rank(axis=1), axis=1); rel.append(ic.shift(1).rolling(20, min_periods=5).mean().fillna(0).values)
        bc = lambda v: np.repeat(np.asarray(v, np.float32)[:, None], N, 1)
        s.ctxraw = np.nan_to_num(np.stack([bc(z["vix"][:, 0]), bc(z["vix"][:, 1]), z["rvr"], ab, nov] + [bc(r) for r in rel], -1)).astype(np.float32)
        s.o = torch.tensor(np.nan_to_num(z["ohlcv"]), device=dev); s.T, s.N = T, N; s.sent = np.nan_to_num(se)
        for k in ("y", "mu", "row"): setattr(s, "g" + k, torch.tensor(getattr(s, k), device=dev))

    def fold(s, Y):
        yr = s.days.year.values; d = np.arange(s.T)
        tr = d[(yr >= 2015) & (yr <= Y - 2)][:-GAP]; va = d[yr == Y - 1][:-GAP]; te = d[yr == Y]
        m = s.valid.copy(); m[tr[-1] + 1:] = False; m[:tr[0]] = False
        std = lambda A: torch.tensor(np.clip((A - A[m].mean(0)) / (A[m].std(0) + 1e-8), -5, 5), device=dev)
        s.X = std(s.Xraw); s.ctx = std(s.ctxraw); return tr, va, te

    def idx(s, days): t, n = np.nonzero(s.valid[days]); return torch.tensor(np.stack([days[t], n], 1), device=dev)

    def chart(s, t, n):                         # 64x60 image: OHLC bars, 20-day average, volume in lower fifth
        w = t[:, None] + torch.arange(-L + 1, 1, device=dev); q = s.o[w, n[:, None]]; o, h, l, c, v = q.unbind(-1)
        ma = torch.stack([s.o[(w - k).clamp(min=0), n[:, None], 3] for k in range(20)], 0); have = ma > 0
        ma = (ma * have).sum(0) / have.sum(0).clamp(min=1)
        lo, hi = l.amin(1, True), h.amax(1, True); r = lambda p: ((hi - p) / (hi - lo + 1e-9) * 50).round().clamp(0, 50)[:, None]
        g = torch.arange(64, device=dev)[None, :, None]; im = torch.zeros(len(t), 64, L, 3, device=dev)
        im[..., 0] = (g == r(o)).float(); im[..., 1] = ((g >= r(h)) & (g <= r(l))).float(); im[..., 2] = (g == r(c)).float()
        im = torch.maximum(im, (g == r(ma)).float()[..., None])
        im[..., 1] = torch.maximum(im[..., 1], (g >= 64 - (v / (v.amax(1, True) + 1e-9) * 12).round()[:, None]).float())
        return im.reshape(len(t), 1, 64, 60)

    def batch(s, ix):
        t, n = ix.unbind(1); w = t[:, None] + torch.arange(-L + 1, 1, device=dev)
        return dict(price=s.X[w, n[:, None]], text=s.emb[s.grow[t, n]].float(), chart=s.chart(t, n), mu=s.gmu[t, n], ctx=s.ctx[t, n], y=s.gy[t, n])


# ------------------------------------------------------------------- 4. models
class Fusion(nn.Module):
    """Baselines. All use the same encoders as EARN."""
    def __init__(s, kind, nf, d=128, p=.2):
        super().__init__(); s.kind = kind; head = lambda k: nn.Sequential(nn.Linear(k, 64), nn.GELU(), nn.Dropout(p), nn.Linear(64, 1))
        s.price = PriceEncoder(nf, d, p=p)
        if kind == "price": s.h = head(d); return
        s.text = nn.Sequential(nn.Linear(768, d), nn.LayerNorm(d)); s.chart = ChartEncoder(d)
        if kind == "experts": s.h = nn.ModuleList([head(d) for _ in range(3)]); return
        s.h = head({"early": 3 * d + 1, "early_vol": 3 * d + 4}.get(kind, d))
        if kind == "static": s.w = nn.Parameter(torch.zeros(3))
        if kind == "volgate": s.g = nn.Linear(3, 3)
        if kind == "aaf": s.u = nn.Sequential(nn.Linear(8, 16), nn.Tanh()); s.g = nn.Sequential(nn.Linear(3 * d + 19, 64), nn.Tanh(), nn.Linear(64, 3))
        if kind == "gnef": s.none = nn.Parameter(torch.zeros(d)); s.g = nn.Sequential(nn.Linear(3 * d + 1, 64), nn.GELU(), nn.Linear(64, 1))
        if kind == "gsfuse": s.g = nn.Sequential(nn.Linear(3 * d + 1, 64), nn.GELU(), nn.Linear(64, 2))

    def forward(s, b):
        hn = s.price(b["price"]); k = s.kind
        if k == "price": return s.h(hn)[:, 0], 0.
        mu = b["mu"][:, None]; ht = s.text(b["text"]) * mu; hv = s.chart(b["chart"]); H = torch.stack([hn, ht, hv], 1); cat = torch.cat([hn, ht, hv, mu], 1)
        if k == "experts":
            z = torch.stack([s.h[i](H[:, i])[:, 0] for i in range(3)], 1); return z, 0.
        if k == "early": return s.h(cat)[:, 0], 0.
        if k == "early_vol": return s.h(torch.cat([cat, b["ctx"][:, :3]], 1))[:, 0], 0.
        if k == "gnef":
            ht = ht + (1 - mu) * s.none; g = torch.sigmoid(s.g(torch.cat([hn, ht, hv, mu], 1))); return s.h(hn + (1 - g) * hv + g * ht)[:, 0], 0.
        if k == "gsfuse":                       # gate trained towards each source's loss reduction
            g = torch.sigmoid(s.g(cat)) * torch.cat([mu, torch.ones_like(mu)], 1); full = s.h(hn + g[:, :1] * ht + g[:, 1:] * hv)[:, 0]; base = s.h(hn)[:, 0]
            if not s.training: return full, 0.
            with torch.no_grad():
                l0 = bce(base, b["y"], reduction="none"); D = torch.stack([l0 - bce(s.h(hn + x)[:, 0], b["y"], reduction="none") for x in (ht, hv)], 1)
                r = torch.sigmoid((D / D.abs().mean(0).clamp(min=1e-6)).clamp(-6, 6))
            m = torch.cat([mu, torch.ones_like(mu)], 1); return full, bce(base, b["y"]) + .1 * ((g - r) ** 2 * m).sum() / m.sum()
        m = torch.cat([torch.ones_like(mu), mu, torch.ones_like(mu)], 1)
        sc = {"static": lambda: s.w.expand(len(hn), 3), "volgate": lambda: s.g(b["ctx"][:, :3]), "aaf": lambda: s.g(torch.cat([hn, ht, hv, m, s.u(b["ctx"])], 1))}[k]()
        a = sc.masked_fill(m == 0, -1e9).softmax(1); return s.h((a[..., None] * H).sum(1))[:, 0], 0.

    def loss(s, b):
        z, extra = s(b)
        if s.kind != "experts": return bce(z, b["y"]) + extra
        l = bce(z, b["y"][:, None].expand_as(z), reduction="none"); return l[:, 0].mean() + (l[:, 1] * b["mu"]).sum() / b["mu"].sum().clamp(min=1) + l[:, 2].mean()


def earn_call(m, b, rec): return m(b["price"], b["text"], b["chart"], b["mu"], b["ctx"][:, :3], rec)


def fit(m, loss, D, tr, va, C, seed):
    g = torch.Generator(device=dev).manual_seed(seed); opt = torch.optim.AdamW(m.parameters(), C["lr"], weight_decay=1e-4); I, J = D.idx(tr), D.idx(va)
    best, state, bad = 1e9, None, 0
    for ep in range(C["epochs"]):
        m.train()
        for ix in I[torch.randperm(len(I), device=dev, generator=g)].split(C["bs"]):
            if len(ix) < 8: continue
            opt.zero_grad(); loss(m, D.batch(ix)).backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step()
        m.eval()
        with torch.no_grad(): v = sum(loss(m, D.batch(ix)).item() * len(ix) for ix in J.split(4096)) / len(J)
        if v < best - 1e-5: best, bad, state = v, 0, {k: x.detach().clone() for k, x in m.state_dict().items()}
        else: bad += 1
        if bad >= C["patience"]: break
    m.load_state_dict(state); return m.eval()


@torch.no_grad()
def predict(f, D, days): I = D.idx(days); return I.cpu().numpy(), torch.cat([f(D.batch(ix)) for ix in I.split(4096)])


def experts(D, m, va, te):
    """Exponential weighting of the three single-source forecasts; a source without data sits out."""
    ds = np.arange(va[0], te[-1] + 1); I, z = predict(lambda b: m(b)[0], D, ds); z = z.cpu(); t = I[:, 0]; y = torch.tensor(D.y[I[:, 0], I[:, 1]]); mu = torch.tensor(D.mu[I[:, 0], I[:, 1]])
    A = torch.stack([torch.ones_like(mu), mu, torch.ones_like(mu)], 1); p = z.sigmoid().clamp(1e-6, 1 - 1e-6); ls = bce(z, y[:, None].expand_as(z), reduction="none"); best = None
    by = [np.nonzero(t == d)[0] for d in ds]
    for eta in (1., 5., 20., 100.):
        for hl in (20, 80, 1e9):
            cum = torch.zeros(3); q = torch.zeros(len(t)); g = .5 ** (1 / hl)
            for r in by:
                if not len(r): continue
                w = (-eta * cum).expand(len(r), 3).masked_fill(A[r] == 0, -1e30).softmax(1); q[r] = (w * p[r]).sum(1).clamp(1e-6, 1 - 1e-6)
                mixl = (w * ls[r]).sum(1, True); cum = g * cum + ((ls[r] - mixl) * A[r]).sum(0) / A[r].sum(0).clamp(min=1)
            v = F.binary_cross_entropy(q[t <= va[-1]], y[t <= va[-1]]).item()
            if best is None or v < best[0]: best = (v, q.clone())
    k = t >= te[0]; return I[k], best[1][k].numpy()


def earn_run(D, tr, va, te, C, seed, nosup=False, extra=None):
    """Stage 1, then the record and trust. Returns predictions for EARN and its no-retraining ablations."""
    m = EARN(D.X.shape[-1]).to(dev)
    if nosup:
        for q in m.expect.parameters(): nn.init.zeros_(q)
    one = lambda b: torch.ones(len(b["y"]), 2, device=dev); es = min(126, len(tr) // 4)
    fit(m, lambda m, b: stage1_loss(earn_call(m, b, one(b)), b["y"], lam=0. if nosup else .1), D, tr[:-es], tr[-es:], C, seed)
    ds = np.arange(va[0], te[-1] + 1); f = lambda b: (lambda o: torch.stack([o["base"], o["delta"]["text"], o["delta"]["chart"], o["size"]["text"], o["size"]["chart"]], 1))(earn_call(m, b, one(b)))
    I, z = predict(f, D, ds); z = z.cpu(); t, n = I.T; base = z[:, 0]; d = z[:, 1:3]; size = z[:, 3:]; y = torch.tensor(D.y[t, n]); mu = torch.tensor(np.stack([D.mu[t, n], np.ones(len(t), np.float32)], 1))
    ctx = D.ctx[torch.tensor(t, device=dev), torch.tensor(n, device=dev), :3].cpu(); by = [np.nonzero(t == q)[0] for q in ds]; V = torch.tensor(t <= va[-1]); te_ = t >= te[0]

    def track(hl, pr, shrink=50., lo=0., joint=False):       # read BEFORE update: day t uses outcomes of forecasts made up to t-1
        R = TrackRecord(D.N, hl, pr, shrink, joint=joint); out = torch.ones(len(t), 2)
        for r in by:
            if not len(r): continue
            ii = torch.tensor(n[r]); out[r] = R.read(ii) if lo == 0 else read_signed(R, ii)
            R.update(ii, base[r], {"text": d[r, 0], "chart": d[r, 1]}, {"text": mu[r, 0], "chart": mu[r, 1]}, y[r])
        return out

    def read_signed(R, ii):
        mk = (R.prior + R.s.sum(0)) / (R.prior + R.f.sum(0)); return ((R.k * mk + R.s[ii]) / (R.k + R.f[ii])).clamp(-R.kmax, R.kmax)
    score = lambda K: bce((base + (K * mu * d).sum(1))[V], y[V]).item()

    def finish(K, mod=True, use=(1., 1.)):
        c = torch.zeros(2, requires_grad=True); w = torch.zeros(2, 3, requires_grad=True); u = torch.tensor(use)
        g = lambda: base + (K * mu * d * u * 2 * torch.sigmoid(size * c + ctx @ w.T)).sum(1)
        if mod:
            op = torch.optim.Adam([c, w], .02)
            for _ in range(200): op.zero_grad(); (bce(g()[V], y[V]) + 1e-3 * ((c ** 2).sum() + (w ** 2).sum())).backward(); op.step()
        with torch.no_grad(): return g().sigmoid().numpy()[te_]
    grid = [(h, p) for h in (5, 10, 20, 40, 80) for p in (5., 20., 80.)]; pick = lambda **k: min((track(h, p, **k) for h, p in grid), key=score); K = pick()
    if extra is not None:                       # saved for later analysis; changes no result
        h_, p_ = min(grid, key=lambda g: score(track(*g)))
        np.savez(extra + ".npz", anchor=base.sigmoid().numpy()[te_], delta=d.numpy()[te_], kappa=K.numpy()[te_], half_life=h_, prior=p_)
        print(f"    selected half-life {h_}, prior {p_}", flush=True)
    if nosup: return I[te_], {"earn_nosurprise": finish(K)}, None
    omega = min((pick(shrink=w) for w in (.5, 2., 10., 50.)), key=score)    # ablation: stock-level prior also chosen in Stage 2
    P = {"earn": finish(K), "earn_omega": finish(omega), "earn_joint": finish(pick(joint=True)), "earn_fixed": finish(torch.ones_like(K)), "earn_market": finish(pick(shrink=1e9)), "earn_nomod": finish(K, False),
         "earn_signed": finish(pick(lo=-1)), "earn_news": finish(K, use=(1., 0.)), "earn_chart": finish(K, use=(0., 1.))}
    chk = []                                    # Stage 2 check from Section 5.3
    for j, s_ in enumerate(AUX):
        gn = (bce(base, y, reduction="none") - bce(base + d[:, j], y, reduction="none")).numpy(); r = V.numpy() & (mu[:, j].numpy() > 0)
        q = pd.Series(gn[r]).groupby(t[r]).mean(); chk.append((s_, q.mean(), q.mean() / (q.std() / len(q) ** .5)))
    ka = pd.DataFrame(dict(date=D.days[t], news=np.where(mu[:, 0] > 0, K[:, 0], np.nan), chart=K[:, 1])).groupby("date").mean()
    return I[te_], P, (chk, ka)


def train(a):
    D = Data(a.pilot); out = f"{W}/{'pilot' if a.pilot else 'full'}"; os.makedirs(out, exist_ok=True)
    C = dict(lr=a.lr, bs=a.bs, epochs=3 if a.pilot else a.epochs, patience=5); years = (2023,) if a.pilot else YEARS; seeds = 1 if a.pilot else a.seeds
    for Y in years:
        tr, va, te = D.fold(Y); J = D.idx(te).cpu().numpy(); print(f"test {Y}: train {len(D.idx(tr)):,}, validation {len(D.idx(va)):,}, test {len(J):,} stock-days", flush=True)
        for sd in range(seeds):
            def job(name, fn):
                f = f"{out}/{name}_{Y}_{sd}.npz"
                if a.only and name not in a.only: return
                if os.path.exists(f): return
                torch.manual_seed(1000 * sd + Y); I, P = fn(); assert (I == J).all()
                np.savez(f + ".tmp.npz", **P); os.replace(f + ".tmp.npz", f); print(f"  seed {sd} {name}: " + ", ".join(f"{k} {((p > .5) == D.y[I[:, 0], I[:, 1]]).mean():.2%}" for k, p in P.items()), flush=True)
            def fus(k):
                m = fit(Fusion(k, D.X.shape[-1]).to(dev), lambda m, b: m.loss(b), D, tr, va, C, sd)
                if k == "experts": I, p = experts(D, m, va, te); return I, {k: p}
                I, z = predict(lambda b: m(b)[0], D, te); return I, {k: z.sigmoid().cpu().numpy()}
            def xgb():
                from xgboost import XGBClassifier
                A = lambda I: D.X[I[:, 0], I[:, 1]].cpu().numpy(); yy = lambda I: D.gy[I[:, 0], I[:, 1]].cpu().numpy(); i, v, e = D.idx(tr), D.idx(va), D.idx(te)
                m = XGBClassifier(n_estimators=1000, max_depth=4, learning_rate=.03, subsample=.7, colsample_bytree=.7, early_stopping_rounds=50, eval_metric="logloss", random_state=sd)
                m.fit(A(i), yy(i), eval_set=[(A(v), yy(v))], verbose=False); return J, {"xgb": m.predict_proba(A(e))[:, 1]}
            def maj(): i = D.idx(tr); return J, {"majority": np.full(len(J), D.gy[i[:, 0], i[:, 1]].mean().item(), np.float32)}
            def ern():
                I, P, (chk, ka) = earn_run(D, tr, va, te, C, sd, extra=f"{out}/extra_{Y}_{sd}"); ka.to_csv(f"{out}/kappa_{Y}_{sd}.csv")
                pd.DataFrame(chk, columns=["source", "mean_gain", "t"]).assign(year=Y, seed=sd).to_csv(f"{out}/check_{Y}_{sd}.csv", index=False); return I, P
            job("majority", maj); job("xgb", xgb)
            for k in ("price", "early", "early_vol", "static", "volgate", "aaf", "gnef", "gsfuse", "experts"): job(k, lambda k=k: fus(k))
            job("earn", ern); job("earn_nosurprise", lambda: earn_run(D, tr, va, te, C, sd, nosup=True, extra=f"{out}/extra_nosurprise_{Y}_{sd}")[:2])


# ------------------------------------------------------------------- 5. tables
NAME = dict(majority="Majority class", xgb="XGBoost", price="Price-only LSTM", early="Early fusion", early_vol="Early fusion + volatility", static="Static weights", volgate="Volatility-gated fusion",
            aaf="AAF", gnef="GNEF-style", gsfuse="GS-FUSE-style", experts="Online expert weighting", earn="EARN")
ABL = dict(earn="EARN (full)", earn_fixed="Fixed trust (kappa=1)", earn_nosurprise="No surprise step", earn_market="Market-wide trust only", earn_omega="Stock-level prior searched", earn_joint="Joint trust for news and charts", earn_nomod="No adjustment for conditions",
           earn_signed="Trust may be negative", earn_news="News only", earn_chart="Charts only")


def nw_t(x, lag=5):
    x = np.asarray(x); e = x - x.mean(); v = e @ e / len(x)
    for k in range(1, lag + 1): v += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / len(x)
    return x.mean() / (max(v, 1e-30) / len(x)) ** .5


def tables(a):
    from scipy.stats import norm as N01
    from sklearn.metrics import roc_auc_score, matthews_corrcoef, balanced_accuracy_score
    D = Data(a.pilot); out = f"{W}/{'pilot' if a.pilot else 'full'}"; P = {}; years = (2023,) if a.pilot else YEARS; seeds = 1 if a.pilot else a.seeds
    J = []; miss = []
    for Y in years: J.append(D.idx(D.fold(Y)[2]).cpu().numpy())
    n_f = [len(j) for j in J]; J = np.concatenate(J); y = D.y[J[:, 0], J[:, 1]]; r = D.ret[J[:, 0], J[:, 1]]; news = D.mu[J[:, 0], J[:, 1]] > 0
    for sd in range(seeds):
        for f in ("majority", "xgb", "price", "early", "early_vol", "static", "volgate", "aaf", "gnef", "gsfuse", "experts", "earn", "earn_nosurprise"):
            fs = [f"{out}/{f}_{Y}_{sd}.npz" for Y in years]
            if not all(map(os.path.exists, fs)): miss.append((f, sd)); continue
            z = [np.load(q) for q in fs]
            for k in z[0].files: P.setdefault(k, []).append(np.concatenate([q[k] for q in z]).astype(np.float64).clip(1e-6, 1 - 1e-6))
    if miss: print("NOT FINISHED, tables are incomplete:", miss)
    ll = lambda p: -(y * np.log(p) + (1 - y) * np.log(1 - p))
    def row(p, sub=slice(None)): return [100 * ((p > .5) == y).mean(), 100 * balanced_accuracy_score(y, p > .5), roc_auc_score(y, p), matthews_corrcoef(y, p > .5), ll(p).mean(), 100 * ((p > .5) == y)[news].mean()]
    cols = ["Acc (%)", "Bal acc (%)", "AUC", "MCC", "Log loss", "Acc news days (%)"]; dec = [2, 2, 4, 4, 5, 2]
    def tab(names, f):
        R = {}
        for k, n in names.items():
            if k in P: q = np.array([row(p) for p in P[k]]); sd = q.std(0, ddof=1) if len(q) > 1 else q[0] * np.nan; R[n] = [f"{m:.{c}f}" + (f" ± {s:.{c}f}" if len(q) > 1 else "") for m, s, c in zip(q.mean(0), sd, dec)]
        t = pd.DataFrame(R, index=cols).T; t.to_csv(f"{out}/{f}.csv"); print(f"\n{f}\n", t.to_string())
    tab(NAME, "table6_performance"); tab(ABL, "table7_ablations")
    M = {k: np.mean(v, 0) for k, v in P.items()}
    if "earn" not in M: return
    dd = lambda k: pd.Series(ll(M[k]) - ll(M["earn"])).groupby(J[:, 0]).mean().values
    T = [(n, dd(k).mean(), nw_t(dd(k))) for k, n in {**NAME, **ABL}.items() if k in M and k != "earn"]; q = pd.DataFrame(T, columns=["EARN vs", "log-loss gain of EARN", "DM t"]); q["p"] = 2 * N01.sf(q["DM t"].abs())
    b = q["EARN vs"].isin(NAME.values()); o = q[b].sort_values("p"); h = np.minimum(1, np.maximum.accumulate(o.p.values * np.arange(len(o), 0, -1))); q.loc[o.index, "p (Holm, baselines)"] = h
    H = {"H1": NAME["price"], "H2": ABL["earn_fixed"], "H3": ABL["earn_nosurprise"], "H4": NAME["aaf"], "H5": NAME["experts"]}    # Table 3
    hy = pd.DataFrame([(k, *q.loc[q["EARN vs"] == n].iloc[0][["EARN vs", "log-loss gain of EARN", "DM t", "p"]]) for k, n in H.items() if (q["EARN vs"] == n).any()], columns=["Hypothesis", "EARN vs", "log-loss gain of EARN", "DM t", "p"])
    if len(hy) == 5:
        o = hy.sort_values("p"); hy.loc[o.index, "p (Holm, H1-H5)"] = np.minimum(1, np.maximum.accumulate(o.p.values * np.arange(5, 0, -1)))
        hy["Supported"] = np.where((hy["DM t"] > 0) & (hy["p (Holm, H1-H5)"] < .05), "yes", "no")
        hy.to_csv(f"{out}/table3_hypotheses.csv", index=False); print("\nHypotheses H1-H5\n", hy.to_string(index=False))
    q.to_csv(f"{out}/tests.csv", index=False); print("\nDiebold-Mariano tests (positive = EARN better)\n", q.to_string(index=False))
    # daily decile portfolio, simple returns, 10 bp one-way cost on turnover; drift between days is ignored
    R = {}; days = np.unique(J[:, 0]); simple = np.expm1(r)
    for k in ("price", "aaf", "experts", "earn"):
        if k not in M: continue
        prev = np.zeros(D.N); g = []; c = []
        for d in days:
            i = np.nonzero(J[:, 0] == d)[0]; m = max(1, len(i) // 10); s = i[np.argsort(M[k][i], kind="stable")]; w = np.zeros(D.N); w[J[s[-m:], 1]] = 1 / m; w[J[s[:m], 1]] -= 1 / m
            g.append((w[J[i, 1]] * simple[i]).sum()); c.append(np.abs(w - prev).sum() * .001); prev = w
        g, x = np.array(g), np.array(g) - np.array(c); W_ = np.cumprod(1 + x); R[NAME[k]] = [252e2 * g.mean(), 252e2 * x.mean(), 252 ** .5 * x.mean() / x.std(ddof=1), 100 * (1 - W_ / np.maximum.accumulate(np.r_[1, W_])[1:]).max()]
    t = pd.DataFrame(R, index=["Gross return (%)", "Net return (%)", "Net Sharpe", "Max drawdown (%)"]).T.round(2); t.to_csv(f"{out}/table8_portfolio.csv"); print("\ntable8_portfolio (S&P 500 row: add from an index source)\n", t.to_string())
    ck = [pd.read_csv(f) for f in sorted(glob.glob(f"{out}/check_*.csv"))]
    if ck: print("\nStage 2 check (t below about -2: that source is harmful, see Section 5.3)\n", pd.concat(ck).to_string(index=False))
    if max(100 * ((M[k] > .5) == y).mean() for k in M) > 57: print("\nWARNING: accuracy above 57% is suspicious for this task. Look for data leakage before believing it.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(); s = p.add_subparsers(dest="cmd", required=True)
    q = s.add_parser("prepare"); q.add_argument("--news", nargs="+", required=True); [q.add_argument(f"--{x}", required=True) for x in ("prices", "members", "vix")]
    q = s.add_parser("embed"); q.add_argument("--fake", action="store_true", help="software test only")
    for c in ("train", "tables"):
        q = s.add_parser(c); q.add_argument("--pilot", action="store_true"); q.add_argument("--seeds", type=int, default=5)
        if c == "train": q.add_argument("--lr", type=float, default=3e-4); q.add_argument("--bs", type=int, default=512); q.add_argument("--epochs", type=int, default=30); q.add_argument("--only", nargs="+", help="train only these jobs, e.g. price earn earn_nosurprise")
    a = p.parse_args(); globals()[a.cmd](a)
