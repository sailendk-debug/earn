"""Data checks to run before training EARN. Reads files only; changes nothing.

python check_data.py --prices PRICE_FOLDER --members MEMBERS.csv [--news NEWS.csv]
Writes missing_tickers.csv (and news_by_year.csv with --news) in the current folder.
"""
import argparse, os, re
import pandas as pd

START, END = pd.Timestamp("2015-01-01"), pd.Timestamp("2023-12-31")
# Same company, new symbol. Verify each one before mapping it.
RENAMES = {"FB": "META", "ANTM": "ELV", "BBT": "TFC", "WLTW": "WTW", "RE": "EG",
           "PKI": "RVTY", "FISV": "FI", "ABC": "COR", "BLL": "BALL", "CTL": "LUMN",
           "SYMC": "GEN", "NLOK": "GEN", "LB": "BBWI", "COG": "CTRA", "KORS": "CPRI",
           "COH": "TPR", "HRS": "LHX", "TMK": "GL", "JEC": "J", "PCLN": "BKNG",
           "UTX": "RTX", "HCN": "WELL", "HCP": "DOC", "PEAK": "DOC", "CBS": "PARA",
           "VIAC": "PARA", "DISCA": "WBD", "ADS": "BFH", "FBHS": "FBIN", "GPS": "GAP"}


def norm(s):
    s = re.sub(r"-\d{6}$", "", str(s).strip().upper())   # drop a removal-date suffix
    return s.replace(".", "-").replace("/", "-")


def pick(cols, *names):
    low = {c.lower().strip(): c for c in cols}
    for n in names:
        if n in low:
            return low[n]
    raise SystemExit(f"None of {names} found. Columns are: {list(cols)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prices", required=True); ap.add_argument("--members", required=True)
    ap.add_argument("--news", help="optional: also count headlines by year (slow)")
    a = ap.parse_args()

    m = pd.read_csv(a.members)
    dc, tc = pick(m.columns, "date"), pick(m.columns, "tickers", "ticker", "symbols")
    m[dc] = pd.to_datetime(m[dc])
    m = m.sort_values(dc).reset_index(drop=True)
    m["end"] = m[dc].shift(-1).fillna(END + pd.Timedelta(days=1))
    days = {}
    for d0, d1, ts in zip(m[dc], m["end"], m[tc]):
        k = (min(d1, END + pd.Timedelta(days=1)) - max(d0, START)).days
        if k > 0:
            for t in {norm(x) for x in str(ts).split(",")}:
                days[t] = days.get(t, 0) + k
    have = {norm(os.path.splitext(f)[0]) for _, _, fs in os.walk(a.prices)
            for f in fs if f.lower().endswith(".csv")}
    if not have:
        raise SystemExit(f"No .csv price files found under {a.prices}")
    miss = sorted((t for t in days if t not in have), key=lambda t: -days[t])
    out = pd.DataFrame({"ticker": miss, "calendar_days_in_index": [days[t] for t in miss],
                        "possible_new_symbol": [RENAMES.get(t, "") for t in miss]})
    out["new_symbol_has_prices"] = [RENAMES.get(t) in have for t in miss]
    out.to_csv("missing_tickers.csv", index=False)
    print(f"index members {len(days)}; without a price file {len(miss)}; "
          f"possibly recoverable renames {int(out.new_symbol_has_prices.sum())}")
    print(out.head(30).to_string(index=False))

    if not a.news:
        return
    cols = pd.read_csv(a.news, nrows=0).columns
    nd, ns = pick(cols, "date"), pick(cols, "stock_symbol", "symbol", "ticker", "stock")
    n, tick = {}, {}
    for c in pd.read_csv(a.news, usecols=[nd, ns], dtype=str, chunksize=500_000):
        y = pd.to_numeric(c[nd].str[:4], errors="coerce")
        s = c[ns].map(norm, na_action="ignore")
        ok = y.between(START.year, END.year) & s.isin(days)
        for yr, g in s[ok].groupby(y[ok].astype(int)):
            n[yr] = n.get(yr, 0) + len(g)
            tick.setdefault(yr, set()).update(g.unique())
    yrs = range(START.year, END.year + 1)
    t = pd.DataFrame({"year": yrs, "headlines": [n.get(y, 0) for y in yrs],
                      "tickers_with_news": [len(tick.get(y, ())) for y in yrs]})
    t.to_csv("news_by_year.csv", index=False)
    print("\nHeadlines for companies that were ever index members, by headline year")
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
