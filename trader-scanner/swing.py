#!/usr/bin/env python3
"""Swing-trade alerts: pullbacks in uptrends, gated by a per-ticker 5-year backtest,
delivered to Telegram. Python standard library only.

    python3 swing.py --dry-run                 # full scan, print the messages
    python3 swing.py                           # full scan, send to Telegram
    python3 swing.py --dry-run --symbols AAPL,MSFT,NVDA

Paths are relative to the working directory: trader/config.json (budget,
max_loss_per_trade_usd), .env (Telegram), trader/cache/swing/ (bars on disk).
swing.example.plist runs it from launchd at 07:00, Tuesday to Saturday.

Reuses scan.py next to this file (imported without writing bytecode): the
Nasdaq Trader universe builder, Yahoo fetching and parsing
(query2 -> query1 fallback, 429 back-off), the NYSE holiday calendar and the
New York clock.

Universe   US-listed common stocks: scan.py's universe minus ADRs / depositary
           shares and partnership units.
Filters    close >= 10, 20-day average dollar volume >= 30M, ATR(14)/close <= 3%,
           close > SMA200, SMA50 > SMA200.
Setup      close < SMA10 and RSI(3) < 20 (Wilder).
Plan       reference entry = last close (execution at the next open);
           stop = entry - 2 ATR (rounded down to the cent); target = entry + 1.5 ATR;
           time stop = close of the 7th trading day, the entry day being day 1.
Backtest   the identical rule (filters + setup) on the ticker's own ~5 years of
           daily bars. Fill at the next open. Each day: open <= stop -> out at the
           open; open >= target -> out at the open; low <= stop -> out at the stop
           (checked before the target, so a bar touching both counts as a loss);
           high >= target -> out at the target; day 7 -> out at the close.
           One trade at a time. 0.2% round-trip cost per trade. A trade still open
           at the end of the data is not counted.
Gate       trades >= 25, win rate >= 60%, expectancy > 0.
Earnings   Nasdaq's per-ticker earnings date plus its by-date calendar. A ticker
           reporting from the signal date (after-close reports gap the entry)
           through the time-stop date is skipped. No upcoming date -> the alert
           carries a CHECK EARNINGS flag.
Delivery   one Telegram message per signal, at most --max-alerts (5), best
           expectancy first; one "no signals" message when there are none.
           TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID come from .env and are never
           printed or logged.

Free, delayed, unofficial data. A backtest that passed is not a forecast.
"""

import argparse
import datetime
import importlib.util
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
SCANNER_PY = os.environ.get("TRADER_SCANNER_PY", os.path.join(HERE, "scan.py"))


def _load_scanner(path=SCANNER_PY):
    """Import scan.py without writing __pycache__ into the skills folder."""
    if not os.path.exists(path):
        sys.exit("swing.py: scan.py not found at %s (set TRADER_SCANNER_PY)" % path)
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location("trader_scan", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = old
    return mod


scan = _load_scanner()

RULE = {
    "min_price": 10.0,
    "min_dollar_volume": 30e6,
    "adv_days": 20,
    "max_atr_pct": 0.03,
    "atr_n": 14,
    "sma_fast": 10,
    "sma_mid": 50,
    "sma_slow": 200,
    "rsi_n": 3,
    "rsi_max": 20.0,
    "stop_atr": 2.0,
    "target_atr": 1.5,
    "hold_days": 7,
    "cost": 0.002,          # round trip, as a fraction of the entry price
}
GATE = {"min_trades": 25, "min_win_rate": 0.60, "min_expectancy": 0.0}
MAX_ALERTS = 5
PAUSE = 0.5                 # seconds between requests to the same host
CACHE_DIR = os.path.join("trader", "cache", "swing")
UNIVERSE_MAX_AGE_DAYS = 7
BARS_KEEP = 1320            # ~5 years and a bit
MERGE_TOL = 0.005           # cached vs fresh close mismatch that forces a full refetch (splits)
BROWSER_UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")
NASDAQ_API = "https://api.nasdaq.com/api"
NOT_US_COMMON = re.compile(
    r"\b(american|global) deposit[ao]ry\b|\bdepositary\b|\bads[s]?\b|\badrs?\b"
    r"|\blimited partner|\bpartnership units?\b|\bl\.?p\.? units?\b|\bcommon units?\b")
DISCLAIMER = "Free delayed data. A backtest is not a forecast; this is not an order."


class SwingError(Exception):
    pass


def log(msg):
    print(msg, file=sys.stderr, flush=True)


# ---------------------------------------------------------------- calendar

def last_completed_session(now_utc):
    """The New York date of the latest session whose close has passed."""
    now = scan.to_eastern(now_utc)
    d = now.date()
    s = scan.session(d)
    if s and now.time() >= s[1]:
        return d
    d -= datetime.timedelta(days=1)
    while not scan.session(d):
        d -= datetime.timedelta(days=1)
    return d


def sessions_after(d, k):
    """The next k NYSE sessions after date d, and whether the holiday list covers them."""
    out = []
    while len(out) < k:
        d += datetime.timedelta(days=1)
        if scan.session(d):
            out.append(d)
    known = all(x.year in scan.CALENDAR_YEARS for x in out)
    return out, known


# ---------------------------------------------------------------- bars and indicators

def complete_bars(series, now_utc):
    """A scan.py series (v8 chart) -> {"d","o","h","l","c","v"} lists of COMPLETE daily
    bars: rows with a missing price dropped, today's bar dropped until the close."""
    now = scan.to_eastern(now_utc)
    today = now.date()
    s = scan.session(today)
    today_done = s is None or now.time() >= s[1]
    cols = [series.get(k) or [None] * len(series["t"]) for k in ("o", "h", "l", "c", "v")]
    rows = {}
    for i, ts in enumerate(series["t"]):
        o, h, l, c, v = (col[i] for col in cols)
        if None in (o, h, l, c) or c <= 0 or h < l:
            continue
        d = scan.ts_to_eastern(ts).date()
        if d > today or (d == today and not today_done):
            continue
        rows[d] = (float(o), float(h), float(l), float(c), float(v or 0))
    out = {"d": [], "o": [], "h": [], "l": [], "c": [], "v": []}
    for d in sorted(rows):
        out["d"].append(d.isoformat())
        for k, x in zip(("o", "h", "l", "c", "v"), rows[d]):
            out[k].append(x)
    return out


def sma_series(x, n):
    out = [None] * len(x)
    s = 0.0
    for i, v in enumerate(x):
        s += v
        if i >= n:
            s -= x[i - n]
        if i >= n - 1:
            out[i] = s / n
    return out


def rsi_series(c, n):
    """Wilder's RSI, the same math as scan.rsi: out[i] == scan.rsi(c[:i+1], n)."""
    out = [None] * len(c)
    if len(c) < n + 1:
        return out
    g = [max(0.0, c[i] - c[i - 1]) for i in range(1, len(c))]
    lo = [max(0.0, c[i - 1] - c[i]) for i in range(1, len(c))]
    ag, al = sum(g[:n]) / n, sum(lo[:n]) / n

    def val(ag, al):
        return 100 - 100 / (1 + ag / al) if al else 100.0
    out[n] = val(ag, al)
    for i in range(n, len(g)):
        ag = (ag * (n - 1) + g[i]) / n
        al = (al * (n - 1) + lo[i]) / n
        out[i + 1] = val(ag, al)
    return out


def atr_series(h, l, c, n):
    """Wilder's ATR. True range needs the previous close, so the first ATR (the mean
    of the first n true ranges) is at index n."""
    out = [None] * len(c)
    if len(c) < n + 1:
        return out
    tr = [None] + [max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1])) for i in range(1, len(c))]
    a = sum(tr[1:n + 1]) / n
    out[n] = a
    for i in range(n + 1, len(c)):
        a = (a * (n - 1) + tr[i]) / n
        out[i] = a
    return out


def indicators(bars, rule=RULE):
    c = bars["c"]
    return {
        "sma_fast": sma_series(c, rule["sma_fast"]),
        "sma_mid": sma_series(c, rule["sma_mid"]),
        "sma_slow": sma_series(c, rule["sma_slow"]),
        "rsi": rsi_series(c, rule["rsi_n"]),
        "atr": atr_series(bars["h"], bars["l"], c, rule["atr_n"]),
        "adv": sma_series([ci * vi for ci, vi in zip(c, bars["v"])], rule["adv_days"]),
    }


def check_signal(bars, ind, i, rule=RULE):
    """(fires, [failed conditions]) for the rule at the close of bar i."""
    c = bars["c"][i]
    vals = {k: ind[k][i] for k in ind}
    if any(v is None for v in vals.values()):
        return False, ["not enough history"]
    fails = []
    if c < rule["min_price"]:
        fails.append("price < %g" % rule["min_price"])
    if vals["adv"] < rule["min_dollar_volume"]:
        fails.append("20d $vol < %gM" % (rule["min_dollar_volume"] / 1e6))
    if vals["atr"] / c > rule["max_atr_pct"]:
        fails.append("ATR%% > %g%%" % (rule["max_atr_pct"] * 100))
    if not c > vals["sma_slow"]:
        fails.append("close <= SMA200")
    if not vals["sma_mid"] > vals["sma_slow"]:
        fails.append("SMA50 <= SMA200")
    if not c < vals["sma_fast"]:
        fails.append("close >= SMA10")
    if not vals["rsi"] < rule["rsi_max"]:
        fails.append("RSI(3) >= %g" % rule["rsi_max"])
    return not fails, fails


def prefilter(closes, rule=RULE):
    """Stage 1, closes only (spark): a slightly loose superset of the close-based
    conditions, so stage 2 decides with full bars."""
    if len(closes) < rule["sma_slow"] + 1:
        return False
    c = closes[-1]
    s10 = sum(closes[-rule["sma_fast"]:]) / rule["sma_fast"]
    s50 = sum(closes[-rule["sma_mid"]:]) / rule["sma_mid"]
    s200 = sum(closes[-rule["sma_slow"]:]) / rule["sma_slow"]
    r = rsi_series(closes[-120:], rule["rsi_n"])[-1]
    return (c >= rule["min_price"] * 0.99 and c > s200 * 0.99 and s50 > s200 * 0.99
            and c < s10 * 1.005 and r is not None and r < rule["rsi_max"] + 5)


# ---------------------------------------------------------------- trade plan and backtest

def floor_cent(x):
    return math.floor(x * 100 + 1e-9) / 100.0


def levels(ref, atr, rule=RULE):
    """(stop, target) from the reference entry. The stop is rounded down to the cent."""
    return floor_cent(ref - rule["stop_atr"] * atr), round(ref + rule["target_atr"] * atr, 2)


def simulate(bars, ind, t, rule=RULE):
    """The trade a signal at the close of bar t makes. None if the data ends before it exits."""
    n = len(bars["c"])
    e = t + 1
    if e >= n:
        return None
    stop, target = levels(bars["c"][t], ind["atr"][t], rule)
    entry = bars["o"][e]
    for k in range(e, min(e + rule["hold_days"], n)):
        o, h, l, c = bars["o"][k], bars["h"][k], bars["l"][k], bars["c"][k]
        if o <= stop:
            px, why = o, "stop (gap)"
        elif o >= target:
            px, why = o, "target (gap)"
        elif l <= stop:
            px, why = stop, "stop"
        elif h >= target:
            px, why = target, "target"
        elif k - e + 1 == rule["hold_days"]:
            px, why = c, "time"
        else:
            continue
        ret = px / entry - 1 - rule["cost"]
        return {"signal": bars["d"][t], "entry_date": bars["d"][e], "exit_date": bars["d"][k],
                "entry": entry, "exit": px, "reason": why, "ret": ret, "days": k - e + 1, "exit_idx": k}
    return None


def backtest(bars, ind, rule=RULE):
    """Every signal on the ticker's history, one trade at a time."""
    trades = []
    free_from = 0           # first bar whose close may start a new trade
    for t in range(len(bars["c"]) - 1):
        if t < free_from:
            continue
        ok, _ = check_signal(bars, ind, t, rule)
        if not ok:
            continue
        tr = simulate(bars, ind, t, rule)
        if tr is None:
            break
        trades.append(tr)
        free_from = tr["exit_idx"]   # out by that day's close at the latest
    return trades


def stats(trades):
    rets = [t["ret"] for t in trades]
    wins = [r for r in rets if r > 0]
    losses = [r for r in rets if r <= 0]
    eq = peak = 1.0
    mdd = 0.0
    for r in rets:
        eq *= 1 + r
        peak = max(peak, eq)
        mdd = min(mdd, eq / peak - 1)
    n = len(rets)
    return {"trades": n,
            "win_rate": len(wins) / n if n else 0.0,
            "avg_win": sum(wins) / len(wins) if wins else 0.0,
            "avg_loss": sum(losses) / len(losses) if losses else 0.0,
            "expectancy": sum(rets) / n if n else 0.0,
            "max_drawdown": mdd,
            "total_return": eq - 1,
            "first": trades[0]["entry_date"] if trades else None}


def passes_gate(st, gate=GATE):
    return (st["trades"] >= gate["min_trades"] and st["win_rate"] >= gate["min_win_rate"]
            and st["expectancy"] > gate["min_expectancy"])


def size_position(entry, stop, budget, max_loss):
    """Whole shares inside both the max loss at the stop and the budget."""
    rps = entry - stop
    if rps <= 0 or entry <= 0:
        return {"shares": 0, "limit": "invalid stop", "risk": 0.0, "cost": 0.0}
    by_risk = int(math.floor(max_loss / rps + 1e-9))
    by_budget = int(math.floor(budget / entry + 1e-9))
    shares = max(0, min(by_risk, by_budget))
    return {"shares": shares, "limit": "max loss" if by_risk <= by_budget else "budget",
            "risk": round(shares * rps, 2), "cost": round(shares * entry, 2), "risk_per_share": rps}


# ---------------------------------------------------------------- earnings

def parse_nasdaq_earnings_date(doc):
    """Nasdaq /analyst/{sym}/earnings-date -> date or None."""
    data = (doc or {}).get("data") or {}
    m = re.search(r":\s*([A-Z][a-z]{2} \d{1,2}, \d{4})", data.get("announcement") or "")
    if m:
        return datetime.datetime.strptime(m.group(1), "%b %d, %Y").date()
    m = re.search(r"\b(\d{2})/(\d{2})/(\d{4})\b", data.get("reportText") or "")
    if m:
        return datetime.date(int(m.group(3)), int(m.group(1)), int(m.group(2)))
    return None


def earnings_verdict(sym, signal_day, window_end, ticker_date, calendar):
    """-> ("skip" | "ok" | "flag", note). calendar = {date: set(symbols) or None if unavailable}."""
    in_cal = [d for d, syms in sorted(calendar.items()) if syms is not None and sym in syms]
    if ticker_date and signal_day <= ticker_date <= window_end:
        return "skip", "earnings %s" % ticker_date.isoformat()
    if in_cal:
        return "skip", "earnings %s" % in_cal[0].isoformat()
    if ticker_date and ticker_date > window_end:
        return "ok", "next earnings %s (after the time stop)" % ticker_date.isoformat()
    return "flag", "no upcoming earnings date available"


# ---------------------------------------------------------------- network + cache

class Limiter(object):
    def __init__(self, interval, sleep=time.sleep, clock=time.monotonic):
        self.interval, self.sleep, self.clock, self.last = interval, sleep, clock, None

    def wait(self):
        if self.last is not None:
            dt = self.clock() - self.last
            if dt < self.interval:
                self.sleep(self.interval - dt)
        self.last = self.clock()


def _read_json(path):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _write_json(path, doc):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, separators=(",", ":"))
    os.replace(tmp, path)


def merge_bars(old, new, tol=MERGE_TOL, keep=BARS_KEEP):
    """Append fresh bars to cached ones. None when they disagree on an overlapping close
    (a split or a data revision): the caller then refetches everything."""
    if not old["d"] or not new["d"]:
        return None
    pos = {d: i for i, d in enumerate(old["d"])}
    overlap = [(pos[d], j) for j, d in enumerate(new["d"]) if d in pos]
    if not overlap:
        return None
    for i, j in overlap:
        if abs(new["c"][j] / old["c"][i] - 1) > tol:
            return None
    cut = new["d"][0]
    out = {k: [x for d, x in zip(old["d"], old[k]) if d < cut] + list(new[k]) for k in old}
    return {k: v[-keep:] for k, v in out.items()}


class Net(object):
    """Yahoo (via scan.py) and Nasdaq, rate-limited and cached on disk."""

    def __init__(self, cache_dir=CACHE_DIR, pause=PAUSE, refresh=False):
        self.cache = cache_dir
        self.refresh = refresh
        self.yahoo = Limiter(pause)
        self.nasdaq = Limiter(pause)
        self.stats = {"yahoo_requests": 0, "nasdaq_requests": 0, "bars_cache_hits": 0}

    def _yahoo(self, path):
        self.yahoo.wait()
        self.stats["yahoo_requests"] += 1
        return scan.yahoo_get(path)

    def _nasdaq(self, path):
        self.nasdaq.wait()
        self.stats["nasdaq_requests"] += 1
        req = urllib.request.Request(NASDAQ_API + path, headers={
            "User-Agent": BROWSER_UA, "Accept": "application/json, text/plain, */*",
            "Origin": "https://www.nasdaq.com", "Referer": "https://www.nasdaq.com/"})
        with urllib.request.urlopen(req, timeout=20) as r:
            return json.loads(r.read().decode("utf-8", "replace"))

    # universe ---------------------------------------------------
    def universe(self):
        path = os.path.join(self.cache, "universe.txt")
        fresh = os.path.exists(path) and time.time() - os.path.getmtime(path) < UNIVERSE_MAX_AGE_DAYS * 86400
        if not fresh or self.refresh:
            try:
                texts = {}
                for f in scan.NASDAQ_FILES:
                    self.nasdaq.wait()
                    texts[f] = scan.http_get(scan.NASDAQ_URL + f, timeout=60)
                kept, _, _ = scan.build_universe(texts)
                os.makedirs(self.cache, exist_ok=True)
                with open(path + ".tmp", "w", encoding="utf-8") as fh:
                    for sym, name in kept:
                        fh.write("%s|%s\n" % (sym, name))
                os.replace(path + ".tmp", path)
            except (scan.ScanError, urllib.error.URLError, OSError) as e:
                if not os.path.exists(path):
                    raise SwingError("could not build the universe: %s" % e)
                log("universe refresh failed (%s); using the cached list" % e)
        out = []
        with open(path, encoding="utf-8") as fh:
            for ln in fh:
                sym, _, name = ln.rstrip("\n").partition("|")
                if sym and not NOT_US_COMMON.search(name.lower()):
                    out.append(sym)
        return out

    # stage 1: spark closes ---------------------------------------
    def spark_closes(self, symbols, now_utc, session_day):
        """{SYM: (dates, closes)} of 1 year of complete daily closes, cached per session."""
        path = os.path.join(self.cache, "spark", session_day.isoformat() + ".json")
        cached = (None if self.refresh else _read_json(path)) or {}
        todo = [s for s in symbols if s not in cached]
        failed = {}
        batches = [todo[i:i + scan.SPARK_MAX] for i in range(0, len(todo), scan.SPARK_MAX)]
        for k, batch in enumerate(batches):
            wanted = {scan.to_yahoo(s): s for s in batch}
            try:
                got = scan.parse_spark(self._yahoo(scan.spark_path(batch, "1y", "1d")), wanted)
            except (scan.ScanError, ValueError) as e:
                for s in batch:
                    failed[s] = str(e)
                continue
            for s in batch:
                if s in got:
                    rows = scan.daily_closes(got[s], now_utc)
                    cached[s] = [[d.isoformat() for d, _ in rows], [c for _, c in rows]]
                else:
                    failed[s] = "no data"
            if (k + 1) % 50 == 0:
                log("  spark %d of %d requests" % (k + 1, len(batches)))
                _write_json(path, cached)
        if todo:
            _write_json(path, cached)
        self._prune(os.path.join(self.cache, "spark"), keep=5)
        return {s: cached[s] for s in symbols if s in cached}, failed

    # stage 2: 5 years of daily bars -------------------------------
    def daily_bars(self, sym, now_utc, session_day):
        path = os.path.join(self.cache, "bars", scan.to_yahoo(sym) + ".json")
        cached = None if self.refresh else _read_json(path)
        want = session_day.isoformat()
        if cached and cached.get("d") and cached["d"][-1] >= want and len(cached["d"]) > 400:
            self.stats["bars_cache_hits"] += 1
            return cached
        if cached and len(cached.get("d") or []) > 400:
            fresh = complete_bars(scan.parse_chart(self._yahoo(scan.chart_path(sym, "3mo", "1d")), sym), now_utc)
            merged = merge_bars(cached, fresh)
            if merged is not None:
                _write_json(path, merged)
                return merged
        bars = complete_bars(scan.parse_chart(self._yahoo(scan.chart_path(sym, "5y", "1d")), sym), now_utc)
        bars = {k: v[-BARS_KEEP:] for k, v in bars.items()}
        _write_json(path, bars)
        return bars

    # earnings ------------------------------------------------------
    def _earnings_cache(self, session_day):
        path = os.path.join(self.cache, "earnings", session_day.isoformat() + ".json")
        return path, (None if self.refresh else _read_json(path)) or {"ticker": {}, "calendar": {}}

    def earnings_date(self, sym, session_day):
        """-> (date or None, "ok" | "none" | "error")."""
        path, doc = self._earnings_cache(session_day)
        if sym in doc["ticker"]:
            v, st = doc["ticker"][sym]
            return (datetime.date.fromisoformat(v) if v else None), st
        try:
            d = parse_nasdaq_earnings_date(self._nasdaq("/analyst/%s/earnings-date" % urllib.parse.quote(sym)))
            res = (d, "ok" if d else "none")
        except (urllib.error.URLError, OSError, ValueError) as e:
            log("  earnings date for %s unavailable: %s" % (sym, getattr(e, "reason", e)))
            return None, "error"   # not cached: try again next run
        doc["ticker"][sym] = [res[0].isoformat() if res[0] else None, res[1]]
        _write_json(path, doc)
        return res

    def earnings_calendar(self, day, session_day):
        """Symbols Nasdaq lists as reporting on `day`, or None if unavailable."""
        path, doc = self._earnings_cache(session_day)
        key = day.isoformat()
        if key in doc["calendar"]:
            return set(doc["calendar"][key])
        try:
            res = self._nasdaq("/calendar/earnings?date=%s" % key)
            rows = ((res or {}).get("data") or {}).get("rows")
            if rows is None and ((res or {}).get("status") or {}).get("rCode") != 200:
                return None
            syms = sorted({str(r.get("symbol", "")).upper().replace("/", ".") for r in rows or []} - {""})
        except (urllib.error.URLError, OSError, ValueError) as e:
            log("  earnings calendar for %s unavailable: %s" % (key, getattr(e, "reason", e)))
            return None
        doc["calendar"][key] = syms
        _write_json(path, doc)
        return set(syms)

    @staticmethod
    def _prune(folder, keep):
        try:
            names = sorted(f for f in os.listdir(folder) if f.endswith(".json"))
        except OSError:
            return
        for f in names[:-keep]:
            try:
                os.remove(os.path.join(folder, f))
            except OSError:
                pass


# ---------------------------------------------------------------- telegram

def read_env(path):
    """KEY=VALUE lines (optional `export `, quotes, # comments). Values are never printed."""
    env = {}
    if not os.path.exists(path):
        return env
    with open(path, encoding="utf-8") as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln or ln.startswith("#") or "=" not in ln:
                continue
            k, _, v = ln.partition("=")
            k = k.strip()
            if k.startswith("export "):
                k = k[7:].strip()
            v = v.strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
                v = v[1:-1]
            env[k] = v
    return env


class TelegramError(Exception):
    pass


class Telegram(object):
    def __init__(self, token, chat_id, urlopen=urllib.request.urlopen, sleep=time.sleep):
        if not token or not chat_id:
            raise TelegramError("TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID must both be set in .env")
        self._token, self._chat = token, chat_id
        self._urlopen, self._sleep = urlopen, sleep
        self._sent = 0

    def _redact(self, text):
        return str(text).replace(self._token, "<token>").replace(self._chat, "<chat>")

    def send(self, text):
        if self._sent:
            self._sleep(1.1)   # Telegram: about one message a second per chat
        body = urllib.parse.urlencode({"chat_id": self._chat, "text": text,
                                       "disable_web_page_preview": "true"}).encode()
        req = urllib.request.Request("https://api.telegram.org/bot%s/sendMessage" % self._token, data=body,
                                     headers={"Content-Type": "application/x-www-form-urlencoded"})
        try:
            with self._urlopen(req, timeout=20) as r:
                doc = json.loads(r.read().decode("utf-8", "replace"))
        except urllib.error.HTTPError as e:
            try:
                desc = json.loads(e.read().decode("utf-8", "replace")).get("description", "")
            except Exception:
                desc = ""
            raise TelegramError(self._redact("Telegram answered HTTP %d %s" % (e.code, desc)))
        except (urllib.error.URLError, OSError, ValueError) as e:
            raise TelegramError(self._redact("could not reach Telegram: %s" % getattr(e, "reason", e)))
        if not doc.get("ok"):
            raise TelegramError(self._redact("Telegram refused the message: %s" % doc.get("description", "")))
        self._sent += 1


# ---------------------------------------------------------------- messages

def _usd(x):
    return "${:,.2f}".format(x)


def _pct(x, sign=True):
    return ("%+.1f%%" if sign else "%.1f%%") % (x * 100)


def _day(d):
    return "%s %s" % (d.strftime("%a"), d.isoformat())


def format_signal(s, rank, total):
    st, sz = s["stats"], s["size"]
    lines = [
        "SWING SIGNAL %d/%d: %s" % (rank, total, s["symbol"]),
        "Pullback in uptrend: close < SMA10, RSI(3) %.1f" % s["rsi"],
        "Last close (%s): %s" % (s["close_date"], _usd(s["close"])),
        "Entry: %s ref; execute at the next open, %s" % (_usd(s["entry"]), _day(s["entry_day"])),
        "Stop: %s (2 ATR, %s)" % (_usd(s["stop"]), _pct(s["stop"] / s["entry"] - 1)),
        "Target: %s (1.5 ATR, %s)" % (_usd(s["target"]), _pct(s["target"] / s["entry"] - 1)),
        "Time stop: exit at the close %s (7 trading days)%s" % (
            _day(s["time_stop"]), "" if s["calendar_known"] else " [holiday list unknown: check]"),
    ]
    if sz["shares"]:
        lines.append("Shares: %d (%s at risk, %s cost; set by %s)" % (
            sz["shares"], _usd(sz["risk"]), _usd(sz["cost"]), sz["limit"]))
    else:
        lines.append("Shares: 0 (2 ATR = %s/share is over your max loss per trade)" % _usd(sz.get("risk_per_share", 0)))
    lines += [
        "ATR(14) %s (%.1f%% of price), 20d avg $vol %s" % (_usd(s["atr"]), s["atr"] / s["close"] * 100,
                                                         "${:,.0f}M".format(s["adv"] / 1e6)),
        "Backtest since %s, same rule, net of 0.2%% round trip:" % st["first"],
        "  %d trades, win rate %.0f%%, avg win %s, avg loss %s" % (
            st["trades"], st["win_rate"] * 100, _pct(st["avg_win"]), _pct(st["avg_loss"])),
        "  expectancy %+.2f%%/trade, max drawdown %s" % (st["expectancy"] * 100, _pct(st["max_drawdown"])),
    ]
    if s["earnings"][0] == "flag":
        lines.append("!! CHECK EARNINGS: %s" % s["earnings"][1])
    else:
        lines.append("Earnings: %s" % s["earnings"][1])
    lines.append(DISCLAIMER)
    return "\n".join(lines)


def format_none(summary):
    lines = ["Swing scan, closes of %s: no signals." % summary["session"],
             "%s scanned, %d setups, %d passed the backtest gate, %d skipped for earnings." % (
                 "{:,}".format(summary["scanned"]), summary["setups"], summary["passed"],
                 summary["earnings_skipped"])]
    if summary.get("warning"):
        lines.append("WARNING: " + summary["warning"])
    return "\n".join(lines)


# ---------------------------------------------------------------- the run

def evaluate_ticker(sym, bars, session_day, cfg, rule=RULE):
    """-> (record or None, why). Pure: no network."""
    if not bars["d"] or bars["d"][-1] != session_day.isoformat():
        return None, "stale"
    ind = indicators(bars, rule)
    i = len(bars["c"]) - 1
    ok, fails = check_signal(bars, ind, i, rule)
    if not ok:
        return None, "no setup: " + ", ".join(fails)
    st = stats(backtest(bars, ind, rule))
    entry = bars["c"][i]
    atr = ind["atr"][i]
    stop, target = levels(entry, atr, rule)
    days, known = sessions_after(session_day, rule["hold_days"])
    rec = {"symbol": sym, "close": entry, "close_date": bars["d"][i], "entry": entry, "stop": stop,
           "target": target, "atr": atr, "adv": ind["adv"][i], "rsi": ind["rsi"][i], "stats": st,
           "entry_day": days[0], "time_stop": days[-1], "calendar_known": known,
           "size": size_position(entry, stop, float(cfg["budget"]), float(cfg["max_loss_per_trade_usd"]))}
    if not passes_gate(st):
        return rec, "setup, failed gate"
    return rec, "pass"


def run(a, net, now_utc, deliver):
    cfg = scan.read_config(a.config)
    for k in ("budget", "max_loss_per_trade_usd"):
        if not isinstance(cfg.get(k), (int, float)) or cfg[k] <= 0:
            raise SwingError("%s needs a positive %s" % (a.config, k))
    session_day = last_completed_session(now_utc)
    log("Swing scan: closes of %s (New York)." % _day(session_day))

    if a.symbols:
        universe = [s for s in re.split(r"[,\s]+", a.symbols.upper()) if s]
    else:
        universe = net.universe()
    if a.limit:
        universe = universe[:a.limit]
    log("Universe: %s US common stocks. Stage 1: 1y daily closes (spark, %d per request)..."
        % ("{:,}".format(len(universe)), scan.SPARK_MAX))
    closes, failed = net.spark_closes(universe, now_utc, session_day)
    current = {s: v for s, v in closes.items() if v[0] and v[0][-1] == session_day.isoformat()}
    pre = sorted(s for s, (_, c) in current.items() if prefilter(c))
    log("Stage 1: %d of %d loaded, %d current, %d failed; %d pass the close-only prefilter."
        % (len(closes), len(universe), len(current), len(failed), len(pre)))

    setups, passed, errors = [], [], {}
    for k, sym in enumerate(pre):
        try:
            bars = net.daily_bars(sym, now_utc, session_day)
        except (scan.ScanError, ValueError) as e:
            errors[sym] = str(e)
            continue
        rec, why = evaluate_ticker(sym, bars, session_day, cfg)
        if rec:
            setups.append(rec)
            st = rec["stats"]
            log("  %-6s setup: %d trades, win %.0f%%, exp %s -> %s" % (
                sym, st["trades"], st["win_rate"] * 100, _pct(st["expectancy"]),
                "PASS" if why == "pass" else "fail gate"))
            if why == "pass":
                passed.append(rec)
        elif a.verbose:
            log("  %-6s %s" % (sym, why))
    log("Stage 2: %d charts, %d errors; %d setups, %d pass the backtest gate."
        % (len(pre), len(errors), len(setups), len(passed)))

    skipped = []
    eligible = []
    cal_days = {}
    if passed:
        window, _ = sessions_after(session_day, RULE["hold_days"])
        for d in [session_day] + window:
            cal_days[d] = net.earnings_calendar(d, session_day)
    for rec in sorted(passed, key=lambda r: -r["stats"]["expectancy"]):
        tdate, _ = net.earnings_date(rec["symbol"], session_day)
        verdict = earnings_verdict(rec["symbol"], session_day, rec["time_stop"], tdate, cal_days)
        rec["earnings"] = verdict
        if verdict[0] == "skip":
            skipped.append(rec)
            log("  %-6s skipped: %s" % (rec["symbol"], verdict[1]))
        else:
            eligible.append(rec)
    if any(v is None for v in cal_days.values()):
        log("Nasdaq earnings calendar unavailable for some days; per-ticker dates still used.")

    chosen = eligible[:a.max_alerts]
    summary = {"session": session_day.isoformat(), "scanned": len(current), "setups": len(setups),
               "passed": len(passed), "earnings_skipped": len(skipped)}
    if universe and len(current) < 0.5 * len(universe):
        summary["warning"] = "only %d of %d charts had current data (Yahoo trouble?)" % (len(current), len(universe))
    if chosen:
        msgs = [format_signal(r, i + 1, len(chosen)) for i, r in enumerate(chosen)]
    else:
        msgs = [format_none(summary)]
    if len(eligible) > len(chosen):
        log("%d more eligible signals not sent (max %d per run): %s" % (
            len(eligible) - len(chosen), a.max_alerts, ", ".join(r["symbol"] for r in eligible[len(chosen):])))
    deliver(msgs)
    log("Requests: %(yahoo_requests)d Yahoo, %(nasdaq_requests)d Nasdaq; %(bars_cache_hits)d bar files from cache."
        % net.stats)
    return {"messages": msgs, "summary": summary, "chosen": chosen, "eligible": eligible}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Swing-trade pullback alerts with a per-ticker backtest gate.")
    ap.add_argument("--dry-run", action="store_true", help="print the messages instead of sending them")
    ap.add_argument("--symbols", help="comma-separated tickers instead of the universe")
    ap.add_argument("--limit", type=int, help="only the first N symbols of the universe")
    ap.add_argument("--max-alerts", type=int, default=MAX_ALERTS)
    ap.add_argument("--config", default=os.path.join("trader", "config.json"))
    ap.add_argument("--env", default=".env")
    ap.add_argument("--cache-dir", default=CACHE_DIR)
    ap.add_argument("--pause", type=float, default=PAUSE, help="seconds between requests per host (%.1f)" % PAUSE)
    ap.add_argument("--refresh", action="store_true", help="ignore the cache and refetch")
    ap.add_argument("--now", help='pretend it is this time ("2026-11-25 18:00" New York, or ...Z)')
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args(argv)

    try:
        now = scan.parse_now(a.now)
        if a.dry_run:
            def deliver(msgs):
                for m in msgs:
                    print("-" * 60)
                    print(m)
                print("-" * 60)
                print("(dry run: %d message%s not sent)" % (len(msgs), "" if len(msgs) == 1 else "s"))
        else:
            env = read_env(a.env)
            tg = Telegram(env.get("TELEGRAM_BOT_TOKEN"), env.get("TELEGRAM_CHAT_ID"))

            def deliver(msgs):
                for m in msgs:
                    tg.send(m)
                log("Sent %d Telegram message%s." % (len(msgs), "" if len(msgs) == 1 else "s"))
        run(a, Net(a.cache_dir, a.pause, a.refresh), now, deliver)
        return 0
    except (SwingError, TelegramError, scan.ScanError) as e:
        log("swing.py: %s" % e)
        return 1
    except KeyboardInterrupt:
        log("swing.py: stopped")
        return 1


if __name__ == "__main__":
    sys.exit(main())
