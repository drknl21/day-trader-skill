"""trader-scanner/swing.py on synthetic data. No network."""

import datetime
import io
import json
import math
import os
import random
import sys
import tempfile
import unittest
import urllib.error
from unittest import mock

from _load import load

sa = load("trader-scanner", "swing")

D = datetime.date


# ---------------------------------------------------------------- synthetic data

def weekdays(end, n):
    """n weekday dates ending at `end` (holidays ignored: the backtest only needs order)."""
    out, d = [], end
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d -= datetime.timedelta(days=1)
    return [x.isoformat() for x in reversed(out)]


def make_bars(closes, end=D(2026, 11, 25), rng=0.01, vol=2e6):
    """Bars that open at the previous close and range rng around the body."""
    o = [closes[0]] + closes[:-1]
    h = [max(a, b) * (1 + rng / 2) for a, b in zip(o, closes)]
    l = [min(a, b) * (1 - rng / 2) for a, b in zip(o, closes)]
    return {"d": weekdays(end, len(closes)), "o": list(o), "h": h, "l": l, "c": list(closes),
            "v": [vol] * len(closes)}


def uptrend_then_pullback(n_up=260, drops=3, start=50.0, up=0.004, down=0.015):
    c = [start]
    for _ in range(n_up - 1):
        c.append(c[-1] * (1 + up))
    for _ in range(drops):
        c.append(c[-1] * (1 - down))
    return c


def sawtooth(cycles=110, start=20.0, down=0.98):
    """Up 1% for 7 days, down 2% for 3 days: an uptrend with regular pullbacks."""
    c = [start]
    for _ in range(cycles):
        for _ in range(7):
            c.append(c[-1] * 1.01)
        for _ in range(3):
            c.append(c[-1] * down)
    return c


def flat_ind(n, atr=1.0):
    return {"atr": [atr] * n}


def bars_from_rows(rows):
    """rows of (o, h, l, c)."""
    return {"d": weekdays(D(2026, 11, 25), len(rows)), "o": [r[0] for r in rows], "h": [r[1] for r in rows],
            "l": [r[2] for r in rows], "c": [r[3] for r in rows], "v": [1e6] * len(rows)}


CFG = {"budget": 5000, "max_loss_per_trade_usd": 50}


# ---------------------------------------------------------------- tests

class TestScannerImport(unittest.TestCase):
    def test_reuses_the_sibling_scan_py(self):
        self.assertTrue(hasattr(sa.scan, "yahoo_get") and hasattr(sa.scan, "build_universe"))
        self.assertEqual(os.path.dirname(sa.SCANNER_PY), os.path.dirname(sa.__file__))


class TestIndicators(unittest.TestCase):
    def test_sma(self):
        self.assertEqual(sa.sma_series([1, 2, 3, 4, 5], 3), [None, None, 2.0, 3.0, 4.0])

    def test_rsi_matches_scan_py(self):
        random.seed(7)
        c = [100.0]
        for _ in range(300):
            c.append(c[-1] * (1 + random.gauss(0, 0.02)))
        series = sa.rsi_series(c, 3)
        for i in (3, 10, 150, 300):
            self.assertAlmostEqual(series[i], sa.scan.rsi(c[:i + 1], 3), places=9)
        self.assertIsNone(series[2])

    def test_rsi_all_down_is_zero_all_up_is_100(self):
        self.assertAlmostEqual(sa.rsi_series([10, 9, 8, 7, 6], 3)[-1], 0.0)
        self.assertEqual(sa.rsi_series([1, 2, 3, 4, 5], 3)[-1], 100.0)

    def test_atr_constant_range(self):
        c = [100.0] * 30
        atr = sa.atr_series([101.0] * 30, [99.0] * 30, c, 14)
        self.assertIsNone(atr[13])
        self.assertAlmostEqual(atr[14], 2.0)
        self.assertAlmostEqual(atr[-1], 2.0)

    def test_atr_counts_gaps(self):
        # day 1 gaps up: TR = high - previous close = 12 - 10
        atr = sa.atr_series([10.5, 12.0], [9.5, 11.5], [10.0, 11.8], 1)
        self.assertAlmostEqual(atr[1], 2.0)


class TestSignal(unittest.TestCase):
    def setUp(self):
        self.bars = make_bars(uptrend_then_pullback())
        self.ind = sa.indicators(self.bars)
        self.i = len(self.bars["c"]) - 1

    def test_pullback_in_uptrend_fires(self):
        ok, fails = sa.check_signal(self.bars, self.ind, self.i)
        self.assertTrue(ok, fails)

    def test_no_pullback_no_signal(self):
        bars = make_bars(uptrend_then_pullback(drops=0))
        ok, fails = sa.check_signal(bars, sa.indicators(bars), len(bars["c"]) - 1)
        self.assertFalse(ok)
        self.assertIn("close >= SMA10", fails)

    def test_each_filter(self):
        bars = make_bars(uptrend_then_pullback(start=3.0), vol=1e8)
        self.assertIn("price < 10", sa.check_signal(bars, sa.indicators(bars), self.i)[1])
        bars = make_bars(uptrend_then_pullback(), vol=1e5)
        self.assertIn("20d $vol < 30M", sa.check_signal(bars, sa.indicators(bars), self.i)[1])
        bars = make_bars(uptrend_then_pullback(), rng=0.06)
        self.assertIn("ATR% > 3%", sa.check_signal(bars, sa.indicators(bars), self.i)[1])
        down = list(reversed(uptrend_then_pullback(drops=0)))
        down += [down[-1] * 0.985 ** k for k in (1, 2, 3)]
        bars = make_bars(down)
        fails = sa.check_signal(bars, sa.indicators(bars), self.i)[1]
        self.assertIn("close <= SMA200", fails)
        self.assertIn("SMA50 <= SMA200", fails)

    def test_short_history(self):
        bars = make_bars(uptrend_then_pullback(n_up=150))
        ok, fails = sa.check_signal(bars, sa.indicators(bars), len(bars["c"]) - 1)
        self.assertEqual((ok, fails), (False, ["not enough history"]))

    def test_prefilter_is_a_superset(self):
        self.assertTrue(sa.prefilter(self.bars["c"]))
        self.assertFalse(sa.prefilter(uptrend_then_pullback(drops=0)))
        self.assertFalse(sa.prefilter(self.bars["c"][:150]))


class TestSimulate(unittest.TestCase):
    """Signal at bar 0 (close 100, ATR 1): stop 98.00, target 101.50, entry at bar 1's open."""

    def trade(self, rows):
        bars = bars_from_rows([(100, 100.5, 99.5, 100)] + rows)
        return sa.simulate(bars, flat_ind(len(bars["c"])), 0)

    def test_levels(self):
        self.assertEqual(sa.levels(100.0, 1.0), (98.0, 101.5))
        self.assertEqual(sa.levels(100.0, 1.237), (97.52, 101.86))   # stop rounded down

    def test_target(self):
        t = self.trade([(100.2, 100.8, 99.8, 100.5), (100.6, 101.7, 100.4, 101.0)])
        self.assertEqual((t["reason"], t["exit"], t["days"]), ("target", 101.5, 2))
        self.assertAlmostEqual(t["ret"], 101.5 / 100.2 - 1 - 0.002)

    def test_stop(self):
        t = self.trade([(99.8, 100.0, 97.9, 98.5)])
        self.assertEqual((t["reason"], t["exit"]), ("stop", 98.0))

    def test_both_in_one_bar_counts_as_stop(self):
        t = self.trade([(100.0, 102.0, 97.0, 101.0)])
        self.assertEqual(t["reason"], "stop")

    def test_gap_below_stop_fills_at_open(self):
        t = self.trade([(100.0, 100.5, 99.5, 100.0), (96.0, 97.0, 95.0, 96.5)])
        self.assertEqual((t["reason"], t["exit"]), ("stop (gap)", 96.0))

    def test_gap_above_target_fills_at_open(self):
        t = self.trade([(103.0, 104.0, 102.5, 103.5)])
        self.assertEqual((t["reason"], t["exit"], t["days"]), ("target (gap)", 103.0, 1))

    def test_time_stop_on_day_7_close(self):
        rows = [(100.0, 100.5, 99.5, 100.1)] * 6 + [(100.1, 100.6, 99.6, 100.4)] + [(100, 103, 99, 102)]
        t = self.trade(rows)
        self.assertEqual((t["reason"], t["exit"], t["days"]), ("time", 100.4, 7))

    def test_open_at_end_of_data_is_not_counted(self):
        self.assertIsNone(self.trade([(100.0, 100.5, 99.5, 100.1)] * 3))
        self.assertIsNone(sa.simulate(bars_from_rows([(100, 100.5, 99.5, 100)]), flat_ind(1), 0))


class TestBacktest(unittest.TestCase):
    def test_one_trade_at_a_time(self):
        rows = [(100, 100.5, 99.5, 100)] * 40
        bars = bars_from_rows(rows)
        signals = {2, 3, 4, 9, 30}
        with mock.patch.object(sa, "check_signal", side_effect=lambda b, i, t, r=sa.RULE: (t in signals, [])):
            trades = sa.backtest(bars, flat_ind(40))
        # flat prices: every trade is a 7-day time stop. 2 -> exits 9; 9 may re-enter; 30 -> exits 37
        self.assertEqual([t["signal"] for t in trades], [bars["d"][2], bars["d"][9], bars["d"][30]])
        self.assertTrue(all(t["reason"] == "time" for t in trades))

    def test_stats(self):
        trades = [{"ret": r, "entry_date": "2022-01-0%d" % (i + 1)} for i, r in enumerate([0.02, -0.03, 0.01, 0.02])]
        st = sa.stats(trades)
        self.assertEqual(st["trades"], 4)
        self.assertAlmostEqual(st["win_rate"], 0.75)
        self.assertAlmostEqual(st["avg_win"], 0.05 / 3)
        self.assertAlmostEqual(st["avg_loss"], -0.03)
        self.assertAlmostEqual(st["expectancy"], 0.005)
        self.assertAlmostEqual(st["max_drawdown"], -0.03)
        self.assertEqual(st["first"], "2022-01-01")

    def test_drawdown_compounds_across_losses(self):
        st = sa.stats([{"ret": r, "entry_date": "x"} for r in (0.10, -0.10, -0.10, 0.05)])
        self.assertAlmostEqual(st["max_drawdown"], 0.9 * 0.9 - 1)

    def test_empty(self):
        st = sa.stats([])
        self.assertEqual((st["trades"], st["win_rate"], st["expectancy"]), (0, 0.0, 0.0))
        self.assertFalse(sa.passes_gate(st))

    def test_gate(self):
        base = {"trades": 25, "win_rate": 0.60, "expectancy": 0.001}
        self.assertTrue(sa.passes_gate(base))
        self.assertFalse(sa.passes_gate(dict(base, trades=24)))
        self.assertFalse(sa.passes_gate(dict(base, win_rate=0.59)))
        self.assertFalse(sa.passes_gate(dict(base, expectancy=0.0)))

    def test_sawtooth_uptrend_passes(self):
        bars = make_bars(sawtooth())
        trades = sa.backtest(bars, sa.indicators(bars))
        st = sa.stats(trades)
        self.assertGreaterEqual(st["trades"], 25)
        self.assertTrue(sa.passes_gate(st), st)
        for a, b in zip(trades, trades[1:]):
            self.assertLessEqual(a["exit_date"], b["signal"])   # never overlapping

    def test_cost_is_charged(self):
        bars = bars_from_rows([(100, 100.5, 99.5, 100)] * 10)
        t = sa.simulate(bars, flat_ind(10), 0)
        self.assertAlmostEqual(t["ret"], -0.002)
        self.assertEqual(sa.stats([t])["win_rate"], 0.0)   # a flat trade after costs is a loss


class TestSizing(unittest.TestCase):
    def test_max_loss_binds(self):
        s = sa.size_position(100.0, 96.0, 5000, 50)
        self.assertEqual((s["shares"], s["limit"], s["risk"], s["cost"]), (12, "max loss", 48.0, 1200.0))

    def test_budget_binds(self):
        s = sa.size_position(400.0, 399.0, 5000, 50)
        self.assertEqual((s["shares"], s["limit"]), (12, "budget"))

    def test_stop_too_wide(self):
        self.assertEqual(sa.size_position(1000.0, 900.0, 5000, 50)["shares"], 0)

    def test_exact_fit_not_lost_to_float(self):
        self.assertEqual(sa.size_position(10.3, 10.2, 5000, 50)["shares"], 485)  # 50 / 0.1 = 500 by risk
        self.assertEqual(sa.size_position(10.0, 9.9, 5000, 50)["shares"], 500)


class TestCalendar(unittest.TestCase):
    def test_last_completed_session(self):
        p = sa.scan.parse_now
        self.assertEqual(sa.last_completed_session(p("2026-11-27 12:00")), D(2026, 11, 25))  # early close 13:00
        self.assertEqual(sa.last_completed_session(p("2026-11-27 13:01")), D(2026, 11, 27))
        self.assertEqual(sa.last_completed_session(p("2026-11-28 07:00")), D(2026, 11, 27))  # Saturday
        self.assertEqual(sa.last_completed_session(p("2026-12-01 01:00Z")), D(2026, 11, 30))  # Mon 8 PM NY

    def test_time_stop_skips_holidays(self):
        days, known = sa.sessions_after(D(2026, 11, 25), 7)
        self.assertEqual(days[0], D(2026, 11, 27))
        self.assertEqual(days[-1], D(2026, 12, 7))
        self.assertTrue(known)
        days, _ = sa.sessions_after(D(2026, 12, 23), 7)
        self.assertNotIn(D(2026, 12, 25), days)
        self.assertNotIn(D(2027, 1, 1), days)
        self.assertEqual(days[-1], D(2027, 1, 5))

    def test_unknown_years_flagged(self):
        self.assertFalse(sa.sessions_after(D(2027, 12, 28), 7)[1])


class TestBarsAndCache(unittest.TestCase):
    def test_complete_bars_drops_todays_live_bar_and_nulls(self):
        def ts(day):   # 9:30 New York = 14:30 UTC in November
            return int((datetime.datetime(2026, 11, day, 14, 30) - datetime.datetime(1970, 1, 1)).total_seconds())
        series = {"t": [ts(23), ts(24), ts(25), ts(27)], "o": [1, 2, None, 4], "h": [1.5, 2.5, 3.5, 4.5],
                  "l": [0.5, 1.5, 2.5, 3.5], "c": [1, 2, 3, 4], "v": [10, 20, 30, None]}
        b = sa.complete_bars(series, sa.scan.parse_now("2026-11-27 11:00"))
        self.assertEqual(b["d"], ["2026-11-23", "2026-11-24"])
        b = sa.complete_bars(series, sa.scan.parse_now("2026-11-27 13:30"))
        self.assertEqual(b["d"][-1], "2026-11-27")
        self.assertEqual(b["v"][-1], 0.0)

    def test_merge_appends(self):
        old = make_bars([10.0, 11.0, 12.0], end=D(2026, 11, 20))     # 11-18, 11-19, 11-20
        new = make_bars([11.0, 12.0, 13.0], end=D(2026, 11, 23))     # 11-19, 11-20, 11-23
        m = sa.merge_bars(old, new)
        self.assertEqual(m["d"], ["2026-11-18", "2026-11-19", "2026-11-20", "2026-11-23"])
        self.assertEqual(m["c"], [10.0, 11.0, 12.0, 13.0])

    def test_merge_refuses_on_split(self):
        old = make_bars([10.0, 11.0, 12.0], end=D(2026, 11, 20))
        new = make_bars([5.5, 6.0, 6.5], end=D(2026, 11, 23))
        new["d"] = ["2026-11-19", "2026-11-20", "2026-11-23"]
        self.assertIsNone(sa.merge_bars(old, new))
        self.assertIsNone(sa.merge_bars(old, make_bars([1.0], end=D(2026, 12, 30))))   # no overlap

    def test_limiter(self):
        t = [0.0]
        slept = []
        lim = sa.Limiter(0.5, sleep=lambda s: (slept.append(s), t.__setitem__(0, t[0] + s)), clock=lambda: t[0])
        lim.wait()
        t[0] += 0.1
        lim.wait()
        lim.wait()
        self.assertEqual(len(slept), 2)
        self.assertAlmostEqual(slept[0], 0.4)
        self.assertAlmostEqual(slept[1], 0.5)


class TestEarnings(unittest.TestCase):
    def test_parse(self):
        doc = {"data": {"announcement": "Earnings announcement* for MRVL: Dec 01, 2026",
                        "reportText": "... expected* to report earnings on  12/01/2026 after market close."}}
        self.assertEqual(sa.parse_nasdaq_earnings_date(doc), D(2026, 12, 1))
        doc = {"data": {"announcement": "Earnings announcement* for AAPL: ",
                        "reportText": "Our vendor, Zacks Investment Research, hasn't provided us with the date."}}
        self.assertIsNone(sa.parse_nasdaq_earnings_date(doc))
        self.assertIsNone(sa.parse_nasdaq_earnings_date({"data": None}))

    def test_verdict(self):
        sig, end = D(2026, 11, 25), D(2026, 12, 7)
        cal = {D(2026, 11, 27): {"XYZ"}, D(2026, 11, 30): None}
        v = sa.earnings_verdict
        self.assertEqual(v("A", sig, end, D(2026, 12, 3), {})[0], "skip")
        self.assertEqual(v("A", sig, end, sig, {})[0], "skip")                 # after-close on signal day
        self.assertEqual(v("XYZ", sig, end, None, cal)[0], "skip")             # calendar catches it
        self.assertEqual(v("A", sig, end, D(2027, 1, 28), cal)[0], "ok")
        self.assertEqual(v("A", sig, end, None, cal)[0], "flag")               # unknown
        self.assertEqual(v("A", sig, end, D(2026, 10, 30), cal)[0], "flag")    # only a past date


class TestTelegram(unittest.TestCase):
    TOKEN = "123456:SECRET-token-value"
    CHAT = "-100987654321"

    def test_read_env(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, ".env")
            with open(p, "w") as fh:
                fh.write("# c\nexport TELEGRAM_BOT_TOKEN='%s'\nTELEGRAM_CHAT_ID=%s\n\nJUNK\n" % (self.TOKEN, self.CHAT))
            env = sa.read_env(p)
        self.assertEqual(env, {"TELEGRAM_BOT_TOKEN": self.TOKEN, "TELEGRAM_CHAT_ID": self.CHAT})
        self.assertEqual(sa.read_env("/nonexistent/.env"), {})

    def test_send_posts_form(self):
        seen = []

        class Resp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def urlopen(req, timeout):
            seen.append(req)
            return Resp(b'{"ok": true}')
        sleeps = []
        tg = sa.Telegram(self.TOKEN, self.CHAT, urlopen=urlopen, sleep=sleeps.append)
        tg.send("hello")
        tg.send("again")
        self.assertEqual(seen[0].full_url, "https://api.telegram.org/bot%s/sendMessage" % self.TOKEN)
        body = dict(x.split("=", 1) for x in seen[0].data.decode().split("&"))
        self.assertEqual((body["chat_id"], body["text"]), (self.CHAT, "hello"))
        self.assertEqual(len(sleeps), 1)

    def test_errors_never_contain_secrets(self):
        def boom(req, timeout):
            raise urllib.error.URLError("failed for https://api.telegram.org/bot%s/x chat %s" % (self.TOKEN, self.CHAT))
        tg = sa.Telegram(self.TOKEN, self.CHAT, urlopen=boom, sleep=lambda s: None)
        with self.assertRaises(sa.TelegramError) as cm:
            tg.send("x")
        self.assertNotIn(self.TOKEN, str(cm.exception))
        self.assertNotIn(self.CHAT, str(cm.exception))

        def http_err(req, timeout):
            raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {},
                                         io.BytesIO(b'{"ok":false,"description":"Unauthorized"}'))
        tg = sa.Telegram(self.TOKEN, self.CHAT, urlopen=http_err, sleep=lambda s: None)
        with self.assertRaises(sa.TelegramError) as cm:
            tg.send("x")
        self.assertIn("401", str(cm.exception))
        self.assertNotIn(self.TOKEN, str(cm.exception))

    def test_missing_credentials(self):
        with self.assertRaises(sa.TelegramError):
            sa.Telegram("", self.CHAT)


# ---------------------------------------------------------------- end to end, fake network

class FakeNet(object):
    def __init__(self, bars_by_sym, earnings=None, calendar=None):
        self.bars = bars_by_sym
        self.earn = earnings or {}
        self.cal = calendar or {}
        self.stats = {"yahoo_requests": 0, "nasdaq_requests": 0, "bars_cache_hits": 0}
        self.calendar_calls = 0

    def universe(self):
        return sorted(self.bars)

    def spark_closes(self, symbols, now_utc, session_day):
        return {s: [self.bars[s]["d"], self.bars[s]["c"]] for s in symbols if s in self.bars}, {}

    def daily_bars(self, sym, now_utc, session_day):
        return self.bars[sym]

    def earnings_date(self, sym, session_day):
        d = self.earn.get(sym)
        return d, "ok" if d else "none"

    def earnings_calendar(self, day, session_day):
        self.calendar_calls += 1
        return self.cal.get(day, set())


class Args(object):
    def __init__(self, cfg_path, **kw):
        self.config = cfg_path
        self.symbols = None
        self.limit = None
        self.max_alerts = 5
        self.verbose = False
        self.__dict__.update(kw)


class TestRun(unittest.TestCase):
    NOW = sa.scan.parse_now("2026-11-27 18:00")   # after Friday's early close -> session 2026-11-27

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cfg = os.path.join(self.tmp.name, "config.json")
        with open(self.cfg, "w") as fh:
            json.dump({"budget": 5000, "max_loss_per_trade_usd": 50}, fh)
        end = D(2026, 11, 27)
        # sawtooth ends on its 3rd down day: a live signal with a strong history
        self.good = make_bars(sawtooth(), end=end)
        self.no_setup = make_bars(uptrend_then_pullback(drops=0), end=end)
        self.out = []
        self._stderr = sys.stderr
        sys.stderr = io.StringIO()

    def tearDown(self):
        sys.stderr = self._stderr
        self.tmp.cleanup()

    def go(self, net, **kw):
        return sa.run(Args(self.cfg, **kw), net, self.NOW, self.out.extend)

    def test_signal_message_has_every_field(self):
        res = self.go(FakeNet({"GOOD": self.good, "FLAT": self.no_setup}, earnings={"GOOD": D(2027, 2, 1)}))
        self.assertEqual(len(self.out), 1)
        m = self.out[0]
        r = res["chosen"][0]
        for needle in ("GOOD", "Last close (2026-11-27)", "Entry:", "Stop:", "Target:",
                       "Time stop: exit at the close Tue 2026-12-08", "Shares: %d" % r["size"]["shares"],
                       "trades", "win rate", "avg win", "avg loss", "expectancy", "max drawdown",
                       "Earnings: next earnings 2027-02-01"):
            self.assertIn(needle, m)
        self.assertNotIn("CHECK EARNINGS", m)
        self.assertEqual(r["entry"], self.good["c"][-1])
        self.assertAlmostEqual(r["stop"], sa.floor_cent(r["entry"] - 2 * r["atr"]))
        self.assertAlmostEqual(r["target"], round(r["entry"] + 1.5 * r["atr"], 2))
        self.assertLessEqual(r["size"]["risk"], 50)
        self.assertLessEqual(r["size"]["cost"], 5000)

    def test_unknown_earnings_flags(self):
        self.go(FakeNet({"GOOD": self.good}))
        self.assertIn("!! CHECK EARNINGS", self.out[0])

    def test_earnings_in_window_skips_and_sends_no_signals(self):
        res = self.go(FakeNet({"GOOD": self.good}, earnings={"GOOD": D(2026, 12, 2)}))
        self.assertEqual(len(self.out), 1)
        self.assertIn("no signals", self.out[0])
        self.assertIn("1 skipped for earnings", self.out[0])
        self.assertEqual(res["summary"]["passed"], 1)

    def test_no_signals_single_message_and_no_earnings_calls(self):
        net = FakeNet({"FLAT": self.no_setup})
        self.go(net)
        self.assertEqual(len(self.out), 1)
        self.assertIn("no signals", self.out[0])
        self.assertEqual(net.calendar_calls, 0)

    def test_stale_ticker_ignored(self):
        stale = make_bars(sawtooth(), end=D(2026, 11, 20))
        self.go(FakeNet({"OLD": stale}))
        self.assertIn("no signals", self.out[0])

    def test_failed_gate_not_alerted(self):
        # a live setup but too little history for 25 trades
        short = make_bars(sawtooth(cycles=30), end=D(2026, 11, 27))
        res = self.go(FakeNet({"SHORT": short}))
        self.assertEqual(res["summary"]["setups"], 1)
        self.assertEqual(res["summary"]["passed"], 0)
        self.assertIn("no signals", self.out[0])

    def test_max_alerts_ranked_by_expectancy(self):
        bars = {}
        for k in range(7):
            c = sawtooth(start=20.0 + k)
            b = make_bars(c, end=D(2026, 11, 27), rng=0.003 + 0.001 * k)   # wider range = different stats
            bars["T%d" % k] = b
        res = self.go(FakeNet(bars, earnings={s: D(2027, 3, 1) for s in bars}))
        self.assertEqual(len(self.out), 5)
        exps = [r["stats"]["expectancy"] for r in res["chosen"]]
        self.assertEqual(exps, sorted(exps, reverse=True))
        self.assertGreaterEqual(len(res["eligible"]), 5)
        self.assertTrue(self.out[0].startswith("SWING SIGNAL 1/5"))

    def test_bad_config(self):
        with open(self.cfg, "w") as fh:
            json.dump({"budget": 5000}, fh)
        with self.assertRaises(sa.SwingError):
            self.go(FakeNet({"GOOD": self.good}))


class TestMain(unittest.TestCase):
    def test_send_without_env_fails_cleanly(self):
        err = io.StringIO()
        with mock.patch.object(sys, "stderr", err):
            rc = sa.main(["--env", "/nonexistent/.env", "--symbols", "AAPL"])
        self.assertEqual(rc, 1)
        self.assertIn("TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID", err.getvalue())


if __name__ == "__main__":
    unittest.main()
