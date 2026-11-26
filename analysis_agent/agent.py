"""Calculations are ordinary Python; the LLM interprets their numeric output."""
import hashlib
import json
from datetime import datetime

import numpy as np
import pandas as pd

from common.errors import PilotError
from common.storage import MarketStore, write_json
from nifty_agent.agent import IST

WINDOWS = (30, 90)


def price_window(frame, days, as_of):
    if days not in WINDOWS:
        raise ValueError("Choose a 30-day or 90-day calendar window.")
    end = pd.Timestamp(as_of.date())
    start = end - pd.Timedelta(days=days - 1)
    if frame.empty:
        return frame.copy()
    return frame.loc[(frame.index >= start) & (frame.index <= end)].copy()


def rounded(value):
    return round(float(value), 4) if value is not None and np.isfinite(value) else None


def metrics(frame, days, as_of):
    window = price_window(frame, days, as_of)
    output = {"calendar_days": days, "sessions": len(window), "first_date": None,
              "last_date": None, "last_close": None, "return_pct": None,
              "annualized_volatility_pct": None, "max_drawdown_pct": None,
              "sma20": None, "sma50": None, "average_volume": None,
              "trend": "insufficient data", "coverage": "insufficient"}
    if window.empty:
        return output
    close = window["Close"]
    output.update(first_date=window.index[0].date().isoformat(),
                  last_date=window.index[-1].date().isoformat(),
                  last_close=rounded(close.iloc[-1]),
                  average_volume=rounded(window["Volume"].mean()))
    # Use all stored history for moving averages, restricted to the last visible day.
    past = frame.loc[frame.index <= window.index[-1], "Close"]
    for size in (20, 50):
        output[f"sma{size}"] = rounded(past.rolling(size, min_periods=size).mean().iloc[-1])
    if len(close) >= 2:
        returns = close.pct_change(fill_method=None).dropna()
        output.update(return_pct=rounded((close.iloc[-1] / close.iloc[0] - 1) * 100),
                      annualized_volatility_pct=rounded(returns.std(ddof=1) * np.sqrt(252) * 100),
                      max_drawdown_pct=rounded((close / close.cummax() - 1).min() * 100))
        average = output["sma20" if days == 30 else "sma50"]
        if average is not None:
            output["trend"] = "above moving average" if close.iloc[-1] > average else (
                "below moving average" if close.iloc[-1] < average else "at moving average")
    start = pd.Timestamp(as_of.date()) - pd.Timedelta(days=days - 1)
    recent = (as_of.date() - window.index[-1].date()).days <= 7
    covers_start = (window.index[0] - start).days <= 7
    enough = len(window) >= (10 if days == 30 else 40)
    output["coverage"] = "adequate" if recent and covers_start and enough else (
        "stale" if not recent else "partial")
    return output


def numeric_payload(report):
    """A small table for ALL stocks, rather than 50 images or raw OHLC rows."""
    fields = ["sessions", "last_date", "last_close", "return_pct",
              "annualized_volatility_pct", "max_drawdown_pct", "trend", "coverage"]
    rows = []
    for stock in report["stocks"]:
        for days in WINDOWS:
            m = stock["windows"][str(days)]
            # Declare columns once to avoid paying for repeated field names in 100 rows.
            rows.append([stock["symbol"], days, *[m[key] for key in fields]])
    return json.dumps({"as_of": report["as_of"], "price_basis": "adjusted daily OHLC",
                       "return_definition": "first-to-last observed close inside each calendar window",
                       "columns": ["symbol", "calendar_days", *fields],
                       "stocks": rows}, separators=(",", ":"), allow_nan=False)


def local_summary(report):
    valid = [s for s in report["stocks"] if s["windows"]["30"]["return_pct"] is not None]
    if not valid:
        return "No usable 30-day price history. Refresh the NIFTY Agent first."
    positive = sum(s["windows"]["30"]["return_pct"] > 0 for s in valid)
    return (f"Calculated from stored prices: {len(valid)} stocks have measurable 30-day returns; "
            f"{positive} are positive. Windows contain trading sessions within 30 or 90 calendar days. "
            "Returns compare the first and last observed close, not a forecast. "
            "Long-term valuation cannot be determined from 90 days of prices.")


class AnalysisAgent:
    def __init__(self, store=None):
        self.store = store or MarketStore()

    def build_report(self, snapshot=None, as_of=None):
        snapshot = snapshot or self.store.load_snapshot()
        if not snapshot:
            raise PilotError("Refresh the NIFTY Agent before running analysis.")
        as_of = as_of or datetime.now(IST)
        stocks = []
        fingerprint = hashlib.sha256()
        for quote in snapshot["quotes"]:
            symbol = quote["symbol"]
            frame = self.store.load_history(symbol)
            fingerprint.update(symbol.encode())
            fingerprint.update(frame.to_csv().encode())
            stocks.append({"symbol": symbol, "company": quote["company"],
                           "windows": {str(days): metrics(frame, days, as_of) for days in WINDOWS}})
        report = {"as_of": as_of.isoformat(), "snapshot_at": snapshot["fetched_at"],
                  "history_fingerprint": fingerprint.hexdigest(), "stocks": stocks,
                  "warnings": snapshot.get("warnings", [])}
        report["local_summary"] = local_summary(report)
        self.save(report)
        return report

    def summarize(self, report, llm):
        prompt = ("Analyze the supplied 30- and 90-calendar-day NIFTY 50 chart metrics. "
                  "Explain trends, breadth, volatility and drawdowns, then compare horizons. "
                  "Use only adequate coverage for comparisons and explicitly flag missing/stale data. "
                  "Annualized volatility uses sample standard deviation of daily returns times sqrt(252); "
                  "a short-window estimate is uncertain. Do not infer earnings, valuation or news. "
                  "No price targets or assured buy/sell calls. Give concrete measured examples.\n"
                  + numeric_payload(report))
        text = llm.complete(prompt, max_tokens=2200)
        # Keep both providers' outputs separately so a UI switch cannot mislabel a summary.
        report.setdefault("llm_summaries", {})[llm.provider] = {
            "text": text, "model": llm.settings.model(llm.provider),
            "created_at": datetime.now(IST).isoformat(),
            "history_fingerprint": report["history_fingerprint"]}
        self.save(report)
        return text

    def summarize_image(self, png, llm):
        return llm.complete("Numeric chart data is unavailable. Describe only what is visibly supported "
                            "by this chart. Read axes/legend; state unreadable labels and uncertainty. "
                            "Do not invent precise values or extrapolate returns.", png=png)

    def save(self, report):
        write_json(self.store.root / "analysis_report.json", report)
