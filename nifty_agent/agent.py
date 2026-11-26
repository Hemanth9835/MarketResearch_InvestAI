"""Fetch real data, mark its age, and save it for the Analysis Agent."""
from datetime import datetime
from io import StringIO
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf

from common.errors import PilotError
from common.storage import MarketStore, read_json, write_json

IST = ZoneInfo("Asia/Kolkata")
CONSTITUENT_URLS = (
    "https://www.niftyindices.com/IndexConstituent/ind_nifty50list.csv",
    "https://nsearchives.nseindia.com/content/indices/ind_nifty50list.csv",
)
PRICE_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


def parse_constituents(text):
    frame = pd.read_csv(StringIO(text))
    required = ["Symbol", "Company Name", "Industry", "Series"]
    if not set(required).issubset(frame.columns):
        raise ValueError("The official constituent CSV has unexpected columns.")
    frame = frame.loc[frame["Series"].eq("EQ"), required].copy()
    if len(frame) != 50 or frame["Symbol"].nunique() != 50:
        raise ValueError("Expected exactly 50 unique equity constituents.")
    if not frame["Symbol"].str.fullmatch(r"[A-Z0-9&_-]+").all():
        raise ValueError("Invalid constituent symbols.")
    frame["ticker"] = frame["Symbol"] + ".NS"
    return frame.sort_values("Symbol").reset_index(drop=True)


def get_constituents(store, now=None, get=requests.get):
    now = now or datetime.now(IST)
    cache = store.root / "constituents.csv"
    meta = read_json(store.root / "constituents_meta.json", {})
    cached = None
    if cache.exists():
        try:
            cached = parse_constituents(cache.read_text(encoding="utf-8"))
        except (ValueError, pd.errors.ParserError):
            pass
    if cached is not None and meta.get("fetched_at", "")[:10] == now.date().isoformat():
        return cached, meta, []
    for url in CONSTITUENT_URLS:
        try:
            response = get(url, timeout=20, headers={"User-Agent": "Mozilla/5.0"})
            response.raise_for_status()
            frame = parse_constituents(response.text)
            frame.drop(columns="ticker").to_csv(cache, index=False)
            meta = {"source": url, "fetched_at": now.isoformat()}
            write_json(store.root / "constituents_meta.json", meta)
            return frame, meta, []
        except (requests.RequestException, ValueError, pd.errors.ParserError):
            continue
    if cached is not None:
        return cached, meta, ["Using a cached constituent list; membership could have changed. Last fetched: "
                              + meta.get("fetched_at", "unknown")]
    raise PilotError("Cannot retrieve the official NIFTY 50 list. Check the connection and retry.")


def extract_ticker(frame, symbol):
    """Handle both yfinance MultiIndex layouts, as well as one flat ticker."""
    if frame is None or frame.empty:
        return pd.DataFrame()
    if isinstance(frame.columns, pd.MultiIndex):
        for level in range(frame.columns.nlevels):
            if symbol in frame.columns.get_level_values(level):
                return frame.xs(symbol, axis=1, level=level).copy()
        return pd.DataFrame()
    return frame.copy()


def clean_prices(frame, *, daily, now):
    if frame.empty or not set(PRICE_COLUMNS).issubset(frame.columns):
        return pd.DataFrame(columns=PRICE_COLUMNS)
    frame = frame[PRICE_COLUMNS].apply(pd.to_numeric, errors="coerce").copy()
    index = pd.DatetimeIndex(pd.to_datetime(frame.index))
    index = index.tz_localize(IST) if index.tz is None else index.tz_convert(IST)
    frame.index = index.normalize().tz_localize(None) if daily else index
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    frame = frame.loc[np.isfinite(frame).all(axis=1)]
    frame = frame.loc[(frame[["Open", "High", "Low", "Close"]] > 0).all(axis=1)
                      & (frame["Volume"] >= 0)
                      & (frame["High"] >= frame[["Open", "Close", "Low"]].max(axis=1))
                      & (frame["Low"] <= frame[["Open", "Close"]].min(axis=1))]
    cutoff = pd.Timestamp(now.date()) if daily else pd.Timestamp(now)
    return frame.loc[frame.index <= cutoff]


def quote_row(company, intraday, daily, now):
    row = {"symbol": company["ticker"], "company": company["Company Name"],
           "industry": company["Industry"], "price": None, "change_pct": None,
           "as_of": None, "status": "Unavailable", "source": "Yahoo Finance / yfinance"}
    if not intraday.empty:
        stamp, price = intraday.index[-1], float(intraday["Close"].iloc[-1])
        row.update(price=price, as_of=stamp.isoformat(),
                   status="Today (delayed)" if stamp.date() == now.date() else "Previous session",
                   price_type="Unadjusted intraday close")
    elif not daily.empty:
        stamp, price = daily.index[-1], float(daily["Close"].iloc[-1])
        row.update(price=price, as_of=stamp.date().isoformat(),
                   status="Today (daily bar)" if stamp.date() == now.date() else "Previous session (daily)",
                   price_type="Adjusted daily close")
    else:
        return row
    previous = daily.loc[daily.index.date < stamp.date(), "Close"]
    if not previous.empty:
        row["change_pct"] = round((price / float(previous.iloc[-1]) - 1) * 100, 4)
    return row


class NiftyAgent:
    def __init__(self, store=None, downloader=None, get=requests.get):
        self.store = store or MarketStore()
        self.downloader = downloader or yf.download
        self.get = get

    def refresh(self, now=None):
        now = now or datetime.now(IST)
        companies, membership, warnings = get_constituents(self.store, now, self.get)
        symbols = companies["ticker"].tolist()
        daily_raw = self._download(symbols, "6mo", "1d", True, warnings)
        intraday_raw = self._download(symbols, "5d", "5m", False, warnings)
        rows, history_refreshed, history_cached = [], [], []
        for company in companies.to_dict("records"):
            symbol = company["ticker"]
            daily = clean_prices(extract_ticker(daily_raw, symbol), daily=True, now=now)
            if not daily.empty:
                self.store.save_history(symbol, daily)
                history_refreshed.append(symbol)
            else:
                daily = self.store.load_history(symbol)
                if not daily.empty:
                    # A previous cache is useful but is never counted as refreshed.
                    daily = clean_prices(daily, daily=True, now=now)
                    history_cached.append(symbol)
                warnings.append(f"{symbol}: daily download unavailable; history may be missing or cached.")
            intraday = clean_prices(extract_ticker(intraday_raw, symbol), daily=False, now=now)
            rows.append(quote_row(company, intraday, daily, now))
        snapshot = {"fetched_at": now.isoformat(), "membership": membership,
                    "quotes": rows, "history_refreshed": history_refreshed,
                    "history_cached": history_cached, "warnings": warnings}
        self.store.save_snapshot(snapshot)
        return snapshot

    def _download(self, symbols, period, interval, adjusted, warnings):
        try:
            return self.downloader(tickers=symbols, period=period, interval=interval,
                                   auto_adjust=adjusted, group_by="ticker", progress=False,
                                   threads=4, timeout=20)
        except Exception:
            warnings.append(f"Yahoo {interval} request failed; available cached daily prices will be used.")
            return pd.DataFrame()

    def summarize(self, snapshot, llm):
        import json
        evidence = [{k: row.get(k) for k in ("symbol", "price", "change_pct", "as_of", "status")}
                    for row in snapshot["quotes"]]
        return llm.complete("Describe this NIFTY 50 snapshot: market breadth, largest measured moves, "
                            "and data freshness. Do not call previous-session prices today's prices. "
                            "Changes use the previous adjusted daily close and may reflect corporate actions. "
                            "Do not give investment recommendations.\n" + json.dumps(evidence))
