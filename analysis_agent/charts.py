"""A few legible chart styles, all with inspectable numeric source data."""
from io import BytesIO

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import plotly.graph_objects as go
import seaborn as sns
from plotly.subplots import make_subplots

from analysis_agent.agent import price_window


def trend_chart(frame, symbol, days, as_of):
    window = price_window(frame, days, as_of)
    fig = go.Figure()
    for name, series in [("Adjusted close", window.get("Close", pd.Series(dtype=float))),
                         ("20-session mean", frame.get("Close", pd.Series(dtype=float)).rolling(20).mean()),
                         ("50-session mean", frame.get("Close", pd.Series(dtype=float)).rolling(50).mean())]:
        series = series.reindex(window.index)
        fig.add_trace(go.Scatter(x=window.index, y=series, mode="lines", name=name))
    fig.update_layout(title=f"{symbol} | {days} calendar days", yaxis_title="Adjusted price (INR)",
                      xaxis_title="Session date", template="plotly_white", height=400,
                      legend=dict(orientation="h", y=-0.25))
    return fig


def candle_volume_chart(frame, symbol, days, as_of):
    window = price_window(frame, days, as_of)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[.75, .25], vertical_spacing=.06)
    if not window.empty:
        fig.add_trace(go.Candlestick(x=window.index, open=window.Open, high=window.High,
                                    low=window.Low, close=window.Close, name="Adjusted OHLC"), row=1, col=1)
        fig.add_trace(go.Bar(x=window.index, y=window.Volume, name="Volume", marker_color="#73A9AD"), row=2, col=1)
    fig.update_layout(title=f"{symbol} | candles and volume", xaxis_rangeslider_visible=False,
                      height=500, template="plotly_white")
    fig.update_yaxes(title_text="INR", row=1, col=1)
    fig.update_yaxes(title_text="Shares", row=2, col=1)
    return fig


def return_distribution(frame, days, as_of):
    window = price_window(frame, days, as_of)
    returns = window["Close"].pct_change(fill_method=None).dropna() * 100 if not window.empty else pd.Series(dtype=float)
    fig, ax = plt.subplots(figsize=(8, 3.6), layout="constrained")
    if len(returns):
        sns.histplot(returns, bins=min(15, max(3, len(returns) // 3)), ax=ax, color="#007F73")
    ax.set(title="Distribution of observed daily returns", xlabel="Daily adjusted-close return (%)", ylabel="Sessions")
    ax.axvline(0, color="#555555", linewidth=.8)
    return fig


def drawdown_chart(frame, days, as_of):
    window = price_window(frame, days, as_of)
    fig, ax = plt.subplots(figsize=(8, 3.6), layout="constrained")
    if not window.empty:
        drawdown = (window.Close / window.Close.cummax() - 1) * 100
        ax.fill_between(window.index, drawdown, color="#C44E52", alpha=.35)
        ax.plot(window.index, drawdown, color="#A43239", linewidth=1.2)
    ax.set(title="Drawdown from the running peak within this window", xlabel="Session date", ylabel="Drawdown (%)")
    fig.autofmt_xdate()
    return fig


def comparison_chart(histories, days, as_of):
    fig = go.Figure()
    for symbol, frame in histories.items():
        window = price_window(frame, days, as_of)
        if not window.empty:
            fig.add_trace(go.Scatter(x=window.index, y=window.Close / window.Close.iloc[0] * 100,
                                     mode="lines", name=symbol))
    fig.update_layout(title="Price comparison | first observed close = 100",
                      xaxis_title="Session date", yaxis_title="Normalized adjusted close",
                      template="plotly_white", height=400)
    return fig


def correlation_heatmap(histories, days, as_of):
    series = {symbol: price_window(frame, days, as_of)["Close"].pct_change(fill_method=None)
              for symbol, frame in histories.items() if not frame.empty}
    returns = pd.DataFrame(series)
    # Only paired observed sessions; no forward-fill of missing prices.
    correlation = returns.corr(min_periods=10)
    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    if len(correlation) and correlation.notna().any().any():
        sns.heatmap(correlation, vmin=-1, vmax=1, cmap="vlag", annot=True,
                    fmt=".2f", ax=ax, cbar_kws={"label": "Pearson correlation"})
    else:
        ax.text(.5, .5, "Need at least 10 paired returns", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("Daily return correlation | selected stocks")
    return fig


def figure_png(figure):
    buffer = BytesIO()
    figure.savefig(buffer, format="png", dpi=110, bbox_inches="tight")
    return buffer.getvalue()
