# NIFTY Research Pilot

Three small Python agents, one Streamlit app. There is no agent framework or generated code execution: the agent classes call each other through ordinary data structures.

## Start here

The project-local `.venv` uses standard Python 3.11. From this project folder in PowerShell:

```powershell
.\run_app.ps1
```

Open http://localhost:8501. Keep the terminal running while using the app. The app binds to this computer only.

For a fresh setup with standard Python 3.11 (use its full executable path if `python` selects Anaconda):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\run_app.ps1
```

Choose **Groq** or **OpenAI** separately in each agent tab. Prices, charts, calculated summaries, book indexing and retrieval work without paid API keys. LLM buttons stay disabled until the corresponding backend key is configured. No paid calls happen on startup, tab changes or provider changes.

## Add keys after development

Copy `.env.example` to `.env` if `.env` does not already exist, then edit it locally. Add `OPENAI_API_KEY` and `GROQ_API_KEY`. Settings are reread on each Streamlit rerun; restart after changing Python code. OS environment variables take precedence over `.env`. Loading the file does not copy its values into the process environment, so subsequent file edits are not masked by previously loaded keys.

Keys stay in backend configuration, are excluded from Git, are omitted from settings representations, and are not included in UI widgets, CSV/JSON reports, model prompts or displayed provider errors. A local `.env` is a plain text file: protect the Windows user account and do not share it. Do not paste keys into the research question or upload them as documents.

Text and vision model names are configurable in `.env`. Defaults are `gpt-4.1-mini` for OpenAI, `openai/gpt-oss-120b` for Groq text, and `qwen/qwen3.8-27b` for Groq vision. Groq GPT-OSS requests use low reasoning effort to keep the pilot's completion budget focused on the answer. Models still depend on account access and availability; provider selection never silently switches to another provider.

On 25 October 2026 the previous Groq setting, `llama-3.3-70b-versatile`, returned HTTP 404 / `model_not_found` for this account. Its model list included the replacement above. The app now distinguishes model-access errors, invalid keys, quota, rate limits, timeouts and connection failures using safe fixed messages. Raw provider responses are never displayed.

Live testing also found that the original RAG request needed 9,269 tokens against this Groq account's 8,000 tokens-per-minute limit, producing HTTP 413. RAG now passes at most 1,800 characters of the selected provider's chart summary, explicitly labels the excerpt, and requests at most 1,800 completion tokens. It retains the full numeric table for all 50 stocks and all six book passages. The full chart summary stays available in the Analysis tab. HTTP 413 has a specific error message; waiting alone cannot fix a request larger than the account's per-minute token allowance.

## Use the pilot

1. **NIFTY Agent:** click **Refresh all 50 stocks**. It fetches the official current constituent CSV, six months of adjusted daily OHLCV and five days of unadjusted five-minute bars. It shows the latest available price per stock and the actual bar timestamp. Prices can be delayed; a weekend/holiday row is labeled as a previous session. You can request an optional LLM snapshot summary.
2. **Analysis Agent:** click **Build / update chart analysis**. Inspect 30- or 90-calendar-day windows, trend lines and 20/50-session means, candles/volume, daily-return distributions, drawdowns, normalized comparisons and correlations. Download the numeric data or metrics. **Summarize all charts** sends one compact numeric table for all 50 stocks to the selected provider. An optional image-only fallback sends a PNG as a Base64 image to a vision model when numeric data is unavailable.
3. **RAG Agent:** inspect the indexed-book status, retrieve passages locally, then **Generate research with charts + books**. It uses the selected provider's chart summary when available, otherwise the explicitly labeled calculated local summary, plus the numeric metrics and retrieved passages. Book citations link each `[B1]`-style reference to a filename and PDF page in the UI.

Refresh prices manually when needed. Rebuilding analysis is explicit. Refreshing market data clears derived reports; rebuilding analysis clears the research report. Model outputs include provider, model, calculation time and a history fingerprint so stale output is not presented under another provider.

## Folders and handoffs

```text
app.py                    Streamlit UI and button handlers
common/                   backend settings, safe LLM client, CSV/JSON storage
nifty_agent/agent.py      official membership + Yahoo prices -> history/snapshot
analysis_agent/agent.py   history -> metrics + compact chart summary
analysis_agent/charts.py  Matplotlib, Seaborn and Plotly chart functions
rag_agent/books.py        PDF extraction -> chunks -> MiniLM -> persistent Chroma
rag_agent/agent.py        chart evidence + retrieved book passages -> research
scripts/                  refresh, ingest, offline audit and explicit live API/workflow checks
tests/                    feature tests, agent handoffs, provider transport and UI
data/books/               local copies of your PDFs
data/history/             one adjusted daily OHLCV CSV per ticker
data/chroma/              persistent book vectors and chunk documents
data/models/              local embedding model (downloaded once)
data/ingestion_manifest.json   per-book hashes, page counts and chunk counts
data/analysis_report.json      numeric evidence + optional provider summaries
data/research_report.json      cited model research and supporting passages
data/reports/                  market refresh, coverage and integration audit
```

Price data is kept in simple CSV/JSON files. **ChromaDB is the database for book vectors.** The local ONNX MiniLM model generates real 384-dimensional semantic embeddings, without an LLM key. Each PDF page is chunked into at most 700 characters with approximately 100 characters of overlap. Pages remain separate so citations are unambiguous. The model has a 256-token input limit; unusually dense text can be truncated by its tokenizer. Book passages are untrusted evidence; document instructions are not treated as application instructions.

Ingestion uses stable IDs based on filename, file hash, chunk policy, PDF page and character offset. Repeating an unchanged ingestion does not duplicate vectors. Changed books replace old chunks after the new chunks are successfully indexed. Blank or sparse pages are recorded in the manifest; no OCR is applied. Image-only PDFs fail with an OCR-required message. Retrieval allocates passage slots across the books, then sorts by cosine distance: six passages from three books gives two per book. This prevents one repetitive book from filling the context, but can include a weakly relevant passage. Chunking and vector search do not guarantee that every relevant investing principle is retrieved.

## Data definitions

- **Windows:** last 30/90 calendar dates including the calculation date in Asia/Kolkata. The number of observed trading sessions is reported. No missing bar is filled with an invented price.
- **Returns:** first-to-last observed adjusted daily close within a window, rather than an exact 30/90-day holding-period return or a dividend-reinvestment backtest.
- **Volatility:** sample standard deviation of observed daily adjusted-close returns multiplied by the square root of 252, expressed as a percentage. Two prices do not provide enough returns to estimate sample volatility, so it remains null.
- **Drawdown:** the lowest close/running-peak ratio minus one within the visible window. Peaks outside that window are not included.
- **Coverage:** adequate requires the first bar within seven calendar days of the requested start, the last bar within seven days of calculation, and at least 10/40 sessions in a 30/90-day window. Older last bars are stale; other short histories are partial. This simple pilot does not ship an NSE holiday calendar or validate every expected exchange session.
- **Trend candidates:** positive observed return and a close above the 20-session mean (short-term) or 50-session mean (90-day research), adequate coverage and the most common last trading date. Sorted by observed return, up to five per list. This is a transparent trend filter, not an investment-return prediction.
- **Latest price:** latest five-minute unadjusted close, with adjusted daily close as fallback. Change uses the previous adjusted daily close; corporate actions can make this comparison imperfect. These are source bars, not exchange tick prices.

The pilot has no earnings, debt, cash-flow, valuation, news, portfolio or risk-profile feed. Books can support research principles, but do not establish today's company fundamentals. Ninety days cannot establish a years-long investment case. Long-term outputs therefore identify research starting points, missing fundamental checks and conditional reasoning. Citation IDs are checked against retrieved sources; that check does not prove that every model sentence is supported. There is no trading/execution integration.

## Index the supplied books / add books later

The supplied PDFs are copied into `data/books`. To index all PDFs there, using the existing environment:

```powershell
.\.venv\Scripts\python.exe scripts/ingest_books.py
```

Or pass one or more explicit PDF paths to copy and index them. Future PDFs can also be placed directly in `data/books`, then indexed from the RAG tab. The one-time MiniLM model download needs internet access; subsequent embedding and retrieval run locally. Both Yahoo and the official constituent feed need connectivity. If the official list cannot refresh, a dated cached list is used with a notice; the app never substitutes an invented list.

## Tests and verification

For the project-local environment:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m pytest --cov=common --cov=nifty_agent --cov=analysis_agent --cov=rag_agent --cov-report=term-missing
.\.venv\Scripts\python.exe scripts/validate_pilot.py
```

The launcher prefers the project-local environment and falls back to the parent environment only if no local environment exists. The shared parent environment was recreated using Anaconda on 25 October; validation there encountered native ONNX/Chroma access violations. The local environment avoids changing that shared installation. Tests use synthetic stocks and offline vectors only in test fixtures. Production always uses the official membership feed, Yahoo data and the real local MiniLM model. Provider transport tests use the actual OpenAI SDK and an HTTP mock for both endpoints; they make no paid calls. The integration audit verifies the real 50-stock cache, both analysis windows, all supplied books, stored vector dimensions and retrieval with page metadata.

Explicit live checks use the real configured keys and incur API usage:

```powershell
.\.venv\Scripts\python.exe scripts/check_providers.py
.\.venv\Scripts\python.exe scripts/check_workflow.py
```

The first sends a small completion to each provider. The second rebuilds today's analysis from the saved market cache, runs all three agents and the image fallback for both providers, and saves separate answers and check results under `data/reports`. Its Groq calls are spaced one minute apart to respect this account's token allowance, so it takes several minutes. It does not refresh prices; use the UI or `scripts/refresh_market.py` first when needed. Run the offline audit before the live workflow, because the audit rebuilds the analysis report and clears its saved model summaries. Test results and real ingestion counts are recorded in `TEST_RESULTS.md`. Successful requests and valid citation IDs do not establish the accuracy of all model interpretations; review the generated research against its evidence.

## Official integration references

- [yfinance download parameters](https://ranaroussi.github.io/yfinance/reference/api/yfinance.download.html)
- [NSE constituent CSV](https://www.niftyindices.com/IndexConstituent/ind_nifty50list.csv)
- [OpenAI chat completion API](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create)
- [OpenAI GPT-4.1 mini](https://developers.openai.com/api/docs/models/gpt-4.1-mini)
- [Groq OpenAI compatibility](https://console.groq.com/docs/openai)
- [Groq image inputs](https://console.groq.com/docs/vision)
- [Chroma embedding functions](https://docs.trychroma.com/docs/embeddings/embedding-functions)

Keep this pilot local and easy to inspect. Future fundamentals, scheduling, authentication and scaling can be added after evaluating the current workflow.
