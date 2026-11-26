# Restart and provider fixes - 25 October 2026 (Asia/Kolkata)

## Confirmed causes and fixes

1. **Groq model access:** a live text request using `llama-3.3-70b-versatile` returned HTTP **404**, code **`model_not_found`**. The authenticated model list excluded that model and included `openai/gpt-oss-120b`. The backend `.env` model and code/example defaults now use the available replacement. API key values were preserved. OpenAI's initial live check succeeded.
2. **Groq request size:** the original combined RAG request returned HTTP **413**, code **`rate_limit_exceeded`**, reporting **9,269 requested tokens versus an 8,000 TPM limit**. The RAG context now excerpts at most 1,800 characters of the redundant chart summary and caps completion tokens at 1,800. All 50 stocks' numeric evidence and all six retrieved passages are retained. The prompt requests an answer within 600 words with inline citations. The complete chart summary remains stored separately.
3. **Shared Python runtime:** the parent `.venv/pyvenv.cfg` identified Anaconda Python 3.11.4. Full tests and the real database audit encountered native access violations in ONNX/Chroma under that runtime. A project-local `.venv` was created with the installed standard **Python 3.11.9**, and the pinned requirements were installed there. The same database audit and complete suite then passed. The existing launcher already prefers this local environment; the shared environment was preserved.

Settings now reread `.env` without mutating `os.environ`, so file edits are not masked by keys loaded on an earlier rerun. Explicit OS variables still take precedence. Provider errors now distinguish authentication, permission, unavailable models, quota, rate limits, oversized requests, timeout, connection and service errors using fixed safe messages. Groq GPT-OSS uses low reasoning effort. Citation validation accepts grouped references such as `[B1, B2]` and rejects unknown IDs within them.

## Final automated regression suite

**54 passed, 0 failed in 58.00 seconds.**

- Overall statement coverage: **94.34%**.
- Agent/shared-backend statement coverage: **98.25%**.
- Shared configuration and LLM client: **100%** statement coverage.
- All chart functions: **100%** statement coverage.
- `pip check`: **no broken requirements** in the new local environment.

```powershell
.\.venv\Scripts\python.exe -m pytest -q --cov=common --cov=nifty_agent --cov=analysis_agent --cov=rag_agent --cov=app --cov-report=term-missing --cov-report=json:data/reports/coverage.json --junitxml=data/reports/unit_tests.xml
```

New regression checks cover changing backend keys/models between reruns, explicit OS precedence, safe actionable provider errors (including 404, 413 and 429), GPT-OSS request options, explicit provider-check behavior, UI error/retry handling, grouped citation validation, and reduced RAG context retaining all 100 stock/window rows and six source passages.

## Real-data and UI verification

- Market refresh at **12:29 IST**: **50 constituents, 50 quotes, 50 refreshed histories**, no cached-history fallback and no data notices.
- Local integration audit at **12:43 IST**: **all 10 checks passed**, including all three books, **4,735 real 384-dimensional vectors**, matching source hashes/counts, and retrieval with valid PDF page metadata.
- Actual-data Streamlit AppTest: **three tabs, 50 quote rows, configured model buttons enabled, independent provider selection**, no rendered errors/exceptions, and **zero model calls on startup/provider switching**.
- Restarted Streamlit using the local environment; `http://127.0.0.1:8501/_stcore/health` returned **`ok`**.

## Live provider verification

Both configured keys passed explicit small completions. Full live workflow checks use the real stock cache and retrieved passages from all three books. Separate answers are saved as `data/reports/live_<provider>_<step>.json`; the combined status is in `data/reports/live_workflow_checks.json`.

**All eight full-workflow live checks passed:** snapshot summary, chart summary, cited RAG research and image-only chart interpretation for **both OpenAI and Groq**. Both research results included valid citations to the retrieved passages. The live test runner spaces Groq calls one minute apart to respect the verified account's token allowance. Users can still encounter a 429 when issuing several large requests in one minute; the app now identifies that condition and asks them to wait.

An exact-value scan of 49 source, documentation, report and server-log files found **zero configured API key values**. Backend key fields remained in `.env` and were not included in the check output.

Request success and valid citation IDs do not establish semantic accuracy for every model statement. Review generated research against its numeric evidence and book excerpts.

---

# Previous baseline - 24 October 2026 (Asia/Kolkata)

The following records the original development baseline. Its statement that live API checks were pending is historical and superseded by the 25 October results above.

## Final automated suite

**34 passed, 0 failed.** Final run: 59.06 seconds on Python 3.11.9 / Windows.

- Overall statement coverage, including Streamlit: **93%**.
- Agent and shared-backend statement coverage: **98.16%**.
- Chart functions: **100%** statement coverage.
- Streamlit entry point: **80%** statement coverage; backend LLM behavior is tested separately.
- Dependency validation: `pip check` reported no broken requirements.

Executed command using the existing parent virtual environment:

```powershell
..\.venv\Scripts\python.exe -m pytest -q --cov=common --cov=nifty_agent --cov=analysis_agent --cov=rag_agent --cov=app --cov-report=term-missing --cov-report=json:data/reports/coverage.json --junitxml=data/reports/unit_tests.xml
```

Machine-readable results are in `data/reports/unit_tests.xml` and `data/reports/coverage.json`.

## Incremental checks

1. NIFTY and shared-backend tests passed before Analysis Agent development: **15 tests**.
2. Analysis tests and NIFTY integration passed before RAG development: **21 tests** in the combined suite.
3. Initial RAG tests passed before UI integration: **6 tests**, including real local Chroma persistence with offline test embeddings.
4. Final integration added provider-constructor checks, balanced retrieval across three books, full three-agent workflows for both providers, and Streamlit UI tests: **34 tests** in total.

Tests cover constituent validation, cached membership, malformed prices, timestamp labeling, both Yahoo MultiIndex layouts, missing tickers, partial-download fallback, CSV/JSON persistence, calendar windows, known returns/volatility/drawdowns, stale/partial history, all six chart styles, numeric-first model input, Base64 image transport, safe key/error handling, page-aware PDF extraction, idempotent ingestion, changed-book replacement, persistent retrieval, citation-ID validation and stale report rejection.

The full workflow tests use the real OpenAI SDK against an HTTP mock for each provider's endpoint: NIFTY snapshot -> analysis metrics -> chart summary -> book retrieval -> cited RAG answer. They do not make paid API calls. Synthetic stocks and test vectors are confined to test fixtures.

## Actual market-data integration

Live fetch completed at **23:11 IST on 24 October 2026**:

- Official NIFTY constituent CSV: **50 unique equities**.
- Latest available Yahoo quotes: **50 / 50**.
- Six-month adjusted daily history saved: **50 / 50**.
- Missing-history notices: **0**.
- The latest quote bars were from **23 October 2026**, labeled as previous-session values.
- Analysis generated both 30- and 90-calendar-day metrics for every stock; all 50 had adequate 90-day coverage at verification.

The CSV files retain the observed history. The UI does not create weekend/holiday bars or present previous-session prices as current-day prices. The compact all-stock numeric LLM payload measured approximately **10,255 characters**, rather than sending 50 chart images.

## Actual PDF ingestion and vector database

| Supplied book | PDF pages | Stored chunks / vectors |
| --- | ---: | ---: |
| Common Stocks and Uncommon Profits - Philip A. Fisher | 321 | 1,304 |
| One Up on Wall Street - Peter Lynch | 349 | 1,080 |
| The Intelligent Investor | 641 | 2,351 |
| **Total** | **1,311** | **4,735** |

The vectors were generated with the real local ONNX `all-MiniLM-L6-v2` model, dimension **384**, and persisted in `data/chroma`. The source PDFs are copied into `data/books`. File hashes, extraction counts, sparse-page lists and chunk counts are saved in `data/ingestion_manifest.json`.

The local integration audit passed all ten checks at **23:37 IST**. It verified the 50-stock cache, both analysis windows, source hashes and chunk counts for every book, stored vector dimensions, database/manifest count agreement, and semantic retrieval with valid source and PDF page metadata for each book.

An actual second ingestion detected all three unchanged books as already indexed. The database stayed at **4,735 vectors**. Balanced retrieval after that run returned passages from all three supplied books. No paid key was needed for ingestion or retrieval.

## UI verification

Streamlit was started on `http://127.0.0.1:8501`. Browser inspection confirmed the three agent tabs, independent provider selectors, 50-stock counts, previous-session quote labels, numeric chart controls, three-book / 4,735-vector status and locally retrieved passages. The final server was restarted after code changes. Automated UI tests also checked both chart windows, candles, report generation, disabled unconfigured LLM buttons, independent provider selection and invalidation of derived reports after a market refresh.

## Pending after keys are supplied

**No live Groq or OpenAI completion has been run.** Authentication, account-specific model access, quotas, actual vision interpretation, groundedness and quality of generated investment research still need live checks. Mock transport success does not establish those capabilities. The backend `.env` is prepared with empty key fields; the UI has no key-entry widget.

Book citations are checked for valid retrieved IDs, not for full semantic entailment. Sparse pages and image content are not OCR-processed. Ninety days of prices plus general investing books cannot establish a long-term valuation, so long-term output is restricted to research candidates and missing fundamental checks.
