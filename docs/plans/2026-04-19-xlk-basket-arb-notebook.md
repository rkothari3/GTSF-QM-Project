# XLK Basket Spread Analysis — Jupyter Notebook Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a complete Jupyter notebook analyzing statistical arbitrage between XLK ETF and a synthetic basket of its top 10 holdings, plus a PDF report and PowerPoint slide.

**Architecture:** Single notebook (`XLK_Basket_Arb.ipynb`) with 5 sections, each in modular functions. Data flows linearly: download → normalize → construct spread → visualize → model → insights. All visuals saved as PNGs for reuse in report/slide.

**Tech Stack:** Python 3, yfinance, pandas, numpy, matplotlib, seaborn, statsmodels (ADF), python-pptx (slide), nbformat

---

## Task 1: Bootstrap the Notebook File

**Files:**
- Create: `XLK_Basket_Arb.ipynb`

**Step 1: Create the notebook skeleton with all 5 section headers**

Use the `Write` tool to create `XLK_Basket_Arb.ipynb` as a valid nbformat 4 JSON file.

The notebook must contain these cells in order:
1. Markdown — Title + narrative intro (use the verbatim opening line from CLAUDE.md)
2. Code — Imports cell (all libraries in one place)
3. Markdown — "Section 1: Data Collection & Cleaning" explanation
4. Code — Section 1 implementation
5. Markdown — "Section 2: Synthetic ETF & Spread Construction" explanation
6. Code — Section 2 implementation
7. Markdown — "Section 3: EDA & Visualizations" explanation
8. Code — Section 3 implementation (4 plots)
9. Markdown — "Section 4: Statistical Modeling" explanation
10. Code — Section 4 implementation
11. Markdown — "Section 5: Insights & Commentary" explanation
12. Code — Section 5 implementation

**Step 2: Verify it opens**

```bash
jupyter nbconvert --to script XLK_Basket_Arb.ipynb --stdout | head -20
```
Expected: Python code printed without errors.

**Step 3: Commit**

```bash
git add XLK_Basket_Arb.ipynb docs/
git commit -m "chore: scaffold notebook skeleton with 5 section structure"
```

---

## Task 2: Section 1 — Data Collection & Cleaning

**Files:**
- Modify: `XLK_Basket_Arb.ipynb` — Section 1 code cell

**What this section does (teach):**
- `yfinance.download()` fetches OHLCV (Open, High, Low, Close, Volume) data from Yahoo Finance. We use **Close** because it's the price at end of trading day — the most widely used reference for daily strategies.
- **Forward-fill** (`ffill`) fills weekends/holidays where a stock has no data by carrying forward the last known price. This prevents NaN gaps from breaking calculations.
- **Normalize to base 100** means dividing every price by the *first* price in the series and multiplying by 100. This makes all stocks start at 100 so we can compare their performance on the same scale — otherwise NVDA at $900 and CSCO at $50 are hard to compare visually.

**Step 1: Write the Section 1 code cell**

```python
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from statsmodels.tsa.stattools import adfuller
import warnings
warnings.filterwarnings('ignore')

# ── Constants ──────────────────────────────────────────────────────────────────
TICKERS = ['XLK', 'NVDA', 'AAPL', 'MSFT', 'AVGO',
           'MU', 'PLTR', 'AMD', 'CSCO', 'AMAT', 'LRCX']

WEIGHTS = {
    'NVDA': 0.1548, 'AAPL': 0.1361, 'MSFT': 0.1004,
    'AVGO': 0.0536, 'MU': 0.0338, 'PLTR': 0.0297,
    'AMD': 0.0295, 'CSCO': 0.0273, 'AMAT': 0.0241,
    'LRCX': 0.0237
}

HOLDING_TICKERS = list(WEIGHTS.keys())
PERIOD = '2y'

# ── Section 1: Data Collection & Cleaning ─────────────────────────────────────

def download_prices(tickers: list, period: str) -> pd.DataFrame:
    """Download adjusted close prices for all tickers."""
    raw = yf.download(tickers, period=period, auto_adjust=True, progress=False)
    close = raw['Close']
    return close

def clean_prices(df: pd.DataFrame) -> pd.DataFrame:
    """Forward-fill missing values; report any gaps found."""
    missing_before = df.isna().sum()
    df = df.ffill()
    missing_after = df.isna().sum()
    gaps = missing_before[missing_before > 0]
    if not gaps.empty:
        print("Gaps filled (forward-fill):")
        print(gaps)
    else:
        print("No missing values found.")
    return df

def normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize each column to base 100 at the first observation."""
    return (df / df.iloc[0]) * 100

# ── Run Section 1 ──────────────────────────────────────────────────────────────
raw_prices = download_prices(TICKERS, PERIOD)
prices = clean_prices(raw_prices)
normalized = normalize(prices)

print(f"\nDate range: {prices.index[0].date()} → {prices.index[-1].date()}")
print(f"Trading days: {len(prices)}")
print(f"\nFirst 3 rows (normalized):")
print(normalized.head(3).round(2))
```

**Step 2: Verify manually** — Run the cell. Expected:
- "No missing values found." OR a list of filled gaps
- A date range ~2 years ago to today
- ~500 trading days
- First row of normalized prices all showing 100.00

**Step 3: Commit**

```bash
git add XLK_Basket_Arb.ipynb
git commit -m "feat: Section 1 — data download, clean, normalize"
```

---

## Task 3: Section 2 — Synthetic ETF & Spread Construction

**Files:**
- Modify: `XLK_Basket_Arb.ipynb` — Section 2 code cell

**What this section does (teach):**
- A **synthetic asset** is one we construct mathematically rather than buying directly. Here we're building a fake version of XLK by taking a weighted sum of its holdings.
- `synthetic_price = Σ (weight_i × normalized_price_i)` — think of it as a portfolio where we own different % of each stock.
- The **spread** = XLK_normalized − synthetic. If XLK perfectly tracked its holdings, the spread would always be 0. In reality it's not, because:
  - XLK charges a 0.09% annual fee (expense ratio) which slowly drags its price
  - The ETF rebalances periodically, but our weights are a snapshot
  - New stocks can be added/removed (PLTR was added to the S&P 500 and XLK in late 2024)

**Step 1: Write the Section 2 code cell**

```python
# ── Section 2: Synthetic ETF & Spread Construction ────────────────────────────

def compute_synthetic(normalized_df: pd.DataFrame, weights: dict) -> pd.Series:
    """Weighted sum of normalized holdings = synthetic ETF price."""
    synthetic = sum(weights[t] * normalized_df[t] for t in weights)
    synthetic.name = 'Synthetic'
    return synthetic

def compute_spread(xlk_norm: pd.Series, synthetic: pd.Series) -> pd.Series:
    """Spread = XLK_normalized − Synthetic."""
    spread = xlk_norm - synthetic
    spread.name = 'Spread'
    return spread

# ── Run Section 2 ──────────────────────────────────────────────────────────────
xlk_norm = normalized['XLK']
synthetic = compute_synthetic(normalized, WEIGHTS)
spread = compute_spread(xlk_norm, synthetic)

print(f"Spread summary statistics:")
print(spread.describe().round(4))
print(f"\nSpread mean: {spread.mean():.4f}")
print(f"Spread std:  {spread.std():.4f}")
print(f"Spread range: [{spread.min():.4f}, {spread.max():.4f}]")
```

**Step 2: Verify** — Run the cell. Expected:
- Spread mean close to 0 (maybe ±5 units in base-100 space)
- No NaN values

**Step 3: Commit**

```bash
git add XLK_Basket_Arb.ipynb
git commit -m "feat: Section 2 — synthetic ETF construction and spread"
```

---

## Task 4: Section 3 — EDA & Visualizations (4 charts)

**Files:**
- Modify: `XLK_Basket_Arb.ipynb` — Section 3 code cell
- Create: `figures/` directory (plots saved as PNG)

**What this section does (teach):**
- **Rolling mean** = average of the last N days. A 30-day rolling mean smooths out noise so you can see the trend. If the spread's rolling mean keeps drifting away from zero, that's a warning sign — it's not mean-reverting.
- **Rolling std** = standard deviation of the last N days. This measures how "wide" the spread's swings have been recently.
- **Z-score** = (current_value − rolling_mean) / rolling_std. It tells you: "how unusual is this value right now?" A z-score of +2 means the spread is 2 standard deviations above its recent average — an extreme reading that might signal a reversion trade.
- **Correlation heatmap**: Shows how much each pair of stocks moves together. NVDA and AMD might be highly correlated; CSCO and LRCX less so. High correlation among holdings is why the synthetic tracks XLK so well.

**Step 1: Write the Section 3 code cell**

```python
import os
os.makedirs('figures', exist_ok=True)

# ── Section 3: EDA & Visualizations ───────────────────────────────────────────

def compute_rolling_stats(series: pd.Series, window: int = 30):
    """Return rolling mean and std."""
    roll_mean = series.rolling(window).mean()
    roll_std  = series.rolling(window).std()
    return roll_mean, roll_std

def compute_zscore(series: pd.Series, window: int = 30) -> pd.Series:
    """Rolling z-score: (x − mean) / std over a rolling window."""
    roll_mean, roll_std = compute_rolling_stats(series, window)
    z = (series - roll_mean) / roll_std
    z.name = 'Z-Score'
    return z

def plot_xlk_vs_synthetic(xlk: pd.Series, synthetic: pd.Series, save_path: str = None):
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(xlk.index, xlk, label='XLK (normalized)', color='steelblue', linewidth=1.5)
    ax.plot(synthetic.index, synthetic, label='Synthetic Basket', color='darkorange',
            linewidth=1.5, linestyle='--')
    ax.set_title('XLK vs Synthetic Basket — Normalized to Base 100', fontsize=14)
    ax.set_xlabel('Date')
    ax.set_ylabel('Normalized Price (Base = 100)')
    ax.legend()
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    fig.autofmt_xdate()
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    plt.show()

def plot_spread(spread: pd.Series, window: int = 30, save_path: str = None):
    roll_mean, _ = compute_rolling_stats(spread, window)
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(spread.index, spread, label='Spread', color='mediumpurple', linewidth=1, alpha=0.8)
    ax.plot(roll_mean.index, roll_mean, label=f'{window}-day Rolling Mean',
            color='crimson', linewidth=1.5)
    ax.axhline(0, color='black', linestyle=':', linewidth=0.8, alpha=0.5)
    ax.set_title('Spread (XLK − Synthetic) with 30-Day Rolling Mean', fontsize=14)
    ax.set_xlabel('Date')
    ax.set_ylabel('Spread (normalized units)')
    ax.legend()
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    fig.autofmt_xdate()
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    plt.show()

def plot_zscore(zscore: pd.Series, entry: float = 1.5, exit_: float = 0.5,
                save_path: str = None):
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(zscore.index, zscore, color='teal', linewidth=1, label='Z-Score')
    ax.axhline( entry, color='red',   linestyle='--', linewidth=1, label=f'+{entry} entry')
    ax.axhline(-entry, color='red',   linestyle='--', linewidth=1, label=f'-{entry} entry')
    ax.axhline( exit_, color='green', linestyle=':',  linewidth=1, label=f'±{exit_} exit')
    ax.axhline(-exit_, color='green', linestyle=':',  linewidth=1)
    ax.axhline(0, color='black', linestyle=':', linewidth=0.8, alpha=0.4)
    ax.set_title('Rolling 30-Day Z-Score of Spread with Entry/Exit Levels', fontsize=14)
    ax.set_xlabel('Date')
    ax.set_ylabel('Z-Score')
    ax.legend(loc='upper right', fontsize=8)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    fig.autofmt_xdate()
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    plt.show()

def plot_correlation_heatmap(normalized_df: pd.DataFrame, tickers: list,
                              save_path: str = None):
    returns = normalized_df[tickers].pct_change().dropna()
    corr = returns.corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)  # upper triangle
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdYlGn', center=0,
                vmin=-1, vmax=1, ax=ax, mask=False,
                linewidths=0.5, annot_kws={'size': 8})
    ax.set_title('Pairwise Return Correlations — XLK Top 10 Holdings', fontsize=13)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    plt.show()

# ── Run Section 3 ──────────────────────────────────────────────────────────────
zscore = compute_zscore(spread, window=30)

plot_xlk_vs_synthetic(xlk_norm, synthetic,     save_path='figures/plot1_xlk_vs_synthetic.png')
plot_spread(spread, window=30,                  save_path='figures/plot2_spread.png')
plot_zscore(zscore, entry=1.5, exit_=0.5,       save_path='figures/plot3_zscore.png')
plot_correlation_heatmap(normalized, HOLDING_TICKERS,
                          save_path='figures/plot4_corr_heatmap.png')
```

**Step 2: Verify** — Run the cell. Expected:
- 4 plots render without errors
- `figures/` directory contains 4 PNG files
- Z-score plot shows values roughly between -3 and +3

**Step 3: Commit**

```bash
git add XLK_Basket_Arb.ipynb figures/
git commit -m "feat: Section 3 — 4 EDA visualizations with rolling stats and z-score"
```

---

## Task 5: Section 4 — Statistical Modeling

**Files:**
- Modify: `XLK_Basket_Arb.ipynb` — Section 4 code cell

**What this section does (teach):**
- **ADF test (Augmented Dickey-Fuller)**: Tests whether a time series is *stationary* — meaning its mean and variance don't drift over time. The null hypothesis is "the series has a unit root" (i.e., it drifts — NOT stationary). A p-value < 0.05 lets us *reject* that null, meaning the series IS stationary. For our strategy to work, we need the spread to be stationary.
- **Z-score signals**: When |z| > 1.5, the spread is unusually extreme — we enter a trade betting it reverts. When |z| < 0.5, the spread has mostly reverted — we exit.
- **Episode tracking**: We find every time the z-score crosses ±1.5, then count how many days until it crosses back through ∓0.5. This tells us: does the spread actually revert? How fast?
- **Hit rate**: % of episodes where the spread reverted within 30 days. Higher is better.
- **RMSE**: Root Mean Squared Error of the spread around its mean. Lower means the spread stays tighter — more reliable.

**Step 1: Write the Section 4 code cell**

```python
# ── Section 4: Statistical Modeling ───────────────────────────────────────────

def run_adf_test(series: pd.Series) -> dict:
    """Run Augmented Dickey-Fuller test on a series."""
    series_clean = series.dropna()
    result = adfuller(series_clean, autolag='AIC')
    output = {
        'ADF Statistic': result[0],
        'p-value':       result[1],
        'Lags Used':     result[2],
        'Obs Used':      result[3],
        'Critical 1%':   result[4]['1%'],
        'Critical 5%':   result[4]['5%'],
        'Critical 10%':  result[4]['10%'],
        'Stationary?':   result[1] < 0.05,
    }
    return output

def find_episodes(zscore: pd.Series, entry: float = 1.5, exit_: float = 0.5,
                  max_hold: int = 60) -> list:
    """
    Find mean-reversion episodes.
    An episode starts when |z| crosses above `entry`.
    It closes when |z| drops below `exit_`, or after `max_hold` days.
    Returns a list of dicts with: direction, entry_date, close_date,
    days_held, reverted (bool).
    """
    z = zscore.dropna()
    episodes = []
    in_trade = False
    direction = 0
    entry_date = None

    for date, val in z.items():
        if not in_trade:
            if val > entry:
                in_trade, direction, entry_date = True, -1, date  # z high → spread will fall
            elif val < -entry:
                in_trade, direction, entry_date = True,  1, date  # z low → spread will rise
        else:
            days_held = (date - entry_date).days
            exited = (direction == -1 and val < exit_) or (direction == 1 and val > -exit_)
            timed_out = days_held >= max_hold
            if exited or timed_out:
                episodes.append({
                    'direction':  direction,
                    'entry_date': entry_date,
                    'close_date': date,
                    'days_held':  days_held,
                    'reverted':   exited,
                })
                in_trade = False

    return episodes

def summarize_episodes(episodes: list) -> dict:
    if not episodes:
        return {}
    df = pd.DataFrame(episodes)
    hit_rate   = df['reverted'].mean() * 100
    avg_days   = df.loc[df['reverted'], 'days_held'].mean()
    return {
        'total_episodes':   len(df),
        'hit_rate_%':       round(hit_rate, 1),
        'avg_reversion_days': round(avg_days, 1) if not pd.isna(avg_days) else 'N/A',
    }

def compute_rmse(spread: pd.Series) -> float:
    """RMSE of spread around its mean."""
    return float(np.sqrt(((spread - spread.mean()) ** 2).mean()))

# ── Run Section 4 ──────────────────────────────────────────────────────────────
adf_result = run_adf_test(spread)
print("── ADF Test Results ──────────────────────────────")
for k, v in adf_result.items():
    print(f"  {k:<22}: {v}")

episodes  = find_episodes(zscore, entry=1.5, exit_=0.5)
summary   = summarize_episodes(episodes)
rmse      = compute_rmse(spread)

print("\n── Episode Summary ───────────────────────────────")
for k, v in summary.items():
    print(f"  {k:<26}: {v}")
print(f"  {'Spread RMSE':<26}: {rmse:.4f}")
```

**Step 2: Verify** — Run the cell. Expected:
- ADF p-value printed (< 0.05 would confirm stationarity)
- Total episodes > 0
- Hit rate between 50–90%
- Avg reversion days between 5–25

**Step 3: Commit**

```bash
git add XLK_Basket_Arb.ipynb
git commit -m "feat: Section 4 — ADF test, episode tracking, hit rate, RMSE"
```

---

## Task 6: Section 5 — Insights & Commentary

**Files:**
- Modify: `XLK_Basket_Arb.ipynb` — Section 5 markdown + code cell

**What this section does (teach):**
- **Simulation alpha vs. real-world alpha**: In IMC Prosperity 3, the synthetic *was* the ETF by construction — reversion was mathematically guaranteed. In real markets, XLK's price is set by supply/demand on an exchange. The spread *tends* to revert because authorized participants (large banks) exploit any NAV divergence instantly. But it's not guaranteed — if PLTR gets removed from XLK's index, the spread could blow out permanently.
- **Static weights limitation**: We're using April 2026 weights for the entire 2-year lookback. In reality, XLK rebalanced multiple times. PLTR wasn't even in XLK 2 years ago. This makes our synthetic less accurate for older data.

**Step 1: Write Section 5 markdown and annotation code**

The markdown cell content:

> ## Section 5: Insights & Commentary
>
> ### What the numbers tell us
> [Dynamically filled based on ADF result and hit rate from Section 4]
>
> ### Why the spread isn't always zero
> XLK is managed by State Street and tracks the Technology Select Sector Index. Its price on the exchange can temporarily diverge from the true value of its holdings (the NAV) for several reasons...
>
> ### Notable spread events (2024–2026)
> - **PLTR S&P 500 inclusion (Sept 2024)**: PLTR surged on index inclusion; XLK rebalanced to add it, causing a short-term weight mismatch.
> - **NVDA earnings volatility**: NVDA is the largest holding (15.5%). Large NVDA moves can temporarily push the synthetic away from XLK if market makers haven't repriced XLK yet.
> - **Macro sell-offs**: Tech-wide corrections (e.g., tariff uncertainty in early 2025) hit all holdings simultaneously — spread stays stable but XLK itself drops.
>
> ### The Prosperity 3 connection
> *"In simulation, this was guaranteed to revert because the synthetic was the basket. In real markets, it mostly does — but not always, and that gap is the risk."*
>
> ### Limitations
> 1. **Static weights**: We use April 2026 weights for all 2 years. Actual XLK rebalanced 2–4x/year.
> 2. **No transaction costs**: Real trades incur bid-ask spread, borrow costs (for shorting), and market impact.
> 3. **Look-ahead bias**: We know today's weights; a real trader would only know historical weights.

The code cell should print a final summary table combining ADF, hit rate, RMSE:

```python
# ── Section 5: Insights & Final Summary ───────────────────────────────────────

def print_final_summary(adf_result, summary, rmse):
    print("=" * 55)
    print("  XLK Basket Arb — Final Results Summary")
    print("=" * 55)
    stationary = adf_result['Stationary?']
    print(f"  Spread stationary (ADF p < 0.05)?  {'YES ✓' if stationary else 'NO ✗'}")
    print(f"  ADF p-value:                        {adf_result['p-value']:.4f}")
    print(f"  Total signal episodes:              {summary.get('total_episodes', 'N/A')}")
    print(f"  Hit rate (reverted within 60d):     {summary.get('hit_rate_%', 'N/A')}%")
    print(f"  Avg reversion time:                 {summary.get('avg_reversion_days', 'N/A')} days")
    print(f"  Spread RMSE:                        {rmse:.4f}")
    print("=" * 55)

print_final_summary(adf_result, summary, rmse)
```

**Step 2: Verify** — Run the cell. Expected: Clean summary table with real numbers.

**Step 3: Commit**

```bash
git add XLK_Basket_Arb.ipynb
git commit -m "feat: Section 5 — insights, annotations, final summary"
```

---

## Task 7: Polish — Markdown Teaching Cells

**Files:**
- Modify: `XLK_Basket_Arb.ipynb` — all markdown cells

**Step 1: Ensure every section's markdown cell contains:**
- A "What we're doing" paragraph
- A "Key concepts" box (or inline explanations) covering the terms in CLAUDE.md
- A 1-sentence caption **below** each chart

Per CLAUDE.md requirements, confirm:
- [ ] Plot 1 has caption: e.g., *"Both series track closely, but XLK shows a slight downward drift relative to the synthetic over the 2-year period."*
- [ ] Plot 2 has caption: e.g., *"The spread oscillates around zero but has multi-week episodes of positive/negative deviation, suggesting mean-reverting behavior."*
- [ ] Plot 3 has caption: e.g., *"Entry signals (|z| > 1.5) occur N times; the spread typically reverts to the exit band within X days."*
- [ ] Plot 4 has caption: e.g., *"All 10 holdings show positive correlation (>0.4), explaining why the synthetic basket closely tracks XLK."*

**Step 2: Commit**

```bash
git add XLK_Basket_Arb.ipynb
git commit -m "docs: add teaching markdown cells and chart captions throughout"
```

---

## Task 8: Run Full Notebook End-to-End

**Step 1: Clear all outputs and re-run**

```bash
jupyter nbconvert --to notebook --execute --inplace XLK_Basket_Arb.ipynb
```

Expected: Exits with code 0. All cells have output.

**Step 2: Verify figures directory**

```bash
ls figures/
```
Expected: 4 PNG files.

**Step 3: Commit final executed notebook**

```bash
git add XLK_Basket_Arb.ipynb figures/
git commit -m "chore: execute full notebook, capture all outputs"
```

---

## Task 9: Build the PowerPoint Slide

**Files:**
- Create: `XLK_Basket_Slide.pptx`

**What the slide needs (from CLAUDE.md):**
- Title: "XLK vs. Synthetic Basket: Is the Spread Exploitable?"
- Main visual: z-score chart from `figures/plot3_zscore.png`
- Key stat callout: hit rate % and average reversion time
- One-line conclusion

**Step 1: Write `build_slide.py`**

```python
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
import json, re

# Load stats from notebook output (or hardcode after running notebook)
# We'll pass them as arguments or read from a saved JSON

def build_slide(hit_rate, avg_days, adf_pvalue, out_path='XLK_Basket_Slide.pptx'):
    prs = Presentation()
    prs.slide_width  = Inches(13.33)
    prs.slide_height = Inches(7.5)

    blank_layout = prs.slide_layouts[6]  # blank
    slide = prs.slides.add_slide(blank_layout)

    # Background — dark navy
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = RGBColor(0x0D, 0x1B, 0x2A)

    def add_text(slide, text, left, top, width, height, size, bold=False,
                 color=RGBColor(0xFF,0xFF,0xFF), align=PP_ALIGN.LEFT):
        txBox = slide.shapes.add_textbox(Inches(left), Inches(top),
                                          Inches(width), Inches(height))
        tf = txBox.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.alignment = align
        run = p.add_run()
        run.text = text
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = color

    # Title
    add_text(slide, "XLK vs. Synthetic Basket: Is the Spread Exploitable?",
             0.4, 0.2, 12.5, 0.9, size=28, bold=True,
             color=RGBColor(0xFF, 0xD7, 0x00), align=PP_ALIGN.CENTER)

    # Z-score chart image
    slide.shapes.add_picture('figures/plot3_zscore.png',
                              Inches(0.4), Inches(1.2), Inches(8.5), Inches(4.5))

    # Stat callout box
    statbox_left = 9.2
    add_text(slide, "KEY FINDINGS", statbox_left, 1.2, 3.8, 0.5, size=13, bold=True,
             color=RGBColor(0xFF, 0xD7, 0x00))

    add_text(slide, f"Hit Rate\n{hit_rate}%",
             statbox_left, 1.9, 3.8, 1.0, size=26, bold=True,
             color=RGBColor(0x00, 0xFF, 0x88), align=PP_ALIGN.CENTER)

    add_text(slide, f"Avg Reversion\n{avg_days} days",
             statbox_left, 3.1, 3.8, 1.0, size=26, bold=True,
             color=RGBColor(0x00, 0xCC, 0xFF), align=PP_ALIGN.CENTER)

    add_text(slide, f"ADF p-value: {adf_pvalue:.4f}\n(spread is stationary)" if adf_pvalue < 0.05
             else f"ADF p-value: {adf_pvalue:.4f}\n(spread NOT stationary)",
             statbox_left, 4.3, 3.8, 0.8, size=12,
             color=RGBColor(0xCC, 0xCC, 0xCC))

    # Conclusion line
    conclusion = (
        "The XLK–synthetic spread is statistically mean-reverting, "
        f"with a {hit_rate}% hit rate — but static weights and basis risk "
        "limit real-world deployability."
    )
    add_text(slide, conclusion, 0.4, 6.8, 12.5, 0.6, size=11,
             color=RGBColor(0xAA, 0xAA, 0xAA), align=PP_ALIGN.CENTER)

    prs.save(out_path)
    print(f"Slide saved → {out_path}")

# Fill in real numbers after running the notebook
if __name__ == '__main__':
    import sys
    hit_rate  = float(sys.argv[1])   # e.g. 78.3
    avg_days  = float(sys.argv[2])   # e.g. 11.2
    adf_pval  = float(sys.argv[3])   # e.g. 0.0012
    build_slide(hit_rate, avg_days, adf_pval)
```

**Step 2: Install python-pptx if needed**

```bash
pip install python-pptx
```

**Step 3: Run after notebook is executed** (fill in real numbers from Section 4 output)

```bash
python build_slide.py <HIT_RATE> <AVG_DAYS> <ADF_PVALUE>
```

**Step 4: Commit**

```bash
git add build_slide.py XLK_Basket_Slide.pptx
git commit -m "feat: PowerPoint slide with z-score chart and key stats"
```

---

## Execution Order Summary

1. Task 1 — Scaffold notebook
2. Task 2 — Section 1 (data)
3. Task 3 — Section 2 (spread)
4. Task 4 — Section 3 (visualizations)
5. Task 5 — Section 4 (modeling)
6. Task 6 — Section 5 (insights)
7. Task 7 — Polish markdown
8. Task 8 — Full end-to-end run
9. Task 9 — Build slide

> **PDF Report** is produced after the notebook runs. Export each section's markdown summary + 2 visuals (plot1 + plot3) using the verbatim opening line from CLAUDE.md, targeting 1–3 pages. This can be done via Jupyter's built-in export or manually in a word processor.
