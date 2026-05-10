# Stock Price Forecasting with Stacked LSTM

Predicting short-term equity futures prices using deep learning on high-frequency tick data.  
Built as part of the **Python & Machine Learning for Financial Analysis** course (Udemy).

---

## Problem Statement

Can a deep learning model trained on historical intraday price data reliably forecast short-term price movement and trend direction for equity futures?

This project uses 2-minute interval tick data from **E-mini NASDAQ-100 futures (F.US.ENQM22)** to train a Stacked LSTM model, generate 60-minute forward price forecasts, and evaluate prediction accuracy using both RMSE and trend precision score.

---

## Dataset

| Property | Detail |
|---|---|
| Instrument | E-mini NASDAQ-100 Futures (F.US.ENQM22) |
| Interval | 2-minute tick data |
| Size | ~760,000+ rows |
| Features used | Open, High, Low, Close (Last), Volume |
| Source | Historical market data (CSV format) |

---

## Approach

### 1. Preprocessing
- Selected the `Last` (close) price column as the target variable
- Applied **MinMaxScaler** to normalise values to the range `[0, 1]`
- Split data into **70% training / 30% test**
- Engineered **100-step sliding windows** — each input sample is a sequence of 100 consecutive prices used to predict the next price point

### 2. Model Architecture — Stacked LSTM

```
Input Shape: (100, 1)
├── LSTM Layer 1 — 50 units, return_sequences=True
├── LSTM Layer 2 — 50 units, return_sequences=True
├── LSTM Layer 3 — 50 units
└── Dense Layer  — 1 unit (price output)

Loss Function : Mean Squared Error (MSE)
Optimiser     : Adam
Epochs        : 10  |  Batch Size: 64
```

### 3. Evaluation
- Predictions inverse-transformed back to original price scale
- **RMSE** computed separately for training and test sets
- Trend direction classified as `Up`, `Bottom`, or `Flat` based on consecutive price movement
- **Macro Precision Score** computed between actual and predicted trend directions

### 4. Forward Forecasting
- Generated **30-step ahead predictions** (60-minute horizon) using a sliding window autoregressive approach — each predicted value is fed back as input for the next step
- Output includes predicted close price, timestamp, and trend direction per interval

### 5. Technical Indicator — RSI
- Computed **Relative Strength Index (RSI)** from scratch using exponential rolling averages of price gains and losses (window = 100)
- RSI values appended to the final comparison DataFrame as a momentum signal alongside predicted prices

---

## Results

| Metric | Value |
|---|---|

| Trend Precision (macro) | 0.3287690192564652|

> Note: These are computed at runtime and will vary based on training runs.

---

## Output

The final output is a structured DataFrame comparing model predictions against actual market data:

| Column | Description |
|---|---|
| `Date` | Trading date |
| `Time` | 2-minute interval timestamp |
| `Actual Close Price` | Real market close price |
| `Actual Trend` | Observed price direction |
| `Strength (RSI)` | Momentum indicator |
| `Predicted Close Price` | LSTM model output |
| `Predicted Trend` | Model-predicted direction |

---

## Tech Stack

| Library | Usage |
|---|---|
| `Python` | Core language |
| `TensorFlow / Keras` | LSTM model architecture and training |
| `Scikit-learn` | MinMaxScaler, PCA, precision score |
| `Pandas` | Data manipulation and output structuring |
| `NumPy` | Array operations, sliding window construction |
| `Matplotlib` | Actual vs. predicted price visualisation |

---

## How to Run

```bash
# 1. Clone the repo
git clone https://github.com/Kirthivasan223/stock-price-lstm.git
cd stock-price-lstm

# 2. Install dependencies
pip install tensorflow scikit-learn pandas numpy matplotlib

# 3. Add your data file
# Place the tick data CSV in the /data folder and update the file path in the notebook

# 4. Run the notebook
jupyter notebook Predicting_StockPrice_with_SC_data.ipynb
```

---

## Project Structure

```
stock-price-lstm/
│
├── Predicting_StockPrice_with_SC_data.ipynb   # Main notebook
├── data/
│   └── F.US.ENQM22_2min.txt                  # Tick data (add your file here)
├── stockModel.h5                              # Saved trained model (generated on run)
└── README.md
```

---

## Key Learnings

- LSTM networks are well-suited to financial time-series due to their ability to capture long-range sequential dependencies
- Autoregressive multi-step forecasting amplifies prediction error over longer horizons — RMSE on the 60-minute forecast is higher than single-step test RMSE
- RSI computed from raw price data provides a useful momentum signal that complements raw price prediction
- Trend direction (Up/Bottom/Flat) precision is a more interpretable business metric than RMSE for trading use cases

---

*Built by [Kirthivasan Baaskar](https://www.linkedin.com/in/kirthivasan-baaskar-37a6291b4/) · [GitHub](https://github.com/Kirthivasan223)*
