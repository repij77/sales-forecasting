# Store Sales Forecasting

Forecasting daily sales 16 days ahead for 54 grocery stores and 33 product families in Ecuador, and checking that the model beats simple baselines in **four different time periods**, not just one.

![Actual vs predicted total sales](reports/figures/actual_vs_predicted.png)

## Business problem

Stores must decide how much to order before they know how much they will sell. Ordering too much leads to waste, ordering too little leads to empty shelves. The goal is a daily forecast for every store and product family that is more accurate than using recent averages.

## Data

[Store Sales: Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting) from Kaggle: 3 million rows of daily sales (January 2013 to August 2017), with promotions, store details, holidays and oil prices.

The data is not included in this repository. See [How to run](#how-to-run).

## Approach

| Step | What was done | Why |
| --- | --- | --- |
| Cleaning | Added the missing December 25 dates with zero sales. Filled missing oil prices with the last known price | Lag features need a complete calendar. Interpolation would use future prices |
| Training period | Used data from August 2015 onward | Many families show long runs of zero sales before mid 2015, most likely because sales were not recorded |
| Baselines | Average of the last 28 days, and average of the same weekday over the last 4 weeks | A model is only useful if it beats a simple rule |
| Lag features | Sales from 16, 21, 28, 35 and 42 days ago, plus 7 and 28 day rolling averages | Every lag is at least 16 days old, so no future sales leak into the forecast |
| Other features | Weekday, month, days since payday, holiday type, promotions, store details, oil price | They explain changes that past sales cannot |
| Model | One LightGBM model for all 1,782 store and family series, trained on log sales | Learns shared patterns and handles categories and missing values |
| Backtesting | Retrained and tested on 4 consecutive 16 day windows | Shows the result does not depend on one lucky period |

## Results

Lower is better. **WAPE** is the total error as a share of total sales. **RMSLE** measures relative error, so small families count as much as large ones.

| Test window starts | Model RMSLE | 28 day average | Weekday average | Model WAPE | 28 day average | Weekday average |
| --- | --- | --- | --- | --- | --- | --- |
| 2017-06-13 | **0.390** | 0.480 | 0.445 | **0.122** | 0.250 | 0.149 |
| 2017-06-29 | **0.385** | 0.459 | 0.425 | **0.113** | 0.246 | 0.135 |
| 2017-07-15 | **0.400** | 0.469 | 0.443 | **0.132** | 0.223 | 0.135 |
| 2017-07-31 | **0.403** | 0.522 | 0.531 | **0.147** | 0.208 | 0.176 |
| **Average** | **0.394** | 0.482 | 0.461 | **0.128** | 0.232 | 0.149 |

**Key findings**

* The model beats both baselines in all 4 windows. On average, error is about 14% lower than the best baseline on both metrics.
* The gain is not always large. In the July 15 window, WAPE was 0.132 against 0.135 for the weekday average.
* The 7 day rolling average is by far the most used feature. The recent sales level explains most of the difference between series.
* CLEANING is the weakest large family: about 8% of sales but 12% of total error in the last window.

## Limitations

* Sales on August 12 and 13, 2017 were overpredicted by 15% to 18%. This was the weekend after a transferred national holiday, and the model has no long weekend feature.
* The sales peak around payday (July 31 to August 2) was underpredicted by 7% to 10%.
* BABY CARE and BOOKS have short sales histories, so their forecasts are less reliable.
* Model settings were not tuned.

## Repository structure

```
sales-forecasting/
├── notebook/forecast.ipynb      # full analysis, from cleaning to error analysis
├── reports/figures/             # chart used in this README
├── requirements.txt
└── README.md
```

## How to run

1. Download the data from the [Kaggle competition page](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data) and extract the CSV files into a `data/` folder.
2. Install the packages and open the notebook:

```bash
pip install -r requirements.txt
cd notebook
jupyter notebook forecast.ipynb
```

## Next steps

* Tune the model settings using the backtest windows
* Test a long weekend feature on more holiday periods
* Compare LightGBM with XGBoost
