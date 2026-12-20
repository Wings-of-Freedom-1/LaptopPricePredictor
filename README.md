# Laptop Price Predictor // Valuation Engine

Predicts the retail price (EUR) of a laptop from its specs, and explains the estimate in a dashboard.

## What the model does

`train.py` builds one end-to-end scikit-learn `Pipeline`:

1. **`LaptopFeatures`** (`laptop_price/features.py`): cleans the raw columns (a missing GPU means integrated graphics) and adds hardware features: CPU tier, GPU score, dedicated-GPU flag, log RAM, log storage, premium-brand flag and a performance index. They come from hardware knowledge, never from prices, so nothing leaks from the target.
2. **`ColumnTransformer`**: median-impute + scale numerics; mode-impute + one-hot categoricals (rare levels grouped).
3. **`TransformedTargetRegressor`**: learns `log(price)`, because prices are right-skewed.
4. **Regressor chosen by search**: one `RandomizedSearchCV` (72 candidates × 5-fold CV) compares Ridge, Random Forest, Extra Trees, Gradient Boosting, HistGradientBoosting and a Ridge + Gradient Boosting voting ensemble, each with its own hyperparameter space.

The winner is scored once on a **held-out 20% test set** that the search never saw. Then:

- **90% prediction interval** from out-of-fold CV residuals (split-conformal style), with its coverage checked on the test set.
- **Permutation importance** on the test set.
- **Baseline** (the project's original Random Forest) retrained on the same split, for a fair comparison.

## Results (held-out test set, 420 laptops)

The data is split first: 80% train / 20% test, `random_state=42`, stratified on 5 price bands.

| Metric | Upgraded pipeline | Original model | Dummy (median guess) |
|---|---|---|---|
| R² | **0.893** | 0.857 | −0.096 |
| MAE | **€203** | €229 | €675 |
| RMSE | **€308** | €356 | €986 |
| MAPE | **16.9%** | 19.4% | 58.7% |
| 90% interval coverage | 90.7% | – | – |

Best model: Voting ensemble (Ridge + Gradient Boosting). CV RMSE €330 ± 31 (72 settings × 5 folds = 360 fits).

Reload the saved Pipeline and predict a new laptop: `python predict.py` (`--check` re-scores the test set). See **VIVA_GUIDE.md** for a walkthrough of every step.

## Dashboard

`index.html` is served by the FastAPI app in `api/index.py`. Every number in it comes from the model, its saved metrics, or the dataset:

- **Estimated fair value** with the 90% interval, and the same laptop as new / refurbished.
- **Value weights** per component: how much the price drops when that one part is swapped for a reference laptop's part (new Lenovo IdeaPad, Core i5, integrated graphics, 8 GB, 512 GB SSD, 15.6").
- **Market position**, **pricing distribution** and **closest real listings** from the dataset.
- **Price vs. memory** what-if curve.
- **Model lab**: test metrics vs baseline, pipeline, CV leaderboard, predicted vs actual, feature importance.

**Currency picker** (header): the model predicts in euros, and every price on the page can be shown in EUR, USD, PKR, INR, GBP, AED, SAR and 11 more. The page loads live rates from open.er-api.com and falls back to built-in December 2026 reference rates (ECB; State Bank of Pakistan for PKR) when offline. The choice is remembered.

**Live market signals (eBay):** compares the estimate with live eBay asking prices for the same spec through eBay's official Browse API. It needs a free key:

1. Sign up at [developer.ebay.com](https://developer.ebay.com) and create an application keyset. Use the **Production** keyset.
2. Copy its **App ID (Client ID)** and **Cert ID (Client Secret)**.
3. Paste both into the *Live market signals* panel and click **Connect eBay**, or copy `.env.example` to `.env` and fill it in.

The keys stay on your computer, in `.env`, which git ignores. The panel searches eBay's laptop category for the brand, model, CPU, GPU and RAM, falling back to fewer terms if there are fewer than 5 matches. It shows the median asking price, the middle 50% range, how far the model's estimate is from it, and the 3 listings closest to the median. These are asking prices of active listings, not sold prices. Value over time and time to sell would need dated sold prices, which neither the dataset nor the public eBay API provides, so those two lines stay empty.

## Run it

**Easiest:** install [Python 3.12+](https://www.python.org/downloads/) (tick "Add Python to PATH"), then double-click:

- **`run.bat`** (Windows) or **`run.sh`** (Mac/Linux): starts the dashboard and opens it in your browser.
- **`train-and-run.bat`**: trains a fresh model first, then starts the dashboard.

The first launch creates a `.venv` and installs the packages (needs internet, a few minutes). After that it starts in seconds. The launcher also **trains automatically** when there is no model yet, when `data/laptops.csv` has changed since the last training, or when the saved model can't be loaded by the installed scikit-learn.

**Retrain from the dashboard:** Model lab → *Retrain the model* → pick Quick (20 settings, ~1 min) or Full (72 settings, ~3 min). Progress streams live, and the new model and its test scores replace the old ones when it finishes, with no restart needed.

Manual commands, if you prefer:

```bash
python run.py              # same as run.bat; add --retrain, --port 8080, --no-browser
python train.py            # train only (N_ITER=20 for a quicker search)
uvicorn api.index:app      # serve only
```

## Deploy on Vercel

The project deploys to Vercel as is (FastAPI preset, entrypoint `app.py`). The `.bat`/`.sh` files are only for running on your own computer and are ignored there.

1. Push the project to GitHub (or use `npx vercel` from the folder).
2. On [vercel.com/new](https://vercel.com/new), import the repository and click **Deploy**. No build settings are needed: Vercel installs `requirements.txt`, uses Python 3.13 from `.python-version`, and serves the dashboard at your project URL.
3. Optional, for live eBay prices: in *Project → Settings → Environment Variables*, add `EBAY_CLIENT_ID`, `EBAY_CLIENT_SECRET` and optionally `EBAY_MARKETPLACE`, then redeploy.

On Vercel:

- The bundled, fully tuned model in `model/` is served. Bundle size is about 265 MB of Vercel's 500 MB Python limit.
- **Retrain** offers a *Cloud* mode (12 settings × 5-fold CV, ~1–1.5 min) because Vercel functions get 1 vCPU and at most 300 s. The retrained model is kept in the server instance's temporary storage, so it lasts until that instance restarts; the deployed model is the permanent one. To change it permanently, retrain locally and redeploy.
- eBay keys can only be set through environment variables, so visitors can't change them.

Data: [alexeygrigorev/datasets laptops.csv](https://raw.githubusercontent.com/alexeygrigorev/datasets/master/laptops.csv), cached in `data/`.
