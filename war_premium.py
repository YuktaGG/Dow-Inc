"""Dow Conflict Radar / War Premium Estimator.
Data: dow_ratios.csv, built from Dow Inc. SEC 10-Q/10-K filings (Q1 2023-Q3 2026).
Part A: Isolation Forest red-flag detector on quarter-on-quarter ratio changes.
Part B: 'no-war' counterfactual forecast of gross margin, trained on pre-war quarters only,
        backtested on 2025, then used to estimate the war premium in 2026."""
import numpy as np, pandas as pd, warnings, os
from sklearn.ensemble import IsolationForest
from statsmodels.tsa.holtwinters import ExponentialSmoothing
warnings.filterwarnings('ignore')

FEATS = ['gross_margin','ebit_margin','net_margin','current_ratio','debt_to_equity',
         'interest_coverage','inventory_turnover_ann','fcf_margin']

def load(path=None):
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dow_ratios.csv')
    df = pd.read_csv(path)
    checks = {
        'quarters': len(df) == 15,
        'no_missing': not df[['revenue','cogs']+FEATS].isna().any().any(),
        'gross_margin_recomputes': np.allclose(df.gross_margin, (df.revenue-df.cogs)/df.revenue*100, atol=0.01),
        'quarter_order': list(df.quarter[:2]) == ['Q1-2023','Q2-2023'] and df.quarter.iloc[-1] == 'Q3-2026'}
    return df, checks

# ---------- Part A: anomaly detection ----------
def anomaly(df, contamination=0.15, seed=42, n_estimators=500):
    d = df[FEATS].diff().iloc[1:]; d.index = df.quarter.iloc[1:]
    X = (d - d.median()) / (d.quantile(.75) - d.quantile(.25)).replace(0, 1)
    iso = IsolationForest(n_estimators=n_estimators, contamination=contamination, random_state=seed).fit(X)
    out = pd.DataFrame({'score': -iso.score_samples(X), 'ml_flag': iso.predict(X) == -1,
                        'max_robust_z': X.abs().max(axis=1), 'driver': X.abs().idxmax(axis=1)}, index=d.index)
    out['rule_flag'] = out.max_robust_z > 3
    return out.sort_values('score', ascending=False)

def anomaly_stability(df, seeds=range(30), conts=(0.10, 0.15, 0.20), n_estimators=100):
    """How often each quarter lands in the top 2 across 300 runs (100 seeds x 3 flag rates)."""
    hits = {}
    for s in seeds:
        for c in conts:
            for q in anomaly(df, c, s, n_estimators).index[:2]: hits[q] = hits.get(q, 0) + 1
    n = len(list(seeds)) * len(conts)
    return pd.Series({k: v / n for k, v in hits.items()}).sort_values(ascending=False)

# ---------- Part B: counterfactual forecast ----------
def _models(y, h):
    t = np.arange(len(y))
    b, a = np.polyfit(t, y, 1)
    lin = a + b * np.arange(len(y), len(y) + h)
    holt = ExponentialSmoothing(y, trend='add', damped_trend=True, initialization_method='estimated').fit().forecast(h)
    naive = np.repeat(np.mean(y[-4:]), h)
    return {'linear_trend': lin, 'holt_damped': np.asarray(holt), 'last4_mean': naive}

def forecast(y, h):
    m = _models(np.asarray(y, float), h)
    m['ensemble'] = np.mean([m['linear_trend'], m['holt_damped'], m['last4_mean']], axis=0)
    return m

def backtest(df, col='gross_margin'):
    """Train on Q1 2023-Q4 2024 (8 quarters), predict Q1-Q3 2025 (the same 1-3 quarter horizon used for 2026)."""
    y = df[col].values
    f = forecast(y[:8], 3); actual = y[8:11]
    rows = {k: {'MAE': np.mean(np.abs(v - actual)), 'RMSE': np.sqrt(np.mean((v - actual) ** 2))} for k, v in f.items()}
    return pd.DataFrame(rows).T, pd.DataFrame({k: v for k, v in f.items()} | {'actual': actual}, index=df.quarter[8:11])

def war_premium(df, col='gross_margin', band_rmse=None):
    """Train on the 12 pre-war quarters (Q1 2023-Q4 2025); forecast Q1-Q3 2026 'as if no war'."""
    y = df[col].values
    f = forecast(y[:12], 3)['ensemble']
    actual = y[12:15]; rev = df.revenue.values[12:15]
    out = pd.DataFrame({'actual_%': actual, 'no_war_forecast_%': f}, index=df.quarter[12:15])
    out['premium_pts'] = out['actual_%'] - out['no_war_forecast_%']
    out['premium_$M'] = out.premium_pts / 100 * rev
    if band_rmse is not None:
        out['low_%'] = f - 1.96 * band_rmse; out['high_%'] = f + 1.96 * band_rmse
        out['outside_band'] = (actual > out['high_%']) | (actual < out['low_%'])
    return out

if __name__ == '__main__':
    pd.set_option('display.width', 200)
    df, checks = load(); print('STEP 1 data checks:', checks)
    print('\nSTEP 2 anomaly ranking:\n', anomaly(df).round(3).head(5))
    print('\n   stability (share of 300 runs in top 2):\n', anomaly_stability(df).round(2).head(5))
    bt, btp = backtest(df); print('\nSTEP 3 backtest errors (gross margin pts):\n', bt.round(2)); print(btp.round(2))
    rm = bt.loc['ensemble', 'RMSE']
    wp = war_premium(df, band_rmse=rm); print('\nSTEP 4 war premium:\n', wp.round(2))
    print('  Q2+Q3 2026 premium $M:', round(wp['premium_$M'].iloc[1:].sum()))
