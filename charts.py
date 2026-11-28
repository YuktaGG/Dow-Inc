import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, numpy as np
SRC = 'Source: Dow Inc. 10-Q/10-K filings (SEC EDGAR), Q1 2023 - Q3 2026; model by the authors'
BLUE, GREY, RED = '#2A6FDB', '#9A9A9A', '#C0392B'

def premium_chart(df, wp, rmse):
    q = [s.replace('-', ' ') for s in df.quarter]; x = np.arange(len(q))
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.plot(x, df.gross_margin, '-o', color=BLUE, lw=2.2, label='Actual gross margin')
    fx = x[12:15]; f = wp['no_war_forecast_%'].values
    ax.plot(np.r_[x[11], fx], np.r_[df.gross_margin.values[11], f], '--o', color=GREY, lw=2, label='AI "no-war" forecast (trained on pre-war quarters)')
    ax.fill_between(fx, f - 1.96 * rmse, f + 1.96 * rmse, color=GREY, alpha=.18, label='95% band from 2025 backtest error')
    ax.axvline(11.67, color=RED, ls=':', lw=1.5); ax.text(11.75, 1.0, 'War begins\n28 Feb 2026', color=RED, fontsize=9, va='top')
    for i in (13, 14):
        ax.annotate(f"+{wp['premium_pts'].iloc[i-12]:.1f} pts", (x[i], df.gross_margin.values[i]), textcoords='offset points', xytext=(-48, 6), fontsize=9, color=BLUE, weight='bold')
    ax.set_xticks(x, q, rotation=45, ha='right', fontsize=8); ax.set_ylim(-3, 20)
    ax.set_ylabel('Gross margin (% of net sales)'); ax.set_xlabel('Quarter')
    ax.set_title('War premium: Dow gross margin vs AI "no-war" forecast', loc='left', weight='bold')
    ax.legend(fontsize=8, loc='upper left', frameon=False); ax.grid(axis='y', alpha=.3)
    fig.text(0.01, 0.005, SRC, fontsize=7, color='#555'); fig.tight_layout(rect=(0, 0.03, 1, 1)); return fig

def anomaly_chart(an):
    a = an.sort_index(key=lambda s: s.map(lambda v: (int(v[-4:]), int(v[1])))).copy()
    fig, ax = plt.subplots(figsize=(10, 4.4))
    cols = [RED if f else GREY for f in a.ml_flag]
    ax.bar([s.replace('-', ' ') for s in a.index], a.score, color=cols)
    for i, (s, f, d) in enumerate(zip(a.score, a.ml_flag, a.driver)):
        if f: ax.text(i, s + .005, d.replace('_', ' '), ha='center', fontsize=8, color=RED)
    ax.set_ylim(.35, .64); ax.set_ylabel('Isolation Forest anomaly score'); ax.set_xlabel('Quarter (change vs previous quarter)')
    ax.set_title('Red-flag detector: two quarters stand out (red = flagged)', loc='left', weight='bold')
    plt.xticks(rotation=45, ha='right', fontsize=8); ax.grid(axis='y', alpha=.3)
    fig.text(0.01, 0.005, SRC, fontsize=7, color='#555'); fig.tight_layout(rect=(0, 0.03, 1, 1)); return fig

def backtest_chart(btp):
    fig, ax = plt.subplots(figsize=(7, 4.2)); q = [s.replace('-', ' ') for s in btp.index]
    ax.plot(q, btp.actual, '-o', color=BLUE, lw=2.2, label='Actual 2025')
    ax.plot(q, btp.ensemble, '--o', color=GREY, lw=2, label='Forecast made with 2023-24 data only')
    ax.set_ylim(0, 14); ax.set_ylabel('Gross margin (% of net sales)'); ax.set_xlabel('Quarter')
    ax.set_title('Verification: backtest on 2025 (ensemble error 3.4 pts)', loc='left', weight='bold', fontsize=11)
    ax.legend(fontsize=8, frameon=False); ax.grid(axis='y', alpha=.3)
    fig.text(0.01, 0.005, SRC, fontsize=6, color='#555'); fig.tight_layout(rect=(0, 0.04, 1, 1)); return fig
