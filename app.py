"""Dow Conflict Radar: run with  streamlit run app.py"""
import streamlit as st
from war_premium import load, anomaly, anomaly_stability, backtest, war_premium
from charts import premium_chart, anomaly_chart, backtest_chart

st.set_page_config(page_title='Dow Conflict Radar', layout='wide')
st.markdown('<style>.block-container{padding-top:1.2rem;padding-bottom:0.5rem}</style>', unsafe_allow_html=True)
st.title('Dow Conflict Radar: did the Iran war rescue Dow?')
st.caption('Data: Dow Inc. 10-Q/10-K filings on SEC EDGAR, Q1 2023 - Q3 2026 (15 quarters).')

df, checks = load()
bt, btp = backtest(df); rmse = bt.loc['ensemble', 'RMSE']
wp = war_premium(df, band_rmse=rmse); an = anomaly(df)

@st.cache_data(show_spinner='Running 300 stability checks...')
def _stab(): return anomaly_stability(load()[0])
stab = _stab()

def small(fig, w=6.4, h=3.6):
    fig.set_size_inches(w, h); fig.set_dpi(100)
    for t in fig.texts: t.set_fontsize(6)
    for ax in fig.axes:
        ax.title.set_fontsize(9); ax.xaxis.label.set_fontsize(8); ax.yaxis.label.set_fontsize(8)
        ax.tick_params(labelsize=7)
        leg = ax.get_legend()
        if leg:
            for t in leg.get_texts(): t.set_fontsize(7)
    fig.tight_layout(rect=(0, 0.05, 1, 1)); return fig

c1, c2, c3 = st.columns(3)
c1.metric('War premium, Q2-Q3 2026 (gross profit)', f"${wp['premium_$M'].iloc[1:].sum()/1000:.1f} B")
c2.metric('Q2 2026 gross margin: actual vs no-war', f"{wp['actual_%'].iloc[1]:.1f}%", f"+{wp['premium_pts'].iloc[1]:.1f} pts vs {wp['no_war_forecast_%'].iloc[1]:.1f}%")
c3.metric('Quarters flagged by red-flag model', ', '.join(an.index[an.ml_flag]))

t0, t1, t2, t3, t4 = st.tabs(['Overview', 'War premium', 'Red flags', 'Verification', 'Data'])
with t0:
    a, b = st.columns(2)
    with a: st.pyplot(small(premium_chart(df, wp, rmse)), use_container_width=True)
    with b: st.pyplot(small(anomaly_chart(an)), use_container_width=True)
    st.caption(f"Forecaster backtest on 2025: error {bt.loc['ensemble','MAE']:.1f} pts (MAE). Red flags stable in {stab.iloc[1]:.0%}-{stab.iloc[0]:.0%} of 300 runs. All data checks passed: {all(checks.values())}.")
with t1:
    a, b = st.columns([3, 2])
    with a: st.pyplot(small(premium_chart(df, wp, rmse)), use_container_width=True)
    with b:
        st.dataframe(wp[['actual_%', 'no_war_forecast_%', 'premium_pts', 'premium_$M', 'outside_band']].round(2))
        st.write('The model learns the margin trend from the 12 pre-war quarters only, then forecasts Q1-Q3 2026 as if the war had not happened. The gap is the war premium.')
with t2:
    a, b = st.columns([3, 2])
    with a: st.pyplot(small(anomaly_chart(an)), use_container_width=True)
    with b:
        st.dataframe(an[['score', 'ml_flag', 'driver', 'rule_flag']].round(3).head(6))
        st.write('Stability: share of 300 runs (100 seeds x 3 flag rates) in which each quarter ranks in the top two.')
        st.dataframe(stab.round(2).rename('share_of_runs'))
with t3:
    a, b = st.columns([3, 2])
    with a: st.pyplot(small(backtest_chart(btp), 6.0, 3.3), use_container_width=True)
    with b:
        st.write('Data checks:', checks)
        st.dataframe(bt.round(2))
with t4:
    q = st.selectbox('Pick a quarter', df.quarter, index=13)
    a, b = st.columns([1, 3])
    with a: st.dataframe(df[df.quarter == q].T.astype(str).rename(columns=lambda c: q), height=420)
    with b: st.dataframe(df.round(2), height=420)
