"""Dow Conflict Radar: run with  streamlit run app.py"""
import streamlit as st, pandas as pd
from war_premium import load, anomaly, anomaly_stability, backtest, war_premium
from charts import premium_chart, anomaly_chart, backtest_chart

st.set_page_config(page_title='Dow Conflict Radar', layout='wide')
st.title('Dow Conflict Radar: did the Iran war rescue Dow?')
st.caption('Data: Dow Inc. 10-Q/10-K filings on SEC EDGAR, Q1 2023 - Q3 2026 (15 quarters).')

df, checks = load()
bt, btp = backtest(df); rmse = bt.loc['ensemble', 'RMSE']
wp = war_premium(df, band_rmse=rmse); an = anomaly(df)

c1, c2, c3 = st.columns(3)
c1.metric('War premium, Q2-Q3 2026 (gross profit)', f"${wp['premium_$M'].iloc[1:].sum()/1000:.1f} B")
c2.metric('Q2 2026 gross margin: actual vs no-war', f"{wp['actual_%'].iloc[1]:.1f}%", f"+{wp['premium_pts'].iloc[1]:.1f} pts vs {wp['no_war_forecast_%'].iloc[1]:.1f}%")
c3.metric('Quarters flagged by red-flag model', ', '.join(an.index[an.ml_flag]))

t1, t2, t3, t4 = st.tabs(['War premium', 'Red flags', 'Verification', 'Data'])
with t1:
    st.pyplot(premium_chart(df, wp, rmse))
    st.dataframe(wp.round(2))
    st.write('The model learns the margin trend from the 12 pre-war quarters only, then forecasts Q1-Q3 2026 as if the war had not happened. The gap is the war premium.')
with t2:
    st.pyplot(anomaly_chart(an))
    st.dataframe(an.round(3))
    st.write('Stability: share of 90 runs (30 seeds x 3 flag rates) in which each quarter ranks in the top two.')
    st.dataframe(anomaly_stability(df).round(2).rename('share_of_runs'))
with t3:
    st.write('Data checks:', checks)
    st.pyplot(backtest_chart(btp))
    st.dataframe(bt.round(2))
with t4:
    q = st.selectbox('Pick a quarter', df.quarter, index=13)
    st.dataframe(df[df.quarter == q].T.astype(str).rename(columns=lambda c: q))
    st.dataframe(df.round(2))
