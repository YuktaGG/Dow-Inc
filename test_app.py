from streamlit.testing.v1 import AppTest
at = AppTest.from_file('app.py', default_timeout=120).run()
assert not at.exception, at.exception
print('app ran OK | metrics:', [(m.label, m.value) for m in at.metric])
at.selectbox[0].select('Q3-2026').run(); assert not at.exception
print('quarter picker OK | tabs:', [t.label for t in at.tabs])
