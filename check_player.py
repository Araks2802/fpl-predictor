"""Checks the player analysis dialog: opened from the search box, from a ?player= link, and for a goalkeeper and a non-starter."""
from streamlit.testing.v1 import AppTest
import pandas as pd
P = pd.read_parquet('data/predictions.parquet')
pid = lambda n: int(P.index[P.name == n][0])
fails = 0
for label, setup in [('search Haaland', {'pd_open': pid('Haaland')}), ('search Raya (GK)', {'pd_open': pid('Raya')}),
                     ('link Wirtz', 'link'), ('with team ID', {'pd_open': pid('Gabriel'), 'eid': '1'})]:
    at = AppTest.from_file('app.py', default_timeout=240)
    at.session_state['nav'] = 'Players'
    if setup == 'link': at.query_params['player'] = str(pid('Wirtz'))
    else:
        for k, v in setup.items(): at.session_state[k] = v
    at.run()
    md = ' '.join(m.value for m in at.markdown)
    ok = not at.exception and 'Player analysis' not in [e.value for e in at.error]
    tabs = [t.label for t in at.tabs]; charts = len(at.get('plotly_chart'))
    shown = any(t.startswith('📡') for t in tabs)
    if not ok or not shown: fails += 1
    link_ok = 'player=' in md and 'Full analysis' in md
    print(f'{label:18s} exception={bool(at.exception)} dialog={shown} tabs={tabs} charts={charts} links_in_cards={link_ok} nav={at.session_state["nav"]}'
          + (f' ERR {at.exception[0].value[:300]}' if at.exception else ''))
print('failures:', fails)
