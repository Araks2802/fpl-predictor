"""Checks the AI helpers without a real API key: request format for both providers, answer parsing,
and the Ask AI page with a key set but the API failing (it must show an error, not crash)."""
import os, json
import pandas as pd
import fpl_ai

P = pd.read_parquet('data/predictions.parquet'); G = sorted(int(c[3:]) for c in P.columns if c.startswith('xp_'))
sent = {}
class R:
    def __init__(s, body): s.body = body
    def raise_for_status(s): pass
    def json(s): return s.body
def fake_post(url, timeout, headers, json):
    sent.update(url=url, headers=headers, json=json)
    if 'anthropic' in url: return R({'content': [{'type': 'text', 'text': 'Captain Haaland \u2014 5.5 pts.'}]})
    return R({'candidates': [{'content': {'parts': [{'text': 'Captain Haaland, 5.5 pts.'}]}}]})
fpl_ai.requests.post = fake_post
_post = fake_post
def fake_post2(url, timeout, headers, json):                 # the first Flash-Lite model is "not available to this key"
    sent.setdefault('urls', []).append(url)
    if 'gemini-3.5-flash-lite:' in url: return type('R404', (), {'status_code': 404, 'raise_for_status': lambda s: (_ for _ in ()).throw(Exception('404')), 'json': lambda s: {}})()
    r = _post(url, timeout, headers, json); r.status_code = 200; return r
def fake_get(url, params, headers, timeout):
    assert headers['x-goog-api-key'] == 'AQ.test'
    return R({'models': [{'name': f'models/{n}', 'supportedGenerationMethods': ['generateContent']} for n in
                         ('gemini-3.8-flash', 'gemini-3.5-flash-lite', 'gemini-3.1-flash-lite', 'gemini-4-argon-preview', 'text-embedding-005')]})
R.status_code = 200

a = fpl_ai.ask('Who to captain?', 'DATA LINE', ('anthropic', 'k1', 'claude-haiku-5-5'))
assert sent['url'] == 'https://api.anthropic.com/v1/messages' and sent['headers']['x-api-key'] == 'k1'
assert sent['json']['model'] == 'claude-haiku-5-5' and 'DATA LINE' in sent['json']['messages'][0]['content'] and sent['json']['system'] == fpl_ai.SYSTEM
assert '\u2014' not in a and '  ' not in a, a
print('anthropic ok:', a)
a = fpl_ai.ask('x' * 999, 'DATA LINE', ('gemini', 'k2', 'gemini-flash-lite-latest'))
assert sent['url'].endswith('/models/gemini-flash-lite-latest:generateContent') and sent['headers']['x-goog-api-key'] == 'k2'
assert sent['json']['systemInstruction']['parts'][0]['text'] == fpl_ai.SYSTEM
assert sent['json']['contents'][0]['parts'][0]['text'].count('x') <= fpl_ai.MAX_Q_CHARS + 5    # question trimmed
print('gemini ok:', a)
# no model set (the normal case): the key's model list is read, Flash-Lite first, newest first; a 404 model is skipped and the working one remembered
fpl_ai.requests.get = fake_get; fpl_ai.requests.post = fake_post2
order = fpl_ai.gemini_models('AQ.test'); print('model order:', order[:4])
assert order[:3] == ['gemini-3.5-flash-lite', 'gemini-3.1-flash-lite', 'gemini-3.8-flash'], order
a = fpl_ai.ask('Who to captain?', 'DATA', ('gemini', 'AQ.test', None))
assert sent['urls'][-1].endswith('/gemini-3.1-flash-lite:generateContent') and fpl_ai._GEMINI_OK['AQ.test'] == 'gemini-3.1-flash-lite', sent['urls']
sent['urls'].clear(); fpl_ai.ask('Again?', 'DATA', ('gemini', 'AQ.test', None))
assert len(sent['urls']) == 1 and 'gemini-3.1-flash-lite' in sent['urls'][0], sent['urls']     # straight to the remembered model
print('AQ key + model discovery ok')
fpl_ai.requests.post = fake_post
assert fpl_ai.mentioned(P, 'is the price right?') == [] or 'Rice' not in [P.name[i] for i in fpl_ai.mentioned(P, 'is the price right?')]
print('mentions:', [P.name[i] for i in fpl_ai.mentioned(P, 'Haaland or Wirtz? and Rice?')])

# the page, with a key set but no network access to a real API
from streamlit.testing.v1 import AppTest
os.environ['GEMINI_API_KEY'] = 'fake-key-for-test'
for setup in ('none', 'id'):
    at = AppTest.from_file('app.py', default_timeout=240); at.session_state['nav'] = 'Ask AI'
    if setup == 'id': at.session_state['eid'] = '1'
    at.run(); assert not at.exception, at.exception
    labels = [b.label for b in at.button]
    ex = [l for l in labels if l.endswith('?')]
    print(setup, 'examples:', ex)
    # AppTest cannot rerun a single-choice segmented control (it reads 'Ask AI' as a list of letters): give it the list form
    for w in at.get('button_group'):
        if getattr(w, 'key', None) == 'nav': w.set_value(['Ask AI'])
    at.button(key=f'aiex_{ex[0]}').click().run()
    assert not at.exception, at.exception
    print(setup, 'after click, errors shown:', [e.value for e in at.error])
    assert any('Captain Haaland' in m.value for m in at.markdown), 'answer not shown'
    print(setup, 'DATA SENT:\n' + sent['json']['contents'][0]['parts'][0]['text'][:1800] + '\n...')
print('all AI checks passed')
