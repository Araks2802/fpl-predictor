"""AI helpers for the app: plain-English explanations of the model's picks, and an 'Ask AI' assistant.

The rule: our model makes every prediction. The language model only explains the numbers we give it and answers
questions from them, so it cannot invent stats or injuries.

Without an API key everything still works: why() writes the explanation from the numbers with fixed rules, and the
chat box is simply hidden. To switch the assistant on, add ONE of these to the Streamlit secrets (or environment):
    ANTHROPIC_API_KEY = "..."     # Claude (default model claude-haiku-5-5)
    GEMINI_API_KEY    = "..."     # Google Gemini (AIza... or the newer AQ.... keys), has a free tier; picks a Flash-Lite model the key can use
Optional: AI_MODEL = "..." to pick another model, AI_DAILY_CAP = 300 (questions per day for the whole site).
"""
import os
import re
import requests

POS_NAME = {1: 'goalkeeper', 2: 'defender', 3: 'midfielder', 4: 'forward'}
POS_SHORT = {1: 'GK', 2: 'DEF', 3: 'MID', 4: 'FWD'}
GOAL_PTS = {1: 10, 2: 6, 3: 5, 4: 4}          # FPL 2025-26 scoring
CS_PTS = {1: 4, 2: 4, 3: 1, 4: 0}
STATUS = {'i': 'injured', 'd': 'a doubt', 's': 'suspended', 'u': 'unavailable', 'n': 'not available'}
MAX_Q_CHARS = 300


# ------------------------------------------------------------------ settings
def _secret(name):
    try:
        import streamlit as st
        v = st.secrets.get(name)
        if v: return str(v)
    except Exception:                          # no secrets file at all
        pass
    return os.environ.get(name) or None


def provider():
    """('anthropic' | 'gemini', key, model) or None when no key is set."""
    model = _secret('AI_MODEL')
    if k := _secret('ANTHROPIC_API_KEY'): return 'anthropic', k, model or 'claude-haiku-5-5'
    if k := _secret('GEMINI_API_KEY'): return 'gemini', k, model     # no model set: the best one this key can use is found on the first call
    return None


def daily_cap():
    try: return int(_secret('AI_DAILY_CAP') or 300)
    except ValueError: return 300


# ------------------------------------------------------------------ the facts, straight from the predictions file
def _f(P, i, c, default=0.0):
    v = P.at[i, c] if c in P.columns else default
    try:
        return default if v != v else float(v)    # NaN -> default
    except (TypeError, ValueError):
        return default


def facts(P, i, gws):
    """Everything the model says about player i for the next few gameweeks, as plain numbers."""
    g = gws[0]; pos = int(P.at[i, 'pos'])
    ch = P.at[i, 'chance']
    d = dict(name=P.at[i, 'name'], team=P.at[i, 'team'], pos=pos, position=POS_NAME[pos], price=float(P.at[i, 'price']),
             owned=float(P.at[i, 'selected']), form=_f(P, i, 'form'), season_pts=int(P.at[i, 'total_points']),
             status=P.at[i, 'status'], news=str(P.at[i, 'news'] or ''), chance=None if ch != ch else float(ch), gw=g,
             opp=str(P.at[i, f'opp_{g}'] or 'no game'), fdr=int(P.at[i, f'fdr_{g}']) if f'fdr_{g}' in P else None,
             xp=_f(P, i, f'xp_{g}'),
             p_goal=_f(P, i, f'p_goal_{g}'), p_assist=_f(P, i, f'p_assist_{g}'), p_cs=_f(P, i, f'p_cs_{g}'),
             p_60=_f(P, i, f'p_60_{g}'), p_bonus=_f(P, i, f'p_bonus_{g}'), p_dc=_f(P, i, f'p_dc_{g}'), xb=_f(P, i, f'xb_{g}'),
             next=[(gg, str(P.at[i, f'opp_{gg}'] or 'no game'), _f(P, i, f'xp_{gg}')) for gg in gws[:3] if f'xp_{gg}' in P])
    return d


def _parts(d):
    """Rough points from each part (chance x FPL points), to say what drives his projection."""
    pos = d['pos']
    parts = [('scoring', d['p_goal'] * GOAL_PTS[pos]), ('an assist', d['p_assist'] * 3),
             ('a clean sheet', d['p_cs'] * CS_PTS[pos]), ('bonus points', d['xb'])]
    if pos != 1: parts.append(('defensive contributions', d['p_dc'] * 2))
    return sorted([p for p in parts if p[1] >= 0.15], key=lambda p: -p[1])


def _pct(x): return f'{100 * x:.0f}%'


def _news(d):
    """FPL's news text without the repeated '- 75% chance of playing' tail."""
    return re.sub(r'\s*-?\s*\d+% chance of playing\.?', '', d['news']).strip(' -')


def why(d):
    """A short explanation from fixed rules. No AI, so it is free, instant and always matches the numbers."""
    out = [f"**{d['name']}** ({d['team']}, {d['position']}, £{d['price']:.1f}m) is projected **{d['xp']:.1f} points** in GW{d['gw']} "
           f"against {d['opp']}" + (f" (fixture difficulty {d['fdr']} of 5)." if d['fdr'] else '.')]
    bits = []
    for name, pts in _parts(d)[:3]:
        chance = {'scoring': d['p_goal'], 'an assist': d['p_assist'], 'a clean sheet': d['p_cs'], 'defensive contributions': d['p_dc']}.get(name)
        bits.append(f"a {_pct(chance)} chance of {name} (about {pts:.1f} pts)" if chance is not None else f"about {pts:.1f} pts from {name}")
    if bits: out.append('Most of it comes from ' + (', '.join(bits[:-1]) + ' and ' if len(bits) > 1 else '') + bits[-1] + '.')
    if d['p_60'] < 0.6: out.append(f"The model is not sure he starts: only a {_pct(d['p_60'])} chance of 60+ minutes.")
    news = _news(d)
    if d['chance'] is not None and d['chance'] < 100:
        out.append(f"FPL gives him a {d['chance']:.0f}% chance of playing" + (f" ({news})" if news else '') + '. His projection is scaled down for that.')
    elif d['status'] in STATUS and d['status'] != 'a':
        out.append(f"FPL lists him as {STATUS[d['status']]}" + (f" ({news})" if news else '') + '.')
    if len(d['next']) > 1:
        tot = sum(x for _, _, x in d['next'])
        out.append(f"Over the next {len(d['next'])} gameweeks: {tot:.1f} points (" + ', '.join(f"{o} {x:.1f}" for _, o, x in d['next']) + ').')
    if d['owned'] < 10: out.append(f"Only {d['owned']:.1f}% of managers own him, so a big score would gain you rank.")
    elif d['owned'] > 40: out.append(f"{d['owned']:.0f}% of managers own him: not having him is the bigger risk.")
    return ' '.join(out)


def fact_line(d):
    """One compact line per player for the assistant's data block."""
    avail = '' if d['chance'] is None or d['chance'] >= 100 else f" | {d['chance']:.0f}% to play" + (f": {_news(d)}" if _news(d) else '')
    nxt = '; '.join(f"GW{g} {o} {x:.1f}" for g, o, x in d['next'])
    return (f"{d['name']} ({d['team']} {POS_SHORT[d['pos']]} £{d['price']:.1f}m, owned {d['owned']:.0f}%, form {d['form']:.1f}) "
            f"xp: {nxt} | GW{d['gw']} goal {_pct(d['p_goal'])}, assist {_pct(d['p_assist'])}, clean sheet {_pct(d['p_cs'])}, "
            f"60+ mins {_pct(d['p_60'])}, bonus {d['xb']:.1f}{avail}")


# ------------------------------------------------------------------ the language model
SYSTEM = """You are the assistant inside FPL Predictor, a free Fantasy Premier League site.
Answer the manager's question using ONLY the data block you are given. It comes from the site's own prediction model.
Rules:
- xp = projected FPL points. A captain scores double. A transfer beyond the free ones costs 4 points.
- Never invent stats, injuries, news, prices or fixtures. If the data does not cover the question, say so and suggest the site tab that does (Transfers, Planner, Captain, Chips, League, Compare, Players).
- Give the decision first, then the one or two numbers behind it. Under 120 words. Plain, friendly UK English. No em dashes. No tables.
- Projections are averages: say so when two options are within about 1 point.
- Only talk about FPL and football. Politely decline anything else."""


def _call(prov, system, user, max_tokens=400, timeout=30):
    name, key, model = prov
    if name == 'anthropic':
        r = requests.post('https://api.anthropic.com/v1/messages', timeout=timeout,
                          headers={'x-api-key': key, 'anthropic-version': '2023-06-01', 'content-type': 'application/json'},
                          json={'model': model, 'max_tokens': max_tokens, 'system': system,
                                'messages': [{'role': 'user', 'content': user}]})
        r.raise_for_status()
        return ''.join(b.get('text', '') for b in r.json().get('content', []) if b.get('type') == 'text').strip()
    body = {'systemInstruction': {'parts': [{'text': system}]},
            'contents': [{'role': 'user', 'parts': [{'text': user}]}],
            'generationConfig': {'maxOutputTokens': max_tokens, 'temperature': 0.3}}
    # Not every model is open to every key (new projects only get some), so try the chosen model, then the ones this key can use.
    tried = []
    for m in ([model] if model else []) + [x for x in gemini_models(key) if x != model]:
        tried.append(m)
        r = requests.post(f'https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent', timeout=timeout,
                          headers={'x-goog-api-key': key, 'content-type': 'application/json'}, json=body)
        if r.status_code in (403, 404) and len(tried) < 4: continue      # model not available to this key: next one
        r.raise_for_status()
        _GEMINI_OK[key] = m
        c = (r.json().get('candidates') or [{}])[0]
        return ''.join(p.get('text', '') for p in c.get('content', {}).get('parts', [])).strip()
    r.raise_for_status()


_GEMINI_OK, _GEMINI_LIST = {}, {}
def _ver(name):
    v = re.search(r'gemini-(\d+(?:\.\d+)?)', name)
    return float(v.group(1)) if v else 0.0


def gemini_models(key, timeout=15):
    """Models this key can call, best first: the last one that worked, then Flash-Lite (most free requests), then Flash, newest first.
    Previews and experiments are skipped. Asked once per key per server process."""
    if key not in _GEMINI_LIST:
        names = []
        try:
            r = requests.get('https://generativelanguage.googleapis.com/v1beta/models', params={'pageSize': 1000},
                             headers={'x-goog-api-key': key}, timeout=timeout)
            r.raise_for_status()
            names = [m['name'].split('/', 1)[-1] for m in r.json().get('models', [])
                     if 'generateContent' in m.get('supportedGenerationMethods', [])]
        except Exception:
            pass
        ok = [n for n in names if n.startswith('gemini-') and not re.search(r'preview|exp|image|tts|live|audio|embedding|thinking', n)]
        lite = sorted([n for n in ok if 'flash-lite' in n], key=lambda n: (-_ver(n), 'latest' not in n, n))
        flash = sorted([n for n in ok if 'flash' in n and 'flash-lite' not in n], key=lambda n: (-_ver(n), 'latest' not in n, n))
        _GEMINI_LIST[key] = lite + flash + ['gemini-flash-lite-latest', 'gemini-flash-latest']
    first = [_GEMINI_OK[key]] if key in _GEMINI_OK else []
    return first + [m for m in _GEMINI_LIST[key] if m not in first]


def ask(question, data_block, prov=None):
    """Answer a question from the data block. Raises on network/API errors (the app shows a friendly message)."""
    prov = prov or provider()
    if prov is None: raise RuntimeError('AI is not switched on')
    q = question.strip()[:MAX_Q_CHARS]
    ans = _call(prov, SYSTEM, f'DATA\n{data_block}\n\nQUESTION\n{q}')
    return _no_dash(ans)


def _no_dash(s):
    """House style: no em dashes."""
    return re.sub(r'\s*\u2014\s*', ', ', s)


def explain(d, prov=None):
    """The AI version of why(): the same numbers, written more naturally."""
    prov = prov or provider()
    if prov is None: return why(d)
    ans = _call(prov, SYSTEM, f"DATA\n{fact_line(d)}\n\nQUESTION\nIn 2 or 3 sentences, why does the model rate {d['name']} the way it does for GW{d['gw']}?",
                max_tokens=200)
    return _no_dash(ans)


def mentioned(P, question, limit=8):
    """Player ids whose FPL name appears in the question (e.g. 'Salah', 'Haaland', 'B.Fernandes')."""
    q = question.lower(); hits = []
    for i, n in P['name'].items():
        tokens = [t for t in str(n).lower().replace('.', ' ').split() if len(t) >= 4] or [str(n).lower()]
        if any(re.search(rf'(?<!\w){re.escape(t)}(?!\w)', q) for t in tokens): hits.append(i)   # whole words: 'price' must not match Rice
    # prefer the most-owned when a short name matches several players
    return sorted(hits, key=lambda i: -float(P.at[i, 'selected']))[:limit]
