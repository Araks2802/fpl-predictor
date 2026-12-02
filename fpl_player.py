"""Detailed player analysis: the figures and tables behind the player dialog in the app.

Everything is computed from the files the app already ships:
  P   = data/predictions.parquet (one row per player, projections per gameweek)
  H   = data/2026-27/history.csv (this season, match by match)
  TP  = models/test_predictions.csv (the model's prediction for each past gameweek, made without seeing that week)
Percentiles compare a player with others in the same position who have played at least MIN_MINUTES this season.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go

POS = {1: 'GK', 2: 'DEF', 3: 'MID', 4: 'FWD'}
GREEN, CYAN, PINK, YELLOW, MUTED = '#00ff87', '#04f5ff', '#e90052', '#ebff00', '#b9a7c2'
MIN_MINUTES = 360            # 4 full games: below this, per-90 numbers are mostly noise
NUM = ['minutes', 'starts', 'total_points', 'goals_scored', 'assists', 'clean_sheets', 'goals_conceded', 'saves', 'bonus', 'bps',
       'influence', 'creativity', 'threat', 'defensive_contribution', 'expected_goals', 'expected_assists', 'expected_goals_conceded',
       'tackles', 'recoveries', 'clearances_blocks_interceptions', 'penalties_saved', 'yellow_cards', 'red_cards', 'own_goals', 'penalties_missed']

# radar axes: (label, column in the season table, higher is better?)
RADAR_OUT = [('Points / 90', 'pts90', True), ('xG / 90', 'xg90', True), ('xA / 90', 'xa90', True), ('Threat / 90', 'threat90', True),
             ('Creativity / 90', 'crea90', True), ('Def. actions / 90', 'dc90', True), ('BPS / 90', 'bps90', True), ('Minutes share', 'mins_share', True)]
RADAR_GK = [('Points / 90', 'pts90', True), ('Saves / 90', 'saves90', True), ('Clean sheet rate', 'cs_rate', True),
            ('xG against / 90', 'xgc90', False), ('Goals against / 90', 'gc90', False), ('BPS / 90', 'bps90', True), ('Minutes share', 'mins_share', True)]


def season_table(H, P):
    """Per-player season totals and per-90 rates, plus the share of his team's minutes he has played."""
    H = H.copy()
    for c in NUM:
        if c in H: H[c] = pd.to_numeric(H[c], errors='coerce').fillna(0)
    H['team_id'] = H.element.map(P.team_id)
    team_games = H.groupby('team_id').fixture.nunique()
    g = H.groupby('element')
    S = g[[c for c in NUM if c in H]].sum()
    S['apps'] = g.minutes.apply(lambda x: (x > 0).sum())
    S['pos'] = S.index.map(P.pos); S['team_id'] = S.index.map(P.team_id)
    m = S.minutes.where(S.minutes > 0)
    per90 = lambda c: 90 * S[c] / m
    S['pts90'], S['xg90'], S['xa90'] = per90('total_points'), per90('expected_goals'), per90('expected_assists')
    S['threat90'], S['crea90'], S['dc90'], S['bps90'] = per90('threat'), per90('creativity'), per90('defensive_contribution'), per90('bps')
    S['saves90'], S['xgc90'], S['gc90'] = per90('saves'), per90('expected_goals_conceded'), per90('goals_conceded')
    S['cs_rate'] = S.clean_sheets / S.apps.where(S.apps > 0)
    S['mins_share'] = S.minutes / (90 * S.team_id.map(team_games))
    S['ppg'] = S.total_points / S.apps.where(S.apps > 0)
    return S


def percentiles(S, pid, axes):
    """Percentile (0-100) of player pid on each radar axis, against his position with MIN_MINUTES+."""
    pos = S.at[pid, 'pos']
    peers = S[(S.pos == pos) & (S.minutes >= MIN_MINUTES)]
    out = []
    for lab, col, up in axes:
        v = S.at[pid, col]
        if pd.isna(v) or peers[col].notna().sum() < 5: out.append((lab, np.nan, v)); continue
        pct = 100 * (peers[col] < v).mean() + 50 * (peers[col] == v).mean()
        out.append((lab, pct if up else 100 - pct, v))
    return out, len(peers)


def radar(S, pid, name, compare=None, compare_name=None):
    """Radar of percentiles vs same-position players. compare: an optional second player id drawn on top."""
    axes = RADAR_GK if S.at[pid, 'pos'] == 1 else RADAR_OUT
    pts, n = percentiles(S, pid, axes)
    labs = [p[0] for p in pts]
    fmt = lambda lab, v: '—' if pd.isna(v) else (f'{100 * v:.0f}%' if lab in ('Minutes share', 'Clean sheet rate') else f'{v:.2f}')
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(r=[50] * len(labs) + [50], theta=labs + labs[:1], mode='lines', name='Average for his position',
                                  line=dict(color=MUTED, dash='dot', width=1), hoverinfo='skip'))
    def trace(pts_, nm, col, fill):
        r_ = [0 if pd.isna(p[1]) else p[1] for p in pts_]
        fig.add_trace(go.Scatterpolar(r=r_ + r_[:1], theta=labs + labs[:1], name=nm, fill='toself', fillcolor=fill, line=dict(color=col, width=2),
                                      customdata=[[fmt(p[0], p[2])] for p in pts_] + [[fmt(pts_[0][0], pts_[0][2])]],
                                      hovertemplate='%{theta}: %{customdata[0]} (better than %{r:.0f}% of his position)<extra>' + nm + '</extra>'))
    trace(pts, name, GREEN, 'rgba(0,255,135,.22)')
    if compare is not None and compare in S.index and S.at[compare, 'pos'] == S.at[pid, 'pos']:
        trace(percentiles(S, compare, axes)[0], compare_name, CYAN, 'rgba(4,245,255,.15)')
    fig.update_layout(polar=dict(bgcolor='rgba(0,0,0,0)', radialaxis=dict(range=[0, 100], tickvals=[25, 50, 75, 100], showticklabels=True,
                                                                           tickfont=dict(size=9, color=MUTED), gridcolor='rgba(255,255,255,.12)'),
                                 angularaxis=dict(gridcolor='rgba(255,255,255,.12)', tickfont=dict(size=11))),
                      showlegend=True, legend=dict(orientation='h', y=-0.08, x=0.5, xanchor='center'))
    return fig, n


def form_chart(H, TP, pid, season='2026-27'):
    """Points each gameweek this season (bars), the model's pre-match prediction (line) and minutes (hover)."""
    h = H[H.element == pid].copy()
    if h.empty: return None
    h['minutes'] = pd.to_numeric(h.minutes, errors='coerce').fillna(0)
    by = h.groupby('round').agg(pts=('total_points', 'sum'), mins=('minutes', 'sum'),
                                xg=('expected_goals', lambda x: pd.to_numeric(x, errors='coerce').sum()),
                                xa=('expected_assists', lambda x: pd.to_numeric(x, errors='coerce').sum())).reset_index()
    pred = None
    if TP is not None:
        t = TP[(TP.season == season) & (TP.element == pid)].groupby('gw').blend.sum()
        pred = by['round'].map(t)
    x = [f'GW{int(g)}' for g in by['round']]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=x, y=by.pts, name='Points scored', marker_color=[GREEN if m >= 60 else ('#7a3f86' if m > 0 else '#3a2342') for m in by.mins],
                         customdata=np.c_[by.mins, by.xg, by.xa],
                         hovertemplate='%{x}: %{y} pts<br>%{customdata[0]:.0f} mins · xG %{customdata[1]:.2f} · xA %{customdata[2]:.2f}<extra></extra>'))
    if pred is not None and pred.notna().any():
        fig.add_trace(go.Scatter(x=x, y=pred, name='Model predicted', mode='lines+markers', line=dict(color=CYAN, width=2),
                                 hovertemplate='%{x}: predicted %{y:.1f}<extra></extra>'))
    return fig


def projection_chart(P, pid, gws, n=6):
    """Projected points for the next n gameweeks, coloured by fixture difficulty."""
    from ui import FDR
    g_ = [g for g in gws[:n] if f'xp_{g}' in P]
    xp = [float(P.at[pid, f'xp_{g}']) for g in g_]
    opp = [str(P.at[pid, f'opp_{g}'] or 'BLANK') for g in g_]
    col = [FDR.get(int(P.at[pid, f'fdr_{g}']), FDR[3])[0] if f'fdr_{g}' in P else '#e7e7e7' for g in g_]
    fig = go.Figure(go.Bar(x=[f'GW{g}<br>{o}' for g, o in zip(g_, opp)], y=xp, marker_color=col, text=[f'{v:.1f}' for v in xp],
                           textposition='outside', hovertemplate='%{x}: %{y:.1f} projected pts<extra></extra>', cliponaxis=False))
    fig.update_yaxes(title='projected points', rangemode='tozero')
    return fig


def sources_chart(H, P, pid, scoring):
    """Where his season points came from, using FPL's scoring for his position."""
    h = H[H.element == pid].copy()
    if h.empty: return None
    for c in NUM:
        if c in h: h[c] = pd.to_numeric(h[c], errors='coerce').fillna(0)
    pos = int(P.at[pid, 'pos']); k = {1: 'GKP', 2: 'DEF', 3: 'MID', 4: 'FWD'}[pos]
    thr = {2: 10, 3: 12, 4: 12}.get(pos)
    parts = {
        'Appearances': (np.where(h.minutes >= 60, scoring['long_play'], np.where(h.minutes > 0, scoring['short_play'], 0))).sum(),
        'Goals': (h.goals_scored * scoring['goals_scored'][k]).sum(),
        'Assists': (h.assists * scoring['assists']).sum(),
        'Clean sheets': (h.clean_sheets * scoring['clean_sheets'][k]).sum(),
        'Def. contributions': (np.where(h.defensive_contribution >= thr, scoring['defensive_contribution'][k], 0)).sum() if thr else 0,
        'Saves': ((h.saves // 3) * scoring['saves']).sum(),
        'Penalty saves': (h.penalties_saved * scoring['penalties_saved']).sum(),
        'Bonus': (h.bonus * scoring['bonus']).sum(),
    }
    neg = ((h.goals_conceded // 2) * scoring['goals_conceded'][k] + h.yellow_cards * scoring['yellow_cards'] + h.red_cards * scoring['red_cards']
           + h.own_goals * scoring['own_goals'] + h.penalties_missed * scoring['penalties_missed']).sum()
    parts = {a: float(b) for a, b in parts.items() if b}
    if neg: parts['Deductions'] = float(neg)
    other = float(h.total_points.sum()) - sum(parts.values())
    if abs(other) >= 1: parts['Other'] = other
    if not parts: return None
    colors = {'Appearances': '#7a3f86', 'Goals': GREEN, 'Assists': CYAN, 'Clean sheets': '#4a90e2', 'Def. contributions': YELLOW,
              'Saves': '#4a90e2', 'Penalty saves': '#4a90e2', 'Bonus': '#ffb020', 'Deductions': PINK, 'Other': MUTED}
    items = sorted(parts.items(), key=lambda kv: -kv[1])
    fig = go.Figure(go.Bar(y=[a for a, _ in items][::-1], x=[b for _, b in items][::-1], orientation='h',
                           marker_color=[colors.get(a, MUTED) for a, _ in items][::-1], text=[f'{b:+.0f}' if b < 0 else f'{b:.0f}' for _, b in items][::-1],
                           textposition='auto', hovertemplate='%{y}: %{x:.0f} pts<extra></extra>'))
    fig.update_xaxes(title='season points')
    return fig


def chances_table(P, pid, gws, n=3):
    """The model's chances for the next n gameweeks, as rows of (GW, opponent, xp, chances)."""
    rows = []
    for g in gws[:n]:
        if f'xp_{g}' not in P: continue
        r = P.loc[pid]
        rows.append(dict(gw=g, opp=str(r.get(f'opp_{g}') or 'BLANK'), xp=float(r[f'xp_{g}']),
                         p60=float(r.get(f'p_60_{g}', np.nan)), goal=float(r.get(f'p_goal_{g}', np.nan)),
                         assist=float(r.get(f'p_assist_{g}', np.nan)), cs=float(r.get(f'p_cs_{g}', np.nan)),
                         dc=float(r.get(f'p_dc_{g}', np.nan)), bonus=float(r.get(f'xb_{g}', np.nan))))
    return rows


def rank_in_position(P, pid, col):
    """(rank, out of) for player pid on column col among available players in his position."""
    pos = P.at[pid, 'pos']; peers = P[(P.pos == pos) & (P.status != 'u')][col].dropna()
    return int((peers > P.at[pid, col]).sum()) + 1, len(peers)


def model_record(TP, pid, season='2026-27'):
    """How close the model has been for him this season: average predicted vs actual per gameweek played."""
    if TP is None: return None
    t = TP[(TP.season == season) & (TP.element == pid)]
    if t.empty: return None
    g = t.groupby('gw').agg(pred=('blend', 'sum'), pts=('total_points', 'sum'))
    return dict(gws=len(g), pred=g.pred.sum(), pts=g.pts.sum(), mae=(g.pts - g.pred).abs().mean())
