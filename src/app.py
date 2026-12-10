import os
import sys
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.append(os.path.dirname(__file__))

import dashboard_data as dd
import ui
from inference import GamePredictor
from matchups import FEATURES
from train import feature_weights

st.set_page_config(page_title="Predictor de Resultados NBA", page_icon="🏀", layout="wide",
                   initial_sidebar_state="collapsed")
ui.inject_css()


# ─────────────────────────────────────────────────────────────── cached data

@st.cache_resource(ttl=900)
def load_predictor():
    predictor = GamePredictor()
    predictor.load_injury_report()  # re-downloaded at most every 15 minutes
    return predictor


@st.cache_resource
def load_model():
    return joblib.load('models/nba_model.joblib')


@st.cache_data
def load_games():
    return pd.read_csv('data/raw_nba_data.csv')


@st.cache_data
def load_test_predictions():
    return pd.read_csv('data/test_predictions.csv', parse_dates=['GAME_DATE'])


@st.cache_data
def load_metrics():
    m = pd.read_csv('data/test_metrics.csv')
    mm = pd.read_csv('data/market_metrics.csv') if os.path.exists('data/market_metrics.csv') else None
    return m, mm


@st.cache_data(ttl=600, show_spinner="Cargando los juegos de hoy, el reporte de lesiones y los precios de Kalshi...")
def live_view():
    """Today's games; building it also logs pre-tip-off predictions (at most every 10 min)."""
    return dd.day_view_live(load_predictor())


@st.cache_data(show_spinner=False)
def replay_view(date_str):
    return dd.day_view_replay(date_str)


@st.cache_data(show_spinner=False)
def replay_dates():
    return dd.replay_dates()


@st.cache_data(ttl=600, show_spinner=False)
def trend_live(event_ticker):
    return dd.market_trend_live(event_ticker)


@st.cache_data(show_spinner=False)
def trend_replay(event_ticker, home_abbr, tip):
    try:
        return dd.market_trend_replay(event_ticker, home_abbr, tip)
    except Exception:
        return pd.DataFrame(columns=['TIME_ET', 'PROB'])


@st.cache_data(ttl=3600, show_spinner=False)
def upcoming_live():
    try:
        return dd.upcoming_live()
    except Exception:
        return []


# ─────────────────────────────────────────────────────────────── shared pieces

def fmt_tip(t):
    return '' if t is None or pd.isna(t) else pd.Timestamp(t).strftime('%I:%M %p').lstrip('0')


_DIAS_ABBR = ['lun', 'mar', 'mié', 'jue', 'vie', 'sáb', 'dom']
_DIAS = ['lunes', 'martes', 'miércoles', 'jueves', 'viernes', 'sábado', 'domingo']
_MESES = ['enero', 'febrero', 'marzo', 'abril', 'mayo', 'junio', 'julio', 'agosto', 'septiembre', 'octubre', 'noviembre', 'diciembre']
_MESES_ABBR = ['ene', 'feb', 'mar', 'abr', 'may', 'jun', 'jul', 'ago', 'sep', 'oct', 'nov', 'dic']


def fmt_fecha(ts):
    """'10 dic 2026'."""
    t = pd.Timestamp(ts)
    return f"{t.day} {_MESES_ABBR[t.month - 1]} {t.year}"


def fmt_fecha_dia(ts):
    """'mié 10 dic 2026'."""
    t = pd.Timestamp(ts)
    return f"{_DIAS_ABBR[t.weekday()]} {t.day} {_MESES_ABBR[t.month - 1]} {t.year}"


def fmt_fecha_larga(ts):
    """'Miércoles 10 de diciembre de 2026'."""
    t = pd.Timestamp(ts)
    return f"{_DIAS[t.weekday()].capitalize()} {t.day} de {_MESES[t.month - 1]} de {t.year}"


def fmt_hora(ts):
    """'2:15 PM'."""
    return pd.Timestamp(ts).strftime('%I:%M %p').lstrip('0')


def fmt_fecha_hora(ts):
    """'8 dic 2026, 2:15 PM'."""
    return f"{fmt_fecha(ts)}, {fmt_hora(ts)}"


def sidebar():
    try:
        state = pd.read_csv('data/team_state.csv', parse_dates=['LAST_GAME_DATE'])
        m, mm = load_metrics()
        m = m.set_index('model')
        shipped = m[m['shipped']].index[0]
        st.sidebar.markdown("### Modelo")
        st.sidebar.caption(f"{shipped}")
        st.sidebar.caption(f"Datos hasta el {fmt_fecha(state['LAST_GAME_DATE'].max())}")
        st.sidebar.caption(f"Walk-forward (prueba): log loss {m.loc[shipped, 'log_loss']:.3f}, "
                           f"AUC {m.loc[shipped, 'roc_auc']:.3f} (solo Elo {m.loc['Elo only (logistic)', 'log_loss']:.3f} / "
                           f"{m.loc['Elo only (logistic)', 'roc_auc']:.3f})")
        if mm is not None:
            mm = mm.set_index('model')
            st.sidebar.caption(f"Contra Kalshi en {int(mm['games'].iloc[0])} juegos: modelo {mm.loc[shipped, 'log_loss']:.3f}, "
                               f"mercado {mm.loc['Kalshi pre-tip-off price', 'log_loss']:.3f} (menor es mejor)")
    except (FileNotFoundError, KeyError, IndexError):
        st.sidebar.caption("Ejecuta data_pipeline.py y train.py para generar las métricas")


def metric_tiles():
    try:
        m, mm = load_metrics()
    except FileNotFoundError:
        return
    m = m.set_index('model')
    shipped = m[m['shipped']].index[0]
    elo = m.loc['Elo only (logistic)']
    tiles = [
        ('Log loss (prueba)', f"{m.loc[shipped, 'log_loss']:.3f}", f"Solo Elo {elo['log_loss']:.3f} · menor es mejor"),
        ('AUC (prueba)', f"{m.loc[shipped, 'roc_auc']:.3f}", f"Solo Elo {elo['roc_auc']:.3f}"),
        ('Precisión', f"{m.loc[shipped, 'accuracy']:.1%}", '1,762 juegos walk-forward'),
    ]
    if mm is not None:
        mm = mm.set_index('model')
        tiles.append(('Contra Kalshi (log loss)', f"{mm.loc[shipped, 'log_loss']:.3f} / "
                      f"{mm.loc['Kalshi pre-tip-off price', 'log_loss']:.3f}",
                      f"modelo / mercado en {int(mm['games'].iloc[0])} juegos · el mercado es mejor"))
    ui.html_block('<div class="cv-tiles">' + ''.join(
        f'<div class="cv-tile"><div class="k">{ui.esc(k)}</div><div class="v">{ui.esc(v)}</div>'
        f'<div class="s">{ui.esc(s)}</div></div>' for k, v, s in tiles) + '</div>')


def gap_pill(model, market):
    if market is None or pd.isna(market):
        return ui.pill('SIN MERCADO', 'neutral')
    gap = (model - market) * 100
    if abs(gap) >= 5:
        return ui.pill(f'DIF. {gap:+.0f}', 'warn')
    return ui.pill('EN LÍNEA', 'neutral')


# ─────────────────────────────────────────────────────────────── dashboard

def matchup_card(g, games):
    hw, hl = dd.team_record(games, g['HOME_TEAM'], g['GAME_DATE'])
    aw, al = dd.team_record(games, g['AWAY_TEAM'], g['GAME_DATE'])
    final = g.get('HOME_PTS') is not None
    if final:
        a_cls = 'win' if not g['HOME_WIN'] else ''
        h_cls = 'win' if g['HOME_WIN'] else ''
        middle = (f'<div><span class="cv-score {a_cls}">{g["AWAY_PTS"]}</span>'
                  f'<span class="cv-vs">&nbsp;–&nbsp;</span><span class="cv-score {h_cls}">{g["HOME_PTS"]}</span>'
                  f'<div class="cv-small" style="text-align:center">FINAL</div></div>')
    else:
        middle = '<div class="cv-vs">en</div>'
    tip = fmt_tip(g.get('TIP_TIME_ET'))
    meta = ' · '.join(x for x in [f"{tip} ET" if tip else '', dd.arena_name(g['HOME_ABBR']),
                                  f"{fmt_fecha_dia(g['GAME_DATE'])}"] if x)
    body = f"""
    <div class="cv-matchup">
      <div class="cv-team">{ui.badge(g['AWAY_ABBR'], 'lg')}
        <div class="cv-team-name">{ui.esc(g['AWAY_TEAM'])}</div><div class="cv-team-rec">Visitante · {aw}-{al}</div></div>
      {middle}
      <div class="cv-team">{ui.badge(g['HOME_ABBR'], 'lg')}
        <div class="cv-team-name">{ui.esc(g['HOME_TEAM'])}</div><div class="cv-team-rec">Local · {hw}-{hl}</div></div>
    </div>
    <div class="cv-meta">{ui.esc(meta)}</div>"""
    ui.html_block(ui.card('Enfrentamiento', body))


def dd_result_text(g):
    """'CHA by 27' from a finished game's score."""
    m = g['HOME_PTS'] - g['AWAY_PTS']
    return f"{g['HOME_ABBR'] if m > 0 else g['AWAY_ABBR']} por {abs(m)}"


def probability_card(g):
    p, m = g['MODEL_HOME_PROB'], g.get('MARKET_HOME_PROB')
    has_m = m is not None and not pd.isna(m)
    fav = g['HOME_ABBR'] if p >= 0.5 else g['AWAY_ABBR']
    split = (f'<div class="cv-split"><div style="width:{(1 - p) * 100:.1f}%;background:{ui.AWAY_SIDE}"></div>'
             f'<div style="width:{p * 100:.1f}%;background:{ui.HOME_SIDE}"></div></div>'
             f'<div style="display:flex;justify-content:space-between" class="cv-small">'
             f'<span>{ui.esc(g["AWAY_ABBR"])} {ui.pct(1 - p)}</span><span>{ui.esc(g["HOME_ABBR"])} {ui.pct(p)}</span></div>')
    gap = '' if not has_m else f'{(p - m) * 100:+.1f}'
    cells = f"""
    <div class="cv-prob-grid">
      <div class="cv-prob-cell"><div class="cv-prob-label">Modelo · gana {ui.esc(g['HOME_ABBR'])}</div>
        <div class="cv-prob-val" style="color:#8fbcf3">{ui.pct(p, 1)}</div></div>
      <div class="cv-prob-cell"><div class="cv-prob-label">Kalshi · gana {ui.esc(g['HOME_ABBR'])}</div>
        <div class="cv-prob-val" style="color:#f19a75">{ui.pct(m, 1) if has_m else 'n/a'}</div></div>
      <div class="cv-prob-cell"><div class="cv-prob-label">Diferencia</div>
        <div class="cv-prob-val">{gap if has_m else 'n/a'}<span class="sub">{'pts' if has_m else ''}</span></div>
        <div style="margin-top:4px">{gap_pill(p, m)}</div></div>
    </div>{split}"""
    if g.get('SPREAD_TEXT'):
        actual = ''
        if g.get('HOME_PTS') is not None:
            actual = (f'<div class="cv-prob-cell"><div class="cv-prob-label">Resultado real</div>'
                      f'<div class="cv-prob-val">{ui.esc(dd_result_text(g))}</div></div>')
        cells += f"""
    <div class="cv-prob-grid" style="margin-top:10px">
      <div class="cv-prob-cell"><div class="cv-prob-label">Diferencia del modelo</div>
        <div class="cv-prob-val" style="color:#8fbcf3">{ui.esc(g['SPREAD_TEXT'])}</div></div>
      <div class="cv-prob-cell"><div class="cv-prob-label">Diferencia de Kalshi</div>
        <div class="cv-prob-val" style="color:#f19a75">{ui.esc(g.get('MARKET_SPREAD_TEXT') or 'n/a')}</div></div>
      {actual}
    </div>"""
        if g.get('TOSS_UP'):
            cells += ('<div class="cv-small" style="margin-top:8px">⚠ La probabilidad y la diferencia apuntan a '
                      'favoritos distintos: este juego está casi empatado.</div>')
    sub = f"El modelo favorece a {fav}"
    if g.get('HOME_WIN') is not None:
        winner = g['HOME_ABBR'] if g['HOME_WIN'] else g['AWAY_ABBR']
        right = (p >= 0.5) == bool(g['HOME_WIN'])
        sub += f" · {winner} ganó · " + ("modelo acertó" if right else "modelo falló")
    ui.html_block(ui.card('Probabilidad de victoria', cells, sub=sub))


def trend_card(g):
    with st.container(key=f"card-trend"):
        if g['MODE'] == 'replay':
            t = trend_replay(g.get('EVENT_TICKER'), g['HOME_ABBR'], g.get('TIP_TIME_ET'))
            sub = 'Promedio horario de Kalshi antes del inicio'
        else:
            t = trend_live(g.get('EVENT_TICKER')) if g.get('EVENT_TICKER') else pd.DataFrame()
            sub = 'Precios de Kalshi registrados hoy'
        ui.card_title(f"Tendencia del mercado · probabilidad de que gane {g['HOME_ABBR']}", sub)
        if t is None or len(t) < 2:
            ui.html_block('<div class="cv-muted">Aún no hay suficientes precios registrados. Cada actualización o '
                          'visita a esta página agrega uno.</div>')
            return
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=t['TIME_ET'], y=t['PROB'] * 100, mode='lines', name='Kalshi',
                                 line=dict(color=ui.MARKET, width=2),
                                 hovertemplate='%{x|%d/%m %I:%M %p}<br>Kalshi %{y:.1f}%<extra></extra>'))
        fig.add_trace(go.Scatter(x=[t['TIME_ET'].min(), t['TIME_ET'].max()], y=[g['MODEL_HOME_PROB'] * 100] * 2,
                                 mode='lines', name='Modelo', line=dict(color=ui.MODEL, width=2, dash='dash'),
                                 hovertemplate='Model %{y:.1f}%<extra></extra>'))
        lo = min(t['PROB'].min(), g['MODEL_HOME_PROB']) * 100
        hi = max(t['PROB'].max(), g['MODEL_HOME_PROB']) * 100
        pad = max(4, (hi - lo) * 0.25)
        fig.update_yaxes(range=[max(0, lo - pad), min(100, hi + pad)], ticksuffix='%')
        fig.update_xaxes(tickformat='%-I %p<br>%d/%m')
        fig.update_layout(hovermode='x unified')
        ui.plotly_layout(fig, height=230)
        st.plotly_chart(fig, use_container_width=True, config=ui.PLOTLY_CONFIG)


FORM_ROWS = [  # (label, column, format, higher is better)
    ('Elo', 'PRE_GAME_ELO', '{:.0f}', True),
    ('Pts netos / juego (últ. 10)', 'ROLLING_PLUS_MINUS', '{:+.1f}', True),
    ('eFG% (últ. 10)', 'ROLLING_eFG_PCT', '{:.1%}', True),
    ('Pérdidas % (últ. 10)', 'ROLLING_TOV_PCT', '{:.1%}', False),
    ('Rebotes of. % (últ. 10)', 'ROLLING_ORB_PCT', '{:.1%}', True),
    ('Pts permitidos /100 (últ. 10)', 'ROLLING_DEF_RATING', '{:.1f}', False),
    ('Victorias en los últimos 5', 'WIN_STREAK', '{:.0f}', True),
]


def form_card(g):
    if g['MODE'] == 'replay':
        h, a = dd.team_form_replay(g['GAME_ID'], g['HOME_ID']), dd.team_form_replay(g['GAME_ID'], g['AWAY_ID'])
    else:
        state = load_predictor().state
        h, a = dd.team_form_live(state, g['HOME_TEAM']), dd.team_form_live(state, g['AWAY_TEAM'])
    if h is None or a is None:
        ui.html_block(ui.card('Forma del equipo', '<div class="cv-muted">No hay datos de forma para este juego.</div>'))
        return
    rows = [f'<div class="cv-form-head">{ui.badge(g["AWAY_ABBR"])}'
            f'<span class="cv-small">antes del inicio</span>{ui.badge(g["HOME_ABBR"])}</div>']
    for label, col, fmt, higher in FORM_ROWS:
        hv, av = h.get(col), a.get(col)
        if hv is None or av is None or pd.isna(hv) or pd.isna(av):
            continue
        lo, hi = min(hv, av), max(hv, av)
        span = (hi - lo) or 1.0
        # bar length: share of the pair's combined range, so the better side is visibly longer
        base = lo - span
        aw, hw = (av - base) / (hi - base) * 100, (hv - base) / (hi - base) * 100
        a_better = (av > hv) if higher else (av < hv)
        h_better = (hv > av) if higher else (hv < av)
        rows.append(
            f'<div class="cv-form-label">{ui.esc(label)}</div>'
            f'<div class="cv-form-row">'
            f'<span class="cv-form-val {"better" if a_better else ""}">{fmt.format(av)}</span>'
            f'<div class="cv-track left"><div style="width:{aw:.0f}%;background:{ui.AWAY_SIDE if a_better else "rgba(147,160,184,0.45)"}"></div></div>'
            f'<div class="cv-track"><div style="width:{hw:.0f}%;background:{ui.HOME_SIDE if h_better else "rgba(147,160,184,0.45)"}"></div></div>'
            f'<span class="cv-form-val {"better" if h_better else ""}" style="text-align:right">{fmt.format(hv)}</span>'
            f'</div>')
    ui.html_block(ui.card('Forma del equipo', ''.join(rows), sub='la barra de color = el mejor lado'))


def injury_card(g):
    def team_block(abbr, listed):
        if listed is None:
            return (f'<div style="margin-bottom:8px">{ui.badge(abbr)} '
                    f'<span class="cv-small">sin reporte para este juego</span></div>')
        g_league = [x for x in listed if str(x[1]).startswith('G League')]
        listed = [x for x in listed if not str(x[1]).startswith('G League')]
        gl_note = f'<div class="cv-small">+{len(g_league)} G League / two-way</div>' if g_league else ''
        if not listed:
            return (f'<div style="margin-bottom:8px">{ui.badge(abbr)} <span class="cv-small">nadie listado como fuera</span>'
                    f'{gl_note}</div>')
        items = ''.join(
            f'<div class="cv-inj"><span class="cv-inj-name">{ui.esc(name)}</span>'
            f'<span class="cv-inj-reason">{ui.esc(str(reason).replace("Injury/Illness-", "") or "Fuera")}</span></div>'
            for name, reason in listed[:8])
        more = f'<div class="cv-small">+{len(listed) - 8} más</div>' if len(listed) > 8 else ''
        return f'<div style="margin-bottom:10px">{ui.badge(abbr)}<div style="margin-top:4px">{items}{more}{gl_note}</div></div>'

    sub = 'Fuera, último reporte antes del inicio' if g['MODE'] == 'replay' else 'Fuera, último reporte'
    ui.html_block(ui.card('Reporte de lesiones', team_block(g['AWAY_ABBR'], g.get('AWAY_OUT')) +
                          team_block(g['HOME_ABBR'], g.get('HOME_OUT')), sub=sub))


def markets_card(games_today, selected_id, mode):
    rows = []
    for g in games_today:
        p, m = g['MODEL_HOME_PROB'], g.get('MARKET_HOME_PROB')
        has_m = m is not None and not pd.isna(m)
        cls = ' class="sel"' if g['GAME_ID'] == selected_id else (' class="hl"' if has_m and abs(p - m) >= 0.05 else '')
        result = ''
        if mode == 'replay':
            right = (p >= 0.5) == bool(g['HOME_WIN'])
            result = f'<td>{ui.pill("✓ ACERTÓ" if right else "✗ FALLÓ", "good" if right else "crit")}</td>'
        rows.append(
            f'<tr{cls}><td class="cv-game">{ui.badge(g["AWAY_ABBR"], "sm")} <span class="cv-small">@</span> {ui.badge(g["HOME_ABBR"], "sm")}</td>'
            f'<td class="num" style="color:#8fbcf3;font-weight:700">{ui.pct(p)}</td>'
            f'<td class="num" style="color:#f19a75;font-weight:700">{ui.pct(m) if has_m else "n/a"}</td>'
            f'<td>{gap_pill(p, m)}</td>'
            f'<td class="cv-small" style="white-space:nowrap">{ui.esc(g.get("SPREAD_TEXT") or "–")}'
            f'{" · " + ui.esc(g["MARKET_SPREAD_TEXT"]) if g.get("MARKET_SPREAD_TEXT") else ""}'
            f'{" ⚠" if g.get("TOSS_UP") else ""}</td>{result}</tr>')
    head = ('<tr><th>Juego</th><th class="num">Modelo</th><th class="num">Kalshi</th><th>Diferencia</th>'
            '<th>Diferencia · Kalshi</th>' + ('<th>El modelo acertó</th>' if mode == 'replay' else '') + '</tr>')
    body = f'<table class="cv-table">{head}{"".join(rows)}</table>' \
           f'<div class="cv-small" style="margin-top:8px">Probabilidad de que gane el local; las diferencias van con el favorito primero '            f'(⚠ = la probabilidad y la diferencia no coinciden, casi un empate). Kalshi = promedio de la ' \
           f'oferta y demanda YES en su mercado de juegos NBA (los precios detrás de las picks de PrizePicks). Diferencias menores a 5 puntos ' \
           f'están dentro de comisiones y ruido; en juegos pasados el mercado fue más preciso que el modelo.</div>'
    ui.html_block(ui.card('Mercados · Kalshi', body, sub=f'{len(games_today)} juegos'))


def drivers_card(g):
    with st.container(key="card-drivers"):
        ui.card_title('Qué mueve al modelo', f"hacia {g['HOME_ABBR']} (derecha) o {g['AWAY_ABBR']} (izquierda)")
        if not g.get('FEATURES'):
            ui.html_block('<div class="cv-muted">No hay datos de factores para este juego.</div>')
            return
        c = dd.contributions(load_model(), g['FEATURES']).head(7).iloc[::-1]
        pts = c['contribution'] * 25  # slope of the logistic curve at 50%: approx. win-probability points
        colors = [ui.HOME_SIDE if v >= 0 else ui.AWAY_SIDE for v in pts]
        fig = go.Figure(go.Bar(
            x=pts, y=c['label'], orientation='h', marker=dict(color=colors, cornerradius=4),
            customdata=np.stack([c['value']], axis=-1),
            hovertemplate='%{y}<br>≈ %{x:+.1f} pts de probabilidad<br>diferencia %{customdata[0]:.3g}<extra></extra>'))
        fig.add_vline(x=0, line_color='rgba(147,160,184,0.4)', line_width=1)
        fig.update_xaxes(ticksuffix=' pts')
        ui.plotly_layout(fig, height=250, legend=False)
        st.plotly_chart(fig, use_container_width=True, config=ui.PLOTLY_CONFIG)
        note = 'Efecto aproximado de cada diferencia local menos visitante, según el modelo actual.'
        if g['MODE'] == 'replay':
            note += ' La probabilidad de la repetición viene del modelo walk-forward entrenado antes de esa fecha.'
        ui.html_block(f'<div class="cv-small">{note}</div>')


def upcoming_card(mode, current_date, all_dates):
    if mode.lower() == 'replay':
        later = [d for d in all_dates if d > current_date]
        if not later:
            ui.html_block(ui.card('Próximo día de juegos', '<div class="cv-muted">Último día del periodo de prueba.</div>'))
            return
        nxt = later[0]
        games_next = replay_view(str(nxt.date()))
        rows = ''.join(
            f'<tr><td class="cv-game">{ui.badge(g["AWAY_ABBR"], "sm")} <span class="cv-small">@</span> {ui.badge(g["HOME_ABBR"], "sm")}</td>'
            f'<td class="num" style="color:#8fbcf3;font-weight:700">{ui.pct(g["MODEL_HOME_PROB"])}</td></tr>'
            for g in games_next[:6])
        ui.html_block(ui.card('Próximo día de juegos', f'<table class="cv-table">{rows}</table>', sub=fmt_fecha_dia(nxt)))
        return
    up = upcoming_live()
    if not up:
        ui.html_block(ui.card('Próximos juegos', '<div class="cv-muted">No hay juegos de temporada regular en los próximos 3 días. '
                                           'La temporada 2026-27 empieza el 20 de octubre.</div>'))
        return
    abbr = dd.team_abbrs()
    rows = ''.join(
        f'<tr><td class="cv-small">{fmt_fecha_dia(r["GAME_DATE"])}</td>'
        f'<td class="cv-game">{ui.badge(abbr.get(r["AWAY_TEAM"], "?"), "sm")} <span class="cv-small">@</span> {ui.badge(abbr.get(r["HOME_TEAM"], "?"), "sm")}</td>'
        f'<td class="cv-small">{fmt_tip(r.get("TIP_TIME_ET"))}</td></tr>' for r in up[:8])
    ui.html_block(ui.card('Próximos juegos', f'<table class="cv-table">{rows}</table>'))


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FULL_REFRESH_STEPS = [
    ('Descargando juegos nuevos de ESPN', 'backfill_espn.py'),
    ('Reconstruyendo factores', 'src/data_pipeline.py'),
    ('Reentrenando y repitiendo la evaluación walk-forward', 'src/train.py'),
    ('Guardando el último reporte de lesiones', 'src/injury_reports.py'),
]


def run_script(path):
    """Run one pipeline script in a separate process (fresh imports); raise with its output on failure."""
    import subprocess
    proc = subprocess.run([sys.executable, '-u', path], cwd=ROOT, capture_output=True, text=True,
                          env={**os.environ, 'PYTHONIOENCODING': 'utf-8'})
    if proc.returncode != 0:
        tail = '\n'.join((proc.stdout + proc.stderr).strip().splitlines()[-15:])
        raise RuntimeError(f"{path} failed:\n{tail}")
    return proc.stdout


def refresh_bar():
    """Data freshness and the two refresh buttons."""
    try:
        state = pd.read_csv('data/team_state.csv', parse_dates=['LAST_GAME_DATE'])
        data_through = fmt_fecha(state['LAST_GAME_DATE'].max())
    except FileNotFoundError:
        data_through = 'sin datos'
    trained = (fmt_fecha_hora(datetime.fromtimestamp(os.path.getmtime('models/nba_model.joblib')))
               if os.path.exists('models/nba_model.joblib') else 'sin entrenar')
    report = load_predictor().report
    report_txt = 'ninguno' if report is None else f"{fmt_fecha_hora(report['REPORT_TIME'].max())} ET"

    info, b1, b2 = st.columns([3.2, 1, 1], vertical_alignment='center')
    with info:
        ui.html_block(f'<div class="cv-small">Juegos hasta el <b>{data_through}</b> · modelo entrenado {trained} · '
                      f'último reporte de lesiones {report_txt}</div>')
    with b1:
        quick = st.button('↻ Actualizar lesiones y momios', use_container_width=True,
                          help='Vuelve a descargar el último reporte de lesiones y los precios de Kalshi, recalcula las '
                               'predicciones de hoy y las registra. Tarda unos segundos. Úsalo poco antes del inicio.')
    with b2:
        full = st.button('⟳ Actualización completa', use_container_width=True,
                         help='Descarga los resultados nuevos, reconstruye los factores y reentrena el modelo. Tarda unos '
                              'minutos. Úsalo la mañana después de los juegos.')
    if quick:
        load_predictor.clear()
        live_view.clear()
        trend_live.clear()
        upcoming_live.clear()
        st.session_state['refresh_msg'] = ('success', 'Reporte de lesiones y precios de Kalshi actualizados; las '
                                                      'predicciones de hoy se registraron de nuevo.')
        st.rerun()
    if full:
        with st.status('Actualizando datos...', expanded=True) as status:
            try:
                for label, path in FULL_REFRESH_STEPS:
                    status.write(f"{label}...")
                    if path == 'src/injury_reports.py':
                        try:
                            run_script(path)       # offseason or report outage is not fatal
                        except RuntimeError as e:
                            status.write(f"Omitido: {str(e).splitlines()[-1]}")
                        continue
                    run_script(path)
            except RuntimeError as e:
                status.update(label='La actualización falló', state='error')
                st.error(str(e))
                return
            status.update(label='Actualización completa', state='complete')
        st.cache_data.clear()
        st.cache_resource.clear()
        st.session_state['refresh_msg'] = ('success', 'Datos actualizados y modelo reentrenado.')
        st.rerun()
    msg = st.session_state.pop('refresh_msg', None)
    if msg:
        st.toast(msg[1], icon='✅')


def page_dashboard():
    games_all = load_games()
    try:
        live = live_view()
    except Exception as e:
        live = []
        st.warning(f"Cartelera en vivo no disponible: {e}")
    dates = replay_dates()
    date_list = list(dates.index)

    # Header: brand + date, mode switch, replay date
    head_l, head_r = st.columns([3, 2], vertical_alignment='bottom')
    default_mode = 'En vivo' if live else 'Repetición'
    with head_r:
        c1, c2 = st.columns([1, 1.6], vertical_alignment='bottom')
        with c1:
            mode = st.segmented_control('Modo', ['En vivo', 'Repetición'], default=default_mode, key='mode',
                                        label_visibility='collapsed') or default_mode
        with c2:
            if mode == 'Repetición':
                labels = {d: f"{fmt_fecha_dia(d)} · {int(dates.loc[d, 'games'])} juegos" for d in reversed(date_list)}
                day = st.selectbox('Día de repetición', list(labels), format_func=labels.get, key='replay_day',
                                   label_visibility='collapsed')
    if mode == 'En vivo':
        games_today = live
        day = pd.Timestamp.now().normalize()
        subtitle = 'En vivo · las predicciones se registran antes del inicio'
    else:
        games_today = replay_view(str(pd.Timestamp(day).date()))
        subtitle = 'Repetición · predicciones walk-forward hechas antes de estos juegos, precio de Kalshi al inicio'
    with head_l:
        ui.html_block(f'<div class="cv-header"><div><div class="cv-brand">🏀 Predictor de Resultados NBA</div>'
                      f'<div class="cv-date">{fmt_fecha_larga(day)}</div>'
                      f'<div class="cv-mode">{ui.esc(subtitle)}</div></div></div>')
    refresh_bar()

    if not games_today:
        metric_tiles()
        ui.html_block(ui.card('Sin juegos', '<div class="cv-muted">No hay juegos de temporada regular hoy. '
                                          'Cambia a <b>Repetición</b> para ver un día pasado.</div>'))
        upcoming_card('Live', None, date_list)
        return

    ids = [g['GAME_ID'] for g in games_today]
    if st.session_state.get('game') not in ids:
        st.session_state['game'] = ids[0]

    left, mid, right = st.columns([1.15, 2.25, 1.6], gap='medium')
    with left:
        with st.container(key='card-games'):
            ui.card_title("Juegos de hoy" if mode == 'En vivo' else 'Juegos', 'modelo · % de victoria local')
            for g in games_today:
                if g.get('HOME_PTS') is not None:
                    detail = f"{g['AWAY_PTS']}–{g['HOME_PTS']}"
                else:
                    detail = fmt_tip(g.get('TIP_TIME_ET')) or g.get('STATUS', '')
                label = f"{g['AWAY_ABBR']} @ {g['HOME_ABBR']} · {detail} · {ui.pct(g['MODEL_HOME_PROB'])}"
                if st.button(label, key=f"game-{g['GAME_ID']}",
                             type='primary' if g['GAME_ID'] == st.session_state['game'] else 'secondary'):
                    st.session_state['game'] = g['GAME_ID']
                    st.rerun()
    g = next(x for x in games_today if x['GAME_ID'] == st.session_state['game'])

    with mid:
        matchup_card(g, games_all)
        probability_card(g)
        trend_card(g)
        c1, c2 = st.columns([1, 1], gap='small')
        with c1:
            form_card(g)
        with c2:
            injury_card(g)
    with right:
        markets_card(games_today, g['GAME_ID'], 'replay' if mode == 'Repetición' else 'live')
        drivers_card(g)
        upcoming_card('Replay' if mode == 'Repetición' else 'Live', pd.Timestamp(day), date_list)


# ─────────────────────────────────────────────────────────────── markets

def page_markets():
    ui.html_block('<div class="cv-header"><div><div class="cv-brand">Mercados</div>'
                  '<div class="cv-date">Modelo vs Kalshi</div>'
                  '<div class="cv-mode">Juegos de prueba del walk-forward, con el precio de Kalshi al inicio</div></div></div>')
    metric_tiles()
    preds = load_test_predictions()
    if not os.path.exists('data/market_history.csv'):
        st.info("Primero ejecuta `python src/market_odds.py --history` y `python src/train.py` (los datos de Kalshi se quedan locales).")
        return
    market = pd.read_csv('data/market_history.csv', dtype={'GAME_ID': str})
    market['GAME_ID'] = market['GAME_ID'].astype(int)
    d = preds.merge(market[['GAME_ID', 'MARKET_HOME_PROB']], on='GAME_ID').dropna(subset=['MARKET_HOME_PROB'])
    if d.empty:
        st.info("Primero ejecuta `python src/market_odds.py --history` y `python src/train.py`.")
        return
    c1, c2 = st.columns([1.2, 1], gap='medium')
    with c1:
        with st.container(key='card-scatter'):
            ui.card_title('Modelo vs mercado, juego por juego', f'{len(d)} juegos · probabilidad de victoria local')
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=[0, 100], y=[0, 100], mode='lines', name='Iguales',
                                     line=dict(color='rgba(147,160,184,0.45)', width=1, dash='dot'), hoverinfo='skip'))
            fig.add_trace(go.Scatter(
                x=d['MARKET_HOME_PROB'] * 100, y=d['MODEL_PROB'] * 100, mode='markers', name='Juego',
                marker=dict(color=ui.MODEL, size=8, opacity=0.55, line=dict(color='#131c2e', width=1)),
                customdata=np.stack([d['GAME_DATE'].map(fmt_fecha), d['TARGET']], axis=-1),
                hovertemplate='%{customdata[0]}<br>Kalshi %{x:.0f}% · modelo %{y:.0f}%<br>ganó el local: %{customdata[1]}<extra></extra>'))
            fig.update_xaxes(title_text='Kalshi: % de victoria local', range=[0, 100], ticksuffix='%')
            fig.update_yaxes(title_text='Modelo: % de victoria local', range=[0, 100], ticksuffix='%')
            ui.plotly_layout(fig, height=380, legend=False)
            st.plotly_chart(fig, use_container_width=True, config=ui.PLOTLY_CONFIG)
    with c2:
        gap = (d['MODEL_PROB'] - d['MARKET_HOME_PROB']) * 100
        big = d[gap.abs() >= 5]
        def ll(p, y):
            p = np.clip(p, 1e-6, 1 - 1e-6)
            return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())
        model_right = ((big['MODEL_PROB'] >= 0.5) == big['TARGET']).mean() if len(big) else np.nan
        market_right = ((big['MARKET_HOME_PROB'] >= 0.5) == big['TARGET']).mean() if len(big) else np.nan
        model_ll, market_ll = ll(big['MODEL_PROB'], big['TARGET']), ll(big['MARKET_HOME_PROB'], big['TARGET'])
        verdict = ("En estos juegos las probabilidades del mercado fueron más precisas (menor log loss), aunque "
                   "ambos acertaron una parte parecida de ganadores." if market_ll < model_ll else
                   "En estos juegos las probabilidades del modelo fueron al menos tan precisas como las del mercado.")
        body = (f'<table class="cv-table">'
                f'<tr><th>Diferencia de 5+ puntos</th><th class="num">Modelo</th><th class="num">Kalshi</th></tr>'
                f'<tr><td>Juegos</td><td class="num" colspan="2">{len(big)} de {len(d)}</td></tr>'
                f'<tr><td>Acertó al ganador</td><td class="num">{model_right:.1%}</td>'
                f'<td class="num">{market_right:.1%}</td></tr>'
                f'<tr><td>Log loss (menor es mejor)</td><td class="num">{model_ll:.3f}</td>'
                f'<td class="num">{market_ll:.3f}</td></tr></table>'
                f'<div class="cv-small" style="margin-top:8px">{verdict} Diferencia mediana en los {len(d)} juegos: '
                f'{gap.abs().median():.1f} pts.</div>')
        ui.html_block(ui.card('Grandes desacuerdos', body))
        with st.container(key='card-gaphist'):
            ui.card_title('Tamaño de la diferencia', 'modelo menos Kalshi, puntos')
            fig = go.Figure(go.Histogram(x=gap, nbinsx=40, marker=dict(color=ui.MODEL, line=dict(color='#131c2e', width=1)),
                                         hovertemplate='%{x} pts: %{y} juegos<extra></extra>'))
            fig.add_vline(x=0, line_color='rgba(147,160,184,0.5)', line_width=1)
            ui.plotly_layout(fig, height=200, legend=False)
            st.plotly_chart(fig, use_container_width=True, config=ui.PLOTLY_CONFIG)


# ─────────────────────────────────────────────────────────────── custom predictor

def page_predictor():
    ui.html_block('<div class="cv-header"><div><div class="cv-brand">Predictor</div>'
                  '<div class="cv-date">Cualquier enfrentamiento, hoy</div>'
                  '<div class="cv-mode">Los jugadores listados como fuera en el reporte de hoy ya están marcados; cámbialos para probar escenarios</div></div></div>')
    refresh_bar()
    predictor = load_predictor()
    teams = predictor.teams()
    c1, c2 = st.columns(2)
    with c1:
        home = st.selectbox('Equipo local', teams, index=teams.index('Boston Celtics') if 'Boston Celtics' in teams else 0)
    with c2:
        away = st.selectbox('Equipo visitante', teams, index=teams.index('Los Angeles Lakers') if 'Los Angeles Lakers' in teams else 1)

    report_time = None if predictor.report is None else pd.Timestamp(predictor.report['REPORT_TIME'].max())
    if report_time is not None and report_time.date() == datetime.now().date():
        st.caption(f"Reporte oficial de lesiones: {fmt_fecha_hora(report_time)} ET.")
    elif report_time is not None:
        st.caption(f"Aún no hay reporte de lesiones para los juegos de hoy (último guardado: {fmt_fecha(report_time)}). "
                   "Marca a los lesionados manualmente.")

    outs = {}
    cols = st.columns(2, gap='medium')
    for side, team, col in [('home', home, cols[0]), ('away', away, cols[1])]:
        with col:
            with st.container(key=f'card-rot-{side}'):
                ui.card_title(f"{'Local' if side == 'home' else 'Visitante'} · {team}", 'marca = fuera')
                listed = set(predictor.report_out(team) or [])
                outs[side] = []
                for i, p in enumerate(predictor.rotation(team).to_dict('records')):
                    star = '⭐ ' if i < 4 else ''
                    if st.checkbox(f"{star}{p['PLAYER_NAME']} ({p['impact_score']:.1f})"
                                   + (' · reporte: FUERA' if p['PLAYER_NAME'] in listed else ''),
                                   value=p['PLAYER_NAME'] in listed, key=f"{side}_out_{team}_{i}"):
                        outs[side].append(p['PLAYER_NAME'])

    if st.button('Predecir', type='primary', use_container_width=True):
        r = predictor.predict(home, away, outs['home'], outs['away'])
        if r['stale_warning']:
            st.warning(r['stale_warning'])
        abbr = dd.team_abbrs()
        g = {'MODE': 'live', 'MODEL_HOME_PROB': r['home_prob'], 'MARKET_HOME_PROB': None,
             'HOME_ABBR': abbr.get(home, home[:3]), 'AWAY_ABBR': abbr.get(away, away[:3]),
             'FEATURES': r['features'].iloc[0].to_dict()}
        probability_card(g)
        drivers_card(g)


# ─────────────────────────────────────────────────────────────── track record

def page_track_record():
    import prediction_log
    ui.html_block('<div class="cv-header"><div><div class="cv-brand">Historial</div>'
                  '<div class="cv-date">Predicciones en vivo</div>'
                  '<div class="cv-mode">La última predicción registrada antes de cada inicio, evaluada cuando hay resultado</div></div></div>')
    record = prediction_log.track_record()
    if record.empty:
        ui.html_block(ui.card('Nada que evaluar aún', (
            '<div class="cv-muted">Aún no hay juegos terminados con predicción registrada. Las predicciones las registran '
            '<code>python src/daily_slate.py</code> (los scripts de actualización lo ejecutan) y el Tablero en días de juego; '
            'los resultados llegan con <code>python src/ingest.py</code>. La temporada regular 2026-27 empieza el '
            '20 de octubre.</div>')))
        return
    tiles = []
    for name, col in [('Modelo', 'MODEL_HOME_PROB'), ('Kalshi', 'MARKET_HOME_PROB')]:
        r = record.dropna(subset=[col])
        if len(r):
            m = prediction_log.running_metrics(r, col).iloc[-1]
            tiles.append((f'Log loss de {name}', f"{m['log_loss']:.3f}", f"{len(r)} juegos · precisión {m['accuracy']:.1%}"))
    ui.html_block('<div class="cv-tiles">' + ''.join(
        f'<div class="cv-tile"><div class="k">{ui.esc(k)}</div><div class="v">{v}</div><div class="s">{ui.esc(s)}</div></div>'
        for k, v, s in tiles) + '</div>')
    with st.container(key='card-running'):
        ui.card_title('Log loss acumulado', 'menor es mejor')
        fig = go.Figure()
        for name, col, color in [('Modelo', 'MODEL_HOME_PROB', ui.MODEL), ('Kalshi', 'MARKET_HOME_PROB', ui.MARKET)]:
            m = prediction_log.running_metrics(record, col)
            if len(m):
                fig.add_trace(go.Scatter(x=m['games'], y=m['log_loss'], mode='lines', name=name,
                                         line=dict(color=color, width=2),
                                         hovertemplate=f'{name}: %{{y:.3f}} after %{{x}} games<extra></extra>'))
        fig.add_hline(y=np.log(2), line_dash='dot', line_color='rgba(147,160,184,0.5)',
                      annotation_text='moneda al aire', annotation_font_color=ui.INK_3)
        fig.update_xaxes(title_text='Juegos')
        ui.plotly_layout(fig, height=300)
        st.plotly_chart(fig, use_container_width=True, config=ui.PLOTLY_CONFIG)
    sa = prediction_log.spread_accuracy(record)
    if sa:
        rows = (f'<tr><td>Juegos con diferencia registrada</td><td class="num">{sa["games"]}</td></tr>'
                f'<tr><td>Error promedio del margen predicho</td><td class="num">{sa["mae"]:.1f} pts</td></tr>')
        if sa.get('vs_line_games'):
            rows += (f'<tr><td>El margen real cayó del lado de la línea del mercado que predijo el modelo</td>'
                     f'<td class="num">{sa["right_side_of_line"]:.1%} de {sa["vs_line_games"]}</td></tr>')
        ui.html_block(ui.card('Precisión de la diferencia', f'<table class="cv-table">{rows}</table>'
                              '<div class="cv-small" style="margin-top:8px">Cerca del 52-53% del lado correcto de la '
                              'línea es más o menos el punto de equilibrio después de comisiones; se necesitan unos cientos de juegos para que '
                              'esto signifique algo.</div>'))
    if len(record) < 100:
        st.caption(f"Solo {len(record)} juegos hasta ahora: estos números se van a mover mucho hasta tener unos cientos.")


# ─────────────────────────────────────────────────────────────── model

def page_model():
    from sklearn.metrics import roc_curve, roc_auc_score
    ui.html_block('<div class="cv-header"><div><div class="cv-brand">Modelo</div>'
                  '<div class="cv-date">Rendimiento walk-forward</div>'
                  '<div class="cv-mode">Todos los números son de juegos que el modelo no había visto cuando los predijo</div></div></div>')
    metric_tiles()
    m, mm = load_metrics()
    preds = load_test_predictions()

    def table(df, cols, names):
        head = ''.join(f'<th class="{"num" if i else ""}">{ui.esc(n)}</th>' for i, n in enumerate(names))
        body = ''
        for _, r in df.iterrows():
            cells = ''.join(f'<td class="{"num" if i else ""}">{r[c] if not i else ui.esc(r[c])}</td>'
                            for i, c in enumerate(cols))
            body += f'<tr>{cells}</tr>'
        return f'<table class="cv-table"><tr>{head}</tr>{body}</table>'

    fmt = m.copy()
    for c in ['roc_auc', 'log_loss', 'brier']:
        fmt[c] = fmt[c].map(lambda v: f'{v:.4f}')
    fmt['accuracy'] = fmt['accuracy'].map(lambda v: f'{v:.1%}')
    fmt['model'] = [f"{n} ★" if s else n for n, s in zip(m['model'], m['shipped'])]
    c1, c2 = st.columns(2, gap='medium')
    with c1:
        ui.html_block(ui.card('Resultados walk-forward', table(fmt, ['model', 'roc_auc', 'accuracy', 'log_loss', 'brier'],
                                                             ['Modelo', 'AUC', 'Precisión', 'Log loss', 'Brier']),
                              sub=f'{len(preds)} juegos de prueba · ★ en uso'))
    with c2:
        if mm is not None:
            f2 = mm.copy()
            for c in ['roc_auc', 'log_loss', 'brier']:
                f2[c] = f2[c].map(lambda v: f'{v:.4f}')
            f2['accuracy'] = f2['accuracy'].map(lambda v: f'{v:.1%}')
            ui.html_block(ui.card('Contra el mercado', table(f2, ['model', 'roc_auc', 'accuracy', 'log_loss', 'brier'],
                                                               ['Fuente', 'AUC', 'Precisión', 'Log loss', 'Brier']),
                                  sub=f"{int(mm['games'].iloc[0])} juegos, del {fmt_fecha(mm['first_game'].iloc[0])} al {fmt_fecha(mm['last_game'].iloc[0])}"))

    c1, c2, c3 = st.columns(3, gap='medium')
    y, p = preds['TARGET'], preds['MODEL_PROB']
    with c1:
        with st.container(key='card-calib'):
            ui.card_title('Calibración', 'predicho vs real, % de victorias locales')
            bins = [0, 0.3, 0.4, 0.5, 0.6, 0.7, 1.0]
            cal = preds.assign(b=pd.cut(p, bins=bins, include_lowest=True)).groupby('b', observed=True).agg(
                n=('TARGET', 'size'), pred=('MODEL_PROB', 'mean'), act=('TARGET', 'mean'))
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=[0, 100], y=[0, 100], mode='lines', name='Perfecto',
                                     line=dict(color='rgba(147,160,184,0.45)', dash='dot', width=1), hoverinfo='skip'))
            fig.add_trace(go.Scatter(x=cal['pred'] * 100, y=cal['act'] * 100, mode='lines+markers', name='Modelo',
                                     line=dict(color=ui.MODEL, width=2), marker=dict(size=9),
                                     customdata=cal['n'],
                                     hovertemplate='predicho %{x:.0f}% · real %{y:.0f}%<br>%{customdata} juegos<extra></extra>'))
            fig.update_xaxes(range=[0, 100], ticksuffix='%')
            fig.update_yaxes(range=[0, 100], ticksuffix='%')
            ui.plotly_layout(fig, height=280, legend=False)
            st.plotly_chart(fig, use_container_width=True, config=ui.PLOTLY_CONFIG)
    with c2:
        with st.container(key='card-roc'):
            fpr, tpr, _ = roc_curve(y, p)
            ui.card_title('Curva ROC', f'AUC {roc_auc_score(y, p):.3f}')
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', line=dict(color='rgba(147,160,184,0.45)', dash='dot', width=1),
                                     hoverinfo='skip', name='Azar'))
            fig.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', line=dict(color=ui.MODEL, width=2), name='Modelo',
                                     hovertemplate='falsos positivos %{x:.2f}<br>verdaderos positivos %{y:.2f}<extra></extra>'))
            ui.plotly_layout(fig, height=280, legend=False)
            st.plotly_chart(fig, use_container_width=True, config=ui.PLOTLY_CONFIG)
    with c3:
        with st.container(key='card-weights'):
            ui.card_title('Pesos de los factores', 'coeficientes logísticos estandarizados')
            w = feature_weights(load_model()).rename(index=dd.FEATURE_LABELS)
            w = w.reindex(w.abs().sort_values().index)
            fig = go.Figure(go.Bar(x=w.values, y=w.index, orientation='h',
                                   marker=dict(color=[ui.HOME_SIDE if v >= 0 else ui.AWAY_SIDE for v in w.values], cornerradius=4),
                                   hovertemplate='%{y}: %{x:+.3f}<extra></extra>'))
            fig.add_vline(x=0, line_color='rgba(147,160,184,0.4)', line_width=1)
            ui.plotly_layout(fig, height=280, legend=False)
            st.plotly_chart(fig, use_container_width=True, config=ui.PLOTLY_CONFIG)
    st.caption("Los pesos positivos empujan hacia el equipo local. Son pesos de diferencias estandarizadas "
               "(local menos visitante), así que un peso negativo en 'Pts permitidos /100' significa que permitir más puntos perjudica.")


# ─────────────────────────────────────────────────────────────── navigation

sidebar()
pages = [
    st.Page(page_dashboard, title='Tablero', icon=':material/sports_basketball:', default=True),
    st.Page(page_markets, title='Mercados', icon=':material/show_chart:', url_path='markets'),
    st.Page(page_predictor, title='Predictor', icon=':material/tune:', url_path='predictor'),
    st.Page(page_track_record, title='Historial', icon=':material/fact_check:', url_path='track-record'),
    st.Page(page_model, title='Modelo', icon=':material/insights:', url_path='model'),
]
st.navigation(pages, position='top').run()
