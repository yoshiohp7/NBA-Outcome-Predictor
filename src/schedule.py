"""
Games on a date from stats.nba.com's scoreboard (ScoreboardV2), with tip-off times and status.
"""
import re
from datetime import date
import pandas as pd

STATUS = {1: 'scheduled', 2: 'live', 3: 'final'}


def parse_status_tip(game_date, status_text):
    """'7:30 pm ET' on a date -> naive Eastern timestamp; None for 'Final', 'Q3 5:12', etc."""
    m = re.match(r'\s*(\d{1,2}):(\d{2})\s*([ap])m\s*ET', str(status_text), re.I)
    if not m:
        return None
    hour = int(m.group(1)) % 12 + (12 if m.group(3).lower() == 'p' else 0)
    return pd.Timestamp(game_date).normalize() + pd.Timedelta(hours=hour, minutes=int(m.group(2)))


def _games_on_espn(game_date):
    """Schedule from ESPN's public scoreboard API (no key). Same return schema as
    the stats.nba.com version; GAME_IDs are '002' + ESPN event id, so the slate's
    regular-season filter still works."""
    import json
    import urllib.request
    ds = pd.Timestamp(game_date).strftime('%Y%m%d')
    req = urllib.request.Request(
        f'https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={ds}',
        headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req, timeout=20) as r:
        sb = json.load(r)
    status_map = {'STATUS_SCHEDULED': 'scheduled', 'STATUS_IN_PROGRESS': 'live',
                  'STATUS_FINAL': 'final'}
    rows = []
    for ev in sb.get('events', []):
        comp = ev['competitions'][0]
        home = away = None
        for c in comp['competitors']:
            if c['homeAway'] == 'home':
                home = c['team']['displayName']
            else:
                away = c['team']['displayName']
        status = status_map.get(ev['status']['type']['name'], 'unknown')
        tip = None
        if status == 'scheduled':
            tip = pd.Timestamp(ev['date']).tz_convert('America/New_York').tz_localize(None)
        rows.append({'GAME_ID': '002' + str(ev['id'])[-7:],
                     'GAME_DATE': pd.Timestamp(game_date).normalize(),
                     'HOME_TEAM': home, 'AWAY_TEAM': away, 'STATUS': status,
                     'TIP_TIME_ET': tip})
    return pd.DataFrame(rows)


def games_on(game_date=None, team_names=None):
    """
    DataFrame: GAME_ID, GAME_DATE, HOME_TEAM, AWAY_TEAM, STATUS, TIP_TIME_ET (for scheduled games).
    team_names: {TEAM_ID: name}; defaults to nba_api's static list with the box-score spelling
    'LA Clippers'.
    """
    from nba_api.stats.endpoints import scoreboardv2
    game_date = pd.Timestamp(game_date or date.today()).normalize()
    if team_names is None:
        from nba_api.stats.static import teams
        team_names = {t['id']: t['full_name'] for t in teams.get_teams()}
        team_names = {k: ('LA Clippers' if v == 'Los Angeles Clippers' else v) for k, v in team_names.items()}
    try:
        return _games_on_espn(game_date)
    except Exception as e:
        print(f"[!] ESPN schedule failed ({type(e).__name__}: {e}); falling back to stats.nba.com")
    header = scoreboardv2.ScoreboardV2(game_date=game_date.strftime('%Y-%m-%d'), timeout=30).game_header.get_data_frame()
    header = header.drop_duplicates('GAME_ID')
    return pd.DataFrame({
        'GAME_ID': header['GAME_ID'],
        'GAME_DATE': game_date,
        'HOME_TEAM': header['HOME_TEAM_ID'].map(team_names),
        'AWAY_TEAM': header['VISITOR_TEAM_ID'].map(team_names),
        'STATUS': header['GAME_STATUS_ID'].map(STATUS).fillna('unknown'),
        'TIP_TIME_ET': [parse_status_tip(game_date, t) for t in header['GAME_STATUS_TEXT']],
    }).reset_index(drop=True)
