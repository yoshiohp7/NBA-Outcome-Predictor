"""Backfill 2026-27 NBA games from ESPN's public API (no key needed).

stats.nba.com is unreachable from this machine, so team + player game logs for the
current season are built from ESPN scoreboard/summary endpoints and appended to the
repo's LeagueGameLog-format CSVs. Idempotent: a map of ESPN event id -> GAME_ID is
kept in data/espn_backfill_map.json, so re-runs only add new games.

Usage:
    .venv/bin/python backfill_espn.py [--from 2026-10-20] [--to 2026-12-09]
"""
import argparse
import json
import os
import sys
import time
import urllib.request
from datetime import date, timedelta

import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, 'data')
MAP_PATH = os.path.join(DATA, 'espn_backfill_map.json')
TEAM_CSV = os.path.join(DATA, 'raw_nba_data.csv')
PLAYER_CSV = os.path.join(DATA, 'raw_player_boxscores.csv')

# ESPN uses a few abbreviations the NBA does not (WSH, UTAH, SA, GS, NO, NY).
ESPN_ABBR = {'WSH': 'WAS', 'UTAH': 'UTA', 'SA': 'SAS', 'GS': 'GSW',
             'NO': 'NOP', 'NY': 'NYK'}


def norm_abbr(a):
    return ESPN_ABBR.get(a, a)


TEAM_STAT_MAP = {
    'fieldGoalsMade-fieldGoalsAttempted': ('FGM', 'FGA'),
    'threePointFieldGoalsMade-threePointFieldGoalsAttempted': ('FG3M', 'FG3A'),
    'freeThrowsMade-freeThrowsAttempted': ('FTM', 'FTA'),
    'totalRebounds': ('REB',),
    'offensiveRebounds': ('OREB',),
    'defensiveRebounds': ('DREB',),
    'assists': ('AST',),
    'steals': ('STL',),
    'blocks': ('BLK',),
    'turnovers': ('TOV',),
    'fouls': ('PF',),
    'points': ('PTS',),
}

# ESPN player-stat keys -> our columns ('x-y' values split into made/attempted)
PLAYER_SPLIT = {
    'fieldGoalsMade-fieldGoalsAttempted': ('FGM', 'FGA'),
    'threePointFieldGoalsMade-threePointFieldGoalsAttempted': ('FG3M', 'FG3A'),
    'freeThrowsMade-freeThrowsAttempted': ('FTM', 'FTA'),
}
PLAYER_SINGLE = {
    'minutes': 'MIN', 'points': 'PTS', 'offensiveRebounds': 'OREB',
    'defensiveRebounds': 'DREB', 'rebounds': 'REB', 'assists': 'AST',
    'steals': 'STL', 'blocks': 'BLK', 'turnovers': 'TOV',
    'fouls': 'PF', 'plusMinus': 'PLUS_MINUS',
}


def get_json(url, retries=4):
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.load(r)
        except Exception as e:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
    return None


def parse_minutes(s):
    """'34' or '34:25' -> float minutes."""
    s = str(s).strip()
    if ':' in s:
        m, sec = s.split(':')
        return int(m) + int(sec) / 60.0
    try:
        return float(s)
    except ValueError:
        return 0.0


def parse_made_att(s):
    a, b = str(s).split('-')
    return int(a), int(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--from', dest='from_date', default='2026-10-20')
    ap.add_argument('--to', dest='to_date', default=None,
                    help='default: yesterday (games must be final)')
    args = ap.parse_args()

    team_df = pd.read_csv(TEAM_CSV, usecols=['TEAM_ABBREVIATION', 'TEAM_ID', 'TEAM_NAME'])
    abbr_info = {}
    for row in team_df.drop_duplicates('TEAM_ABBREVIATION').itertuples():
        abbr_info[row.TEAM_ABBREVIATION] = (int(row.TEAM_ID), row.TEAM_NAME)

    game_id_base = 22600000
    existing_team = pd.read_csv(TEAM_CSV, usecols=['GAME_ID'])
    if len(existing_team):
        mx = existing_team['GAME_ID'].astype(str).str.zfill(8)
        mx = mx[mx.str.startswith('226')]
        next_n = int(mx.str[3:].max()) + 1 if len(mx) else 1
    else:
        next_n = 1

    id_map = {}
    if os.path.exists(MAP_PATH):
        id_map = json.load(open(MAP_PATH))

    start = date.fromisoformat(args.from_date)
    end = date.fromisoformat(args.to_date) if args.to_date else date.today() - timedelta(days=1)
    new_team_rows, new_player_rows = [], []
    d = start
    while d <= end:
        ds = d.strftime('%Y%m%d')
        try:
            sb = get_json(f'https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={ds}')
        except Exception as e:
            print(f'{ds}: scoreboard failed: {e}')
            d += timedelta(days=1)
            continue
        for ev in sb.get('events', []):
            ev_id = str(ev['id'])
            if ev_id in id_map:
                continue
            if ev['status']['type']['name'] != 'STATUS_FINAL':
                continue
            period = ev['status'].get('period', 4)
            team_min = 240 + max(0, period - 4) * 25
            try:
                summ = get_json(f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary?event={ev_id}")
            except Exception as e:
                print(f'{ds} {ev_id}: summary failed: {e}')
                continue
            comp = summ['header']['competitions'][0]
            comp_info = {}
            for c in comp['competitors']:
                abbr = norm_abbr(c['team']['abbreviation'])
                comp_info[abbr] = {'homeAway': c['homeAway'], 'score': int(c['score'])}
            gid = f'{game_id_base + next_n:08d}'
            next_n += 1
            game_date = d.isoformat()
            teams = {}
            game_team_rows = []
            for tb in summ['boxscore']['teams']:
                abbr = norm_abbr(tb['team']['abbreviation'])
                if abbr not in abbr_info:
                    print(f'  unknown abbr {abbr}, skipping game {ev_id}')
                    teams = None
                    break
                tid, tname = abbr_info[abbr]
                stats = {}
                for st in tb['statistics']:
                    name = st['name']
                    if name in TEAM_STAT_MAP:
                        cols = TEAM_STAT_MAP[name]
                        if len(cols) == 2:
                            m, a = parse_made_att(st['displayValue'])
                            stats[cols[0]], stats[cols[1]] = m, a
                        else:
                            stats[cols[0]] = int(float(st['displayValue']))
                opp_abbr = [a for a in comp_info if a != abbr][0]
                home = comp_info[abbr]['homeAway'] == 'home'
                pts = comp_info[abbr]['score']
                opp_pts = comp_info[opp_abbr]['score']
                matchup = (f"{abbr} vs. {opp_abbr}" if home else f"{abbr} @ {opp_abbr}")
                row = {
                    'SEASON_ID': 22026, 'TEAM_ID': tid, 'TEAM_ABBREVIATION': abbr,
                    'TEAM_NAME': tname, 'GAME_ID': gid, 'GAME_DATE': game_date,
                    'MATCHUP': matchup, 'WL': 'W' if pts > opp_pts else 'L',
                    'MIN': team_min, 'PTS': pts, 'PLUS_MINUS': pts - opp_pts,
                    'VIDEO_AVAILABLE': 1,
                }
                for col in ('FGM', 'FGA', 'FG3M', 'FG3A', 'FTM', 'FTA', 'OREB', 'DREB',
                            'REB', 'AST', 'STL', 'BLK', 'TOV', 'PF'):
                    row[col] = stats.get(col)
                row['FG_PCT'] = row['FGM'] / row['FGA'] if row['FGA'] else 0
                row['FG3_PCT'] = row['FG3M'] / row['FG3A'] if row['FG3A'] else 0
                row['FT_PCT'] = row['FTM'] / row['FTA'] if row['FTA'] else 0
                teams[abbr] = row
                game_team_rows.append(row)
            if teams is None:
                continue
            new_team_rows.extend(game_team_rows)
            for pb in summ['boxscore']['players']:
                abbr = norm_abbr(pb['team']['abbreviation'])
                tid, tname = abbr_info[abbr]
                opp_abbr = [a for a in comp_info if a != abbr][0]
                home = comp_info[abbr]['homeAway'] == 'home'
                matchup = (f"{abbr} vs. {opp_abbr}" if home else f"{abbr} @ {opp_abbr}")
                wl = 'W' if comp_info[abbr]['score'] > comp_info[opp_abbr]['score'] else 'L'
                for stats_block in pb['statistics']:
                    keys = stats_block['keys']
                    for ath in stats_block['athletes']:
                        if ath.get('didNotPlay'):
                            continue
                        vals = ath['stats']
                        prow = {'PLAYER_ID': int(ath['athlete']['id']),
                                'PLAYER_NAME': ath['athlete']['displayName'],
                                'TEAM_ID': tid, 'TEAM_ABBREVIATION': abbr,
                                'TEAM_NAME': tname, 'GAME_ID': gid,
                                'GAME_DATE': game_date, 'MATCHUP': matchup, 'WL': wl,
                                'SEASON_YEAR': 2026, 'SEASON_ID': 22026}
                        for k, v in zip(keys, vals):
                            if k in PLAYER_SPLIT:
                                c1, c2 = PLAYER_SPLIT[k]
                                try:
                                    m, a = parse_made_att(v)
                                except ValueError:
                                    m, a = 0, 0
                                prow[c1], prow[c2] = m, a
                            elif k in PLAYER_SINGLE:
                                col = PLAYER_SINGLE[k]
                                if col == 'MIN':
                                    prow[col] = parse_minutes(v)
                                elif col == 'PLUS_MINUS':
                                    prow[col] = int(str(v).replace('+', ''))
                                else:
                                    prow[col] = int(float(v))
                        if prow.get('MIN', 0) <= 0:
                            continue
                        prow['FG_PCT'] = (prow.get('FGM', 0) / prow['FGA']) if prow.get('FGA') else 0
                        prow['FG3_PCT'] = prow.get('FG3M', 0) / prow.get('FG3A', 1) if prow.get('FG3A') else 0
                        prow['FT_PCT'] = prow.get('FTM', 0) / prow.get('FTA', 1) if prow.get('FTA') else 0
                        new_player_rows.append(prow)
            id_map[ev_id] = gid
            print(f'{game_date} {ev_id} -> {gid} ({len(new_team_rows)} team rows so far)')
            time.sleep(0.25)
        d += timedelta(days=1)

    if not new_team_rows:
        print('No new games to add.')
        return
    for path, rows in ((TEAM_CSV, new_team_rows), (PLAYER_CSV, new_player_rows)):
        if not os.path.exists(path + '.orig'):
            os.rename(path, path + '.orig')
            orig = pd.read_csv(path + '.orig')
        else:
            orig = pd.read_csv(path)
        new = pd.DataFrame(rows)
        combined = pd.concat([orig, new], ignore_index=True)
        combined = combined.sort_values('GAME_DATE').reset_index(drop=True)
        combined.to_csv(path, index=False)
        print(f'{path}: +{len(new)} rows -> {len(combined)} total')
    json.dump(id_map, open(MAP_PATH, 'w'), indent=1)
    print(f'Done. {len(new_team_rows)//2} games backfilled.')


if __name__ == '__main__':
    main()
