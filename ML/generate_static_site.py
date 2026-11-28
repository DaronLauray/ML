import json
from pathlib import Path

import pandas as pd

from nba_winner_predictor import load_model
from player_performance_predictor import (
    OPPONENT_HISTORY_COLUMNS,
    PLAYER_HISTORY_COLUMNS,
    _named_player_history,
    _prediction_date,
    load_player_performance_model,
)

ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT / 'site' / 'assets'


def _write_json(path, payload):
    path.write_text(json.dumps(payload, separators=(',', ':')), encoding='utf-8')


def _number(value):
    return None if pd.isna(value) else float(value)


def _tree_nodes(estimator, output_count):
    tree = estimator.tree_
    nodes = []
    for index in range(tree.node_count):
        left = int(tree.children_left[index])
        right = int(tree.children_right[index])
        is_leaf = left == right
        values = [
            float(value)
            for value in tree.value[index].reshape(-1)[:output_count]
        ]
        nodes.append([
            -1 if is_leaf else left,
            -1 if is_leaf else right,
            -1 if is_leaf else int(tree.feature[index]),
            0.0 if is_leaf else float(tree.threshold[index]),
            values,
        ])
    return nodes


def _export_winner_assets():
    model, feature_names, team_features = load_model()
    base_features = [name.removeprefix('diff_') for name in feature_names]
    latest = (
        team_features.sort_values(['teamName', 'gameDateTimeEst'])
        .drop_duplicates('teamName', keep='last')
    )
    profiles = {
        str(row['teamName']).strip(): {
            feature: (0.0 if pd.isna(row[feature]) else float(row[feature]))
            for feature in base_features
        }
        for _, row in latest.iterrows()
        if str(row['teamName']).strip()
    }
    export = {
        'feature_names': feature_names,
        'base_features': base_features,
        'feature_importances': [float(value) for value in model.feature_importances_],
        'trees': [_tree_nodes(estimator, len(model.classes_)) for estimator in model.estimators_],
        'latest_game_date': pd.to_datetime(
            team_features['gameDateTimeEst'], utc=True, errors='coerce'
        ).max().isoformat(),
    }
    _write_json(ASSETS_DIR / 'game_model.json', export)
    _write_json(ASSETS_DIR / 'team_profiles.json', profiles)


def _export_player_assets():
    payload = load_player_performance_model()
    history = _named_player_history(payload['player_history'])
    as_of = _prediction_date(None, history)
    history = history[history['gameDateTimeEst'] < as_of].copy()
    roster_cutoff = as_of - pd.Timedelta(days=180)

    latest_players = (
        history[history['gameDateTimeEst'] >= roster_cutoff]
        .sort_values(['personId', 'gameDateTimeEst', 'gameId'])
        .drop_duplicates('personId', keep='last')
    )
    last_five = (
        history.sort_values(['personId', 'gameDateTimeEst', 'gameId'])
        .groupby('personId', sort=False, group_keys=False)
        .tail(5)
    )
    player_averages = last_five.groupby('personId', sort=False)[
        PLAYER_HISTORY_COLUMNS
    ].mean()

    players = []
    for _, row in latest_players.iterrows():
        player_id = str(row['personId'])
        team = str(row['playerteamName']).strip()
        name = str(row['fullName']).strip()
        if not team or not name or player_id not in player_averages.index:
            continue
        averages = player_averages.loc[player_id]
        players.append({
            'player_id': player_id,
            'player_name': name,
            'team': team,
            'features': [_number(averages[column]) for column in PLAYER_HISTORY_COLUMNS],
        })
    players.sort(key=lambda player: (player['team'].casefold(), player['player_name'].casefold()))

    team_history = payload['team_history'].copy()
    team_history['gameDateTimeEst'] = pd.to_datetime(
        team_history['gameDateTimeEst'], utc=True, errors='coerce'
    )
    team_history = team_history[team_history['gameDateTimeEst'] < as_of]
    recent_team_games = (
        team_history.sort_values(['teamName', 'gameDateTimeEst'])
        .groupby('teamName', sort=False, group_keys=False)
        .tail(5)
    )
    team_averages = recent_team_games.groupby('teamName', sort=False)[
        OPPONENT_HISTORY_COLUMNS
    ].mean()
    opponent_profiles = {
        str(team).strip(): [_number(averages[column]) for column in OPPONENT_HISTORY_COLUMNS]
        for team, averages in team_averages.iterrows()
        if str(team).strip()
    }

    pipeline = payload['model']
    imputer = pipeline.steps[0][1]
    regressor = pipeline.steps[-1][1]
    export = {
        'feature_names': payload['features'],
        'targets': payload['targets'],
        'use_model': payload['use_model'],
        'medians': [_number(value) for value in imputer.statistics_],
        'trees': [
            _tree_nodes(estimator, len(payload['targets']))
            for estimator in regressor.estimators_
        ],
    }
    _write_json(ASSETS_DIR / 'player_model.json', export)
    _write_json(ASSETS_DIR / 'player_profiles.json', {
        'as_of': as_of.isoformat(),
        'players': players,
        'team_features': opponent_profiles,
    })


def build_static_site():
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    _export_winner_assets()
    _export_player_assets()
    for path in sorted(ASSETS_DIR.glob('*.json')):
        print(f'Wrote {path.relative_to(ROOT)} ({path.stat().st_size:,} bytes)')


if __name__ == '__main__':
    build_static_site()
