import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'Data')
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'nba_player_performance_model.joblib')

PLAYER_STATS_FILE = 'PlayerStatisticsExtended.csv'
TEAM_STATS_FILE = 'TeamStatisticsExtended.csv'
CSV_CHUNK_SIZE = 25000
TRAINING_START_DATE = pd.Timestamp('2010-01-01', tz='UTC')

TARGET_COLUMNS = [
    'points',
    'assists',
    'reboundsTotal',
    'reboundsOffensive',
    'reboundsDefensive',
    'steals',
    'blocks',
    'fieldGoalsMade',
    'threePointersMade',
    'freeThrowsMade',
    'turnovers',
]

PLAYER_HISTORY_COLUMNS = TARGET_COLUMNS + [
    'numMinutes',
    'usagePercentage',
    'trueShootingPercentage',
    'estimatedPace',
    'playerImpactEstimate',
    'offensiveRating',
    'defensiveRating',
    'netRating',
    'assistPercentage',
    'reboundPercentage',
]

OPPONENT_HISTORY_COLUMNS = [
    'opponentEffectiveFieldGoalPercentage',
    'opponentFreeThrowAttemptRate',
    'opponentTurnoverPercentage',
    'opponentOffensiveReboundPercentage',
    'opponentPointsInPaint',
    'opponentPointsFastBreak',
    'opponentPointsSecondChance',
]

PLAYER_METADATA_COLUMNS = [
    'gameId',
    'personId',
    'firstName',
    'lastName',
    'gameDateTimeEst',
    'playerteamName',
    'opponentteamId',
]

_MODEL_CACHE = None


def _read_extended_data():
    player_columns = list(dict.fromkeys(PLAYER_METADATA_COLUMNS + PLAYER_HISTORY_COLUMNS))
    team_columns = [
        'gameId',
        'gameDateTimeEst',
        'teamId',
        'teamName',
        *OPPONENT_HISTORY_COLUMNS,
    ]

    player_dtypes = {column: str for column in PLAYER_HISTORY_COLUMNS}
    player_dtypes.update({
        'gameId': str,
        'personId': str,
        'firstName': 'category',
        'lastName': 'category',
        'playerteamName': 'category',
        'opponentteamId': str,
        'numMinutes': str,
    })
    team_dtypes = {column: str for column in OPPONENT_HISTORY_COLUMNS}
    team_dtypes.update({'gameId': str, 'teamId': str, 'teamName': 'category'})

    def read_chunks(path, columns, dtypes, numeric_columns, minute_column=None):
        frames = []
        chunks = pd.read_csv(
            path,
            usecols=columns,
            dtype=dtypes,
            low_memory=False,
            chunksize=CSV_CHUNK_SIZE,
        )
        for frame in chunks:
            dates = pd.to_datetime(frame['gameDateTimeEst'], utc=True, errors='coerce')
            recent = dates >= TRAINING_START_DATE
            frame = frame.loc[recent].copy()
            frame['gameDateTimeEst'] = dates.loc[recent]
            for column in numeric_columns:
                if column == minute_column:
                    frame[column] = _parse_minutes(frame[column]).astype('float32')
                else:
                    frame[column] = pd.to_numeric(frame[column], errors='coerce').astype('float32')
            if not frame.empty:
                frames.append(frame)
        if not frames:
            raise RuntimeError(f'No rows found in {path}.')
        return pd.concat(frames, ignore_index=True)

    players = read_chunks(
        os.path.join(DATA_DIR, PLAYER_STATS_FILE),
        player_columns,
        player_dtypes,
        PLAYER_HISTORY_COLUMNS,
        minute_column='numMinutes',
    )
    teams = read_chunks(
        os.path.join(DATA_DIR, TEAM_STATS_FILE),
        team_columns,
        team_dtypes,
        OPPONENT_HISTORY_COLUMNS,
    )
    return players, teams


def _parse_minutes(values):
    numeric = pd.to_numeric(values, errors='coerce')
    clock_values = values.astype('string').str.extract(r'^(\d+):(\d+(?:\.\d+)?)$')
    clock_minutes = pd.to_numeric(clock_values[0], errors='coerce')
    clock_seconds = pd.to_numeric(clock_values[1], errors='coerce')
    return numeric.fillna(clock_minutes + clock_seconds / 60)


def _prepare_dates_and_numbers(players, teams):
    players = players.copy()
    teams = teams.copy()
    for frame in (players, teams):
        frame['gameDateTimeEst'] = pd.to_datetime(
            frame['gameDateTimeEst'], utc=True, errors='coerce'
        )
        frame.dropna(subset=['gameId', 'gameDateTimeEst'], inplace=True)

    for column in PLAYER_HISTORY_COLUMNS:
        if column == 'numMinutes':
            players[column] = _parse_minutes(players[column])
        else:
            players[column] = pd.to_numeric(players[column], errors='coerce')
    for column in OPPONENT_HISTORY_COLUMNS:
        teams[column] = pd.to_numeric(teams[column], errors='coerce')

    players = players.dropna(subset=['personId']).copy()
    players['personId'] = players['personId'].astype(str)
    teams['teamId'] = teams['teamId'].astype(str)
    players['opponentteamId'] = players['opponentteamId'].astype(str)
    return players, teams


def _engineer_performance_data(players, teams):
    players, teams = _prepare_dates_and_numbers(players, teams)
    players = players.sort_values(['personId', 'gameDateTimeEst', 'gameId'])
    teams = teams.sort_values(['teamId', 'gameDateTimeEst', 'gameId'])

    player_feature_columns = [f'avg5_{column}' for column in PLAYER_HISTORY_COLUMNS]
    opponent_feature_columns = [f'opp_avg5_{column}' for column in OPPONENT_HISTORY_COLUMNS]
    player_lags = players.groupby('personId', sort=False)[PLAYER_HISTORY_COLUMNS].shift(1)
    player_averages = player_lags.groupby(
        players['personId'].to_numpy(), sort=False
    ).rolling(5, min_periods=1).mean()
    player_averages.index = player_averages.index.get_level_values(-1)
    player_averages = player_averages.reindex(players.index)
    player_averages.columns = player_feature_columns
    player_averages = player_averages.astype('float32')
    players[player_feature_columns] = player_averages

    team_lags = teams.groupby('teamId', sort=False)[OPPONENT_HISTORY_COLUMNS].shift(1)
    opponent_averages = team_lags.groupby(
        teams['teamId'].to_numpy(), sort=False
    ).rolling(5, min_periods=1).mean()
    opponent_averages.index = opponent_averages.index.get_level_values(-1)
    opponent_averages = opponent_averages.reindex(teams.index)
    opponent_averages.columns = opponent_feature_columns
    opponent_averages = opponent_averages.astype('float32')
    teams[opponent_feature_columns] = opponent_averages

    team_context = teams[
        ['gameId', 'teamId', 'gameDateTimeEst', 'teamName'] + opponent_feature_columns
    ].rename(columns={'teamId': 'opponentteamId'})

    data = players.merge(
        team_context,
        on=['gameId', 'opponentteamId'],
        how='left',
        suffixes=('', '_opponent'),
        validate='many_to_one',
    )
    features = player_feature_columns + opponent_feature_columns
    data = data.dropna(subset=['avg5_points'] + TARGET_COLUMNS).copy()
    data[features] = data[features].replace([np.inf, -np.inf], np.nan)

    data = data[PLAYER_METADATA_COLUMNS + PLAYER_HISTORY_COLUMNS + features].copy()
    history = data[PLAYER_METADATA_COLUMNS + PLAYER_HISTORY_COLUMNS + features].copy()
    team_history = teams[
        ['gameDateTimeEst', 'teamId', 'teamName']
        + OPPONENT_HISTORY_COLUMNS
        + opponent_feature_columns
    ].copy()
    return data, features, history, team_history


def build_player_performance_dataset():
    players, teams = _read_extended_data()
    return _engineer_performance_data(players, teams)


def train_player_performance_model():
    global _MODEL_CACHE
    data, feature_columns, player_history, team_history = build_player_performance_dataset()
    if len(data) < 50:
        raise RuntimeError('Not enough player-game examples to train reliably.')
    print('Loaded player-game examples:', len(data), flush=True)

    data = data.sort_values(['gameDateTimeEst', 'gameId', 'personId']).reset_index(drop=True)
    split_index = int(len(data) * 0.8)
    split_date = data.iloc[split_index]['gameDateTimeEst']
    train_mask = data['gameDateTimeEst'] < split_date
    test_mask = ~train_mask
    if not train_mask.any() or not test_mask.any():
        raise RuntimeError('Not enough chronological data for a train/test split.')

    x = data[feature_columns]
    y = data[TARGET_COLUMNS]
    model = make_pipeline(
        SimpleImputer(strategy='median'),
        RandomForestRegressor(
            n_estimators=40,
            max_depth=12,
            min_samples_leaf=10,
            max_samples=0.2,
            n_jobs=-1,
            random_state=42,
        ),
    )
    print('Fitting chronological validation model...', flush=True)
    model.fit(x.loc[train_mask], y.loc[train_mask])
    validation_predictions = model.predict(x.loc[test_mask])
    model_mae = mean_absolute_error(
        y.loc[test_mask], validation_predictions, multioutput='raw_values'
    )
    baseline_predictions = np.column_stack([
        x.loc[test_mask, f'avg5_{target}'].to_numpy()
        for target in TARGET_COLUMNS
    ])
    baseline_predictions = np.where(
        np.isfinite(baseline_predictions), baseline_predictions, validation_predictions
    )
    baseline_mae = mean_absolute_error(
        y.loc[test_mask], baseline_predictions, multioutput='raw_values'
    )
    use_model = model_mae <= baseline_mae
    validation_mae = np.where(use_model, model_mae, baseline_mae)

    print('Refitting final model on all player-game examples...', flush=True)
    model.fit(x, y)
    joblib.dump({
        'model': model,
        'features': feature_columns,
        'targets': TARGET_COLUMNS,
        'use_model': use_model.tolist(),
        'validation_model_mae': model_mae.tolist(),
        'validation_baseline_mae': baseline_mae.tolist(),
        'player_history': player_history,
        'team_history': team_history,
    }, MODEL_PATH)
    _MODEL_CACHE = None

    print('Player performance model training complete')
    print('Player-game examples:', len(data))
    print('Chronological validation MAE:')
    for target, mae, model_score, baseline_score, use_regressor in zip(
        TARGET_COLUMNS, validation_mae, model_mae, baseline_mae, use_model
    ):
        selected = 'regressor' if use_regressor else 'five-game average'
        print(
            f'  {target}: {mae:.3f} (regressor {model_score:.3f}; '
            f'five-game average {baseline_score:.3f}; using {selected})'
        )
    print('Saved model to', MODEL_PATH)
    return model, feature_columns, data


def load_player_performance_model():
    global _MODEL_CACHE
    if _MODEL_CACHE is not None:
        return _MODEL_CACHE
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError('Player performance model not found. Run training first.')
    payload = joblib.load(MODEL_PATH)
    for key in (
        'model',
        'features',
        'targets',
        'use_model',
        'player_history',
        'team_history',
    ):
        if key not in payload:
            raise RuntimeError(f'Invalid player performance model: missing {key}.')
    _MODEL_CACHE = payload
    return _MODEL_CACHE


def _prediction_date(date, history):
    if date is None or str(date).strip() == '':
        return history['gameDateTimeEst'].max() + pd.Timedelta(nanoseconds=1)
    parsed = pd.to_datetime(date, utc=True, errors='coerce')
    if pd.isna(parsed):
        raise ValueError('Invalid date format')
    return parsed


def _named_player_history(history):
    history = history.copy()
    history['gameDateTimeEst'] = pd.to_datetime(history['gameDateTimeEst'], utc=True)
    history['fullName'] = (
        history['firstName'].astype('string').fillna('').str.strip()
        + ' '
        + history['lastName'].astype('string').fillna('').str.strip()
    ).str.strip()
    return history


def _recent_mean_features(games, columns, prefix):
    recent = games.sort_values('gameDateTimeEst').tail(5)
    return {
        f'{prefix}{column}': pd.to_numeric(recent[column], errors='coerce').mean()
        for column in columns
    }


def list_players_for_matchup(home_team, away_team, date=None):
    payload = load_player_performance_model()
    history = _named_player_history(payload['player_history'])
    as_of = _prediction_date(date, history)
    team_history = payload['team_history'].copy()
    team_history['gameDateTimeEst'] = pd.to_datetime(
        team_history['gameDateTimeEst'], utc=True, errors='coerce'
    )
    available_teams = set(
        team_history.loc[
            team_history['gameDateTimeEst'] < as_of, 'teamName'
        ].dropna().astype(str).str.strip().str.casefold()
    )
    for team in (home_team, away_team):
        team_name = str(team).strip()
        if not team_name or team_name.casefold() not in available_teams:
            raise ValueError(
                f'Player predictions are unavailable for {team_name or "this team"} '
                'at the requested date.'
            )

    roster_cutoff = as_of - pd.Timedelta(days=180)
    players = history[
        (history['gameDateTimeEst'] < as_of)
        & (history['gameDateTimeEst'] >= roster_cutoff)
    ]

    roster = []
    for team in (str(home_team).strip(), str(away_team).strip()):
        team_history = players[
            players['playerteamName'].astype(str).str.casefold() == team.casefold()
        ]
        latest = (
            team_history.sort_values(['gameDateTimeEst', 'gameId'])
            .drop_duplicates('personId', keep='last')
        )
        roster.extend(
            {
                'player_id': str(row['personId']),
                'player_name': row['fullName'],
                'team': team,
            }
            for _, row in latest.iterrows()
            if row['fullName']
        )
    return sorted(roster, key=lambda player: (player['team'].casefold(), player['player_name'].casefold()))


def predict_player_performance(
    player_name, opponent_team=None, date=None, player_team=None, player_id=None
):
    payload = load_player_performance_model()
    history = _named_player_history(payload['player_history'])
    team_history = payload['team_history'].copy()
    team_history['gameDateTimeEst'] = pd.to_datetime(team_history['gameDateTimeEst'], utc=True)

    player_name = str(player_name).strip()
    matching_players = history[
        history['fullName'].str.casefold() == player_name.casefold()
    ]
    if matching_players.empty:
        raise ValueError(f'Player not found in historical data: {player_name}')
    if player_id is not None:
        matching_players = matching_players[
            matching_players['personId'].astype(str) == str(player_id)
        ]
    if player_team is not None:
        matching_players = matching_players[
            matching_players['playerteamName'].astype(str).str.casefold()
            == str(player_team).strip().casefold()
        ]
    if matching_players.empty:
        raise ValueError(f'Player not found for team {player_team}: {player_name}')
    if player_id is None and matching_players['personId'].nunique() > 1:
        raise ValueError(f'Player name is ambiguous; select a team and player ID: {player_name}')

    as_of = _prediction_date(date, history)

    matching_players = matching_players[matching_players['gameDateTimeEst'] < as_of]
    if matching_players.empty:
        raise ValueError(f'No games for {player_name} before the requested date.')
    matching_players = matching_players.sort_values('gameDateTimeEst')
    player_row = matching_players.iloc[-1]

    feature_values = _recent_mean_features(
        matching_players, PLAYER_HISTORY_COLUMNS, 'avg5_'
    )
    opponent_name = None
    if opponent_team is not None:
        opponent_name = str(opponent_team).strip()
        opponents = team_history[
            team_history['teamName'].astype(str).str.casefold() == opponent_name.casefold()
        ]
        opponents = opponents[opponents['gameDateTimeEst'] < as_of]
        if opponents.empty:
            raise ValueError(f'Opponent team not found before the requested date: {opponent_name}')
        opponents = opponents.sort_values('gameDateTimeEst')
        recent_opponent_games = opponents.tail(5)
        for column in OPPONENT_HISTORY_COLUMNS:
            feature_values[f'opp_avg5_{column}'] = pd.to_numeric(
                recent_opponent_games[column], errors='coerce'
            ).mean()

    x = pd.DataFrame([feature_values], columns=payload['features'])
    prediction = payload['model'].predict(x)[0]
    prediction = [
        value if use_model or pd.isna(feature_values[f'avg5_{target}'])
        else feature_values[f'avg5_{target}']
        for target, value, use_model in zip(payload['targets'], prediction, payload['use_model'])
    ]
    return {
        'player': player_row['fullName'],
        'opponent': opponent_name,
        'as_of': as_of.isoformat(),
        'predictions_per_game': {
            target: max(0.0, float(value))
            for target, value in zip(payload['targets'], prediction)
        },
    }


if __name__ == '__main__':
    train_player_performance_model()
