let gameModel;
let teamProfiles;
let playerModel;
let playerProfiles;

const STAT_LABELS = {
    points: 'Points',
    assists: 'Assists',
    reboundsTotal: 'Total rebounds',
    reboundsOffensive: 'Offensive rebounds',
    reboundsDefensive: 'Defensive rebounds',
    steals: 'Steals',
    blocks: 'Blocks',
    fieldGoalsMade: 'Field goals made',
    threePointersMade: 'Three-pointers made',
    freeThrowsMade: 'Free throws made',
    turnovers: 'Turnovers'
};

async function loadStaticModels() {
    const files = [
        'assets/game_model.json',
        'assets/team_profiles.json',
        'assets/player_model.json',
        'assets/player_profiles.json'
    ];
    const responses = await Promise.all(files.map((file) => fetch(file)));
    const failed = responses.find((response) => !response.ok);
    if (failed) throw new Error('Static model files could not be loaded. Rebuild the Pages assets.');
    [gameModel, teamProfiles, playerModel, playerProfiles] =
        await Promise.all(responses.map((response) => response.json()));
}

function evaluateTree(tree, features, classification) {
    let nodeIndex = 0;
    let node = tree[nodeIndex];
    while (node[0] !== -1) {
        nodeIndex = features[node[2]] <= node[3] ? node[0] : node[1];
        node = tree[nodeIndex];
    }
    if (!classification) return node[4];
    const total = node[4].reduce((sum, value) => sum + value, 0) || 1;
    return node[4].map((value) => value / total);
}

function predictGame(homeTeam, awayTeam) {
    const home = teamProfiles[homeTeam];
    const away = teamProfiles[awayTeam];
    if (!home || !away) throw new Error('Team history is unavailable for this matchup.');
    const features = gameModel.base_features.map((name) => home[name] - away[name]);
    const classTotals = [0, 0];
    for (const tree of gameModel.trees) {
        const probabilities = evaluateTree(tree, features, true);
        classTotals[0] += probabilities[0];
        classTotals[1] += probabilities[1];
    }
    const count = gameModel.trees.length || 1;
    const homeProbability = classTotals[1] / count;
    const awayProbability = classTotals[0] / count;
    const importantFeatures = gameModel.feature_names
        .map((name, index) => ({
            name: name.replace(/^diff_/, ''),
            importance: gameModel.feature_importances[index],
            value: features[index]
        }))
        .sort((left, right) => right.importance - left.importance)
        .slice(0, 6);
    return {
        prediction: homeProbability >= awayProbability ? homeTeam : awayTeam,
        home_probability: homeProbability,
        away_probability: awayProbability,
        home_team: homeTeam,
        away_team: awayTeam,
        explanation: importantFeatures.map(
            (item) => `${item.name}: ${Number(item.value || 0).toFixed(2)}`
        )
    };
}

function predictPlayer(player, opponentTeam) {
    const opponentFeatures = playerProfiles.team_features[opponentTeam];
    if (!opponentFeatures) {
        throw new Error(`Player predictions are unavailable for ${opponentTeam}.`);
    }
    const rawFeatures = player.features.concat(opponentFeatures);
    if (rawFeatures.length !== playerModel.feature_names.length) {
        throw new Error('Player model features do not match the exported model.');
    }
    const features = rawFeatures.map((value, index) => {
        const numeric = Number(value);
        return value === null || !Number.isFinite(numeric)
            ? playerModel.medians[index]
            : numeric;
    });
    const predictions = Array(playerModel.targets.length).fill(0);
    for (const tree of playerModel.trees) {
        const values = evaluateTree(tree, features, false);
        values.forEach((value, index) => { predictions[index] += value; });
    }
    predictions.forEach((value, index) => { predictions[index] /= playerModel.trees.length || 1; });

    const predictionsPerGame = {};
    playerModel.targets.forEach((target, index) => {
        const baselineIndex = playerModel.feature_names.indexOf(`avg5_${target}`);
        const baseline = baselineIndex >= 0 ? rawFeatures[baselineIndex] : null;
        const value = !playerModel.use_model[index] && baseline !== null
            ? Number(baseline)
            : predictions[index];
        predictionsPerGame[target] = Math.max(0, Number.isFinite(value) ? value : 0);
    });
    return predictionsPerGame;
}

function setLoading(id, loading) {
    document.getElementById(id).classList.toggle('show', loading);
}

function showError(id, message) {
    const element = document.getElementById(id);
    element.textContent = message;
    element.style.display = 'block';
}

function clearError(id) {
    const element = document.getElementById(id);
    element.textContent = '';
    element.style.display = 'none';
}

function matchupTeams() {
    return [...new Set([
        document.getElementById('homeTeam').value,
        document.getElementById('awayTeam').value
    ].filter(Boolean))];
}

function populateGameTeams() {
    const teams = Object.keys(teamProfiles).sort((left, right) => left.localeCompare(right));
    for (const id of ['homeTeam', 'awayTeam']) {
        const select = document.getElementById(id);
        teams.forEach((team) => select.add(new Option(team, team)));
        select.disabled = false;
    }
    document.getElementById('gamePredictButton').disabled = false;
    document.getElementById('startupStatus').hidden = true;
    updatePlayerTeams();
}

function updatePlayerTeams() {
    const teamSelect = document.getElementById('playerTeam');
    const playerSelect = document.getElementById('playerSelect');
    document.getElementById('playerResult').classList.remove('show');
    const oldTeam = teamSelect.value;
    const teams = matchupTeams();
    teamSelect.replaceChildren(new Option(
        teams.length ? 'Select a matchup team...' : 'Select teams in Game Prediction first...',
        ''
    ));
    teams.forEach((team) => teamSelect.add(new Option(team, team)));
    teamSelect.disabled = teams.length === 0;
    teamSelect.value = teams.includes(oldTeam) ? oldTeam : '';

    playerSelect.replaceChildren(new Option('Choose a team first...', ''));
    playerSelect.disabled = true;
    if (teams.length !== 2) {
        clearError('playerError');
        return;
    }
    const missing = teams.find((team) => !playerProfiles.team_features[team]);
    if (missing) {
        showError('playerError', `Player predictions are unavailable for ${missing}.`);
        return;
    }
    clearError('playerError');
    if (!teamSelect.value) teamSelect.value = teams[0];
    populatePlayers();
}

function populatePlayers() {
    const selectedTeam = document.getElementById('playerTeam').value;
    const playerSelect = document.getElementById('playerSelect');
    const players = playerProfiles.players.filter((player) => player.team === selectedTeam);
    playerSelect.replaceChildren(new Option(
        players.length ? 'Select a player...' : 'No recent players available for this team.',
        ''
    ));
    players.forEach((player) => {
        playerSelect.add(new Option(player.player_name, player.player_id));
    });
    playerSelect.disabled = players.length === 0;
}

function displayGamePrediction(data) {
    document.getElementById('prediction').textContent = `${data.prediction} will likely win`;
    document.getElementById('homeTeamDisplay').textContent = data.home_team;
    document.getElementById('awayTeamDisplay').textContent = data.away_team;
    document.getElementById('homeProb').textContent = `${(data.home_probability * 100).toFixed(1)}%`;
    document.getElementById('awayProb').textContent = `${(data.away_probability * 100).toFixed(1)}%`;
    const list = document.getElementById('explanationList');
    list.replaceChildren(...data.explanation.map((item) => {
        const entry = document.createElement('li');
        entry.textContent = item;
        return entry;
    }));
    document.getElementById('gameResult').classList.add('show');
}

function displayPlayerPrediction(player, opponent) {
    const predictions = predictPlayer(player, opponent);
    document.getElementById('playerPredictionTitle').textContent =
        `${player.player_name} vs. ${opponent} — projected per game`;
    const grid = document.getElementById('playerStatsGrid');
    grid.replaceChildren(...Object.entries(predictions).map(([category, value]) => {
        const card = document.createElement('div');
        card.className = 'stat-card';
        const label = document.createElement('span');
        label.className = 'stat-label';
        label.textContent = STAT_LABELS[category] || category;
        const stat = document.createElement('span');
        stat.className = 'stat-value';
        stat.textContent = value.toFixed(1);
        card.append(label, stat);
        return card;
    }));
    document.getElementById('playerResult').classList.add('show');
}

function setActiveTab(tabName) {
    const isPlayerTab = tabName === 'player';
    document.getElementById('gameTab').hidden = isPlayerTab;
    document.getElementById('playerTab').hidden = !isPlayerTab;
    document.getElementById('gameTabButton').classList.toggle('active', !isPlayerTab);
    document.getElementById('playerTabButton').classList.toggle('active', isPlayerTab);
    document.getElementById('gameTabButton').setAttribute('aria-selected', String(!isPlayerTab));
    document.getElementById('playerTabButton').setAttribute('aria-selected', String(isPlayerTab));
    if (isPlayerTab) updatePlayerTeams();
}

function bindEvents() {
    document.getElementById('gameTabButton').addEventListener('click', () => setActiveTab('game'));
    document.getElementById('playerTabButton').addEventListener('click', () => setActiveTab('player'));
    document.getElementById('homeTeam').addEventListener('change', updatePlayerTeams);
    document.getElementById('awayTeam').addEventListener('change', updatePlayerTeams);
    document.getElementById('playerTeam').addEventListener('change', populatePlayers);

    document.getElementById('predictionForm').addEventListener('submit', (event) => {
        event.preventDefault();
        clearError('gameError');
        const home = document.getElementById('homeTeam').value;
        const away = document.getElementById('awayTeam').value;
        if (!home || !away) return showError('gameError', 'Select both teams.');
        if (home === away) return showError('gameError', 'Home and away teams must be different.');
        setLoading('gameLoading', true);
        try {
            displayGamePrediction(predictGame(home, away));
        } catch (error) {
            showError('gameError', error.message);
        } finally {
            setLoading('gameLoading', false);
        }
    });

    document.getElementById('playerPredictionForm').addEventListener('submit', (event) => {
        event.preventDefault();
        clearError('playerError');
        const selectedId = document.getElementById('playerSelect').value;
        const selectedTeam = document.getElementById('playerTeam').value;
        const player = playerProfiles.players.find(
            (entry) => entry.player_id === selectedId && entry.team === selectedTeam
        );
        if (!player) return showError('playerError', 'Select a player from the chosen matchup.');
        const [home, away] = matchupTeams();
        const opponent = player.team === home ? away : home;
        setLoading('playerLoading', true);
        document.getElementById('playerResult').classList.remove('show');
        try {
            displayPlayerPrediction(player, opponent);
        } catch (error) {
            showError('playerError', error.message);
        } finally {
            setLoading('playerLoading', false);
        }
    });
}

window.addEventListener('DOMContentLoaded', async () => {
    bindEvents();
    try {
        await loadStaticModels();
        populateGameTeams();
    } catch (error) {
        document.getElementById('startupStatus').textContent =
            'Prediction models could not be loaded.';
        showError('gameError', error.message);
        showError('playerError', error.message);
    }
});
