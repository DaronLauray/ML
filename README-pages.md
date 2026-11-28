# GitHub Pages Static App

The Pages workflow deploys only the `site/` directory. The game-winner and player-performance models run in the browser from the JSON assets under `site/assets/`; no Flask server is used at runtime.

The bundled profiles use the latest available history and do not support predictions for a selected past date. Player predictions are available only when both matchup teams have player-model history.

When the trained models or source data change, regenerate the JSON assets and include the updated files from `site/assets/` in the Pages update. The training datasets and Python model binaries are not part of the deployed Pages artifact.
