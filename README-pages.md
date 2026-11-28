# GitHub Pages Static App

The Pages workflow deploys only the `site/` directory. The game-winner and player-performance models run in the browser from the JSON assets under `site/assets/`; no Flask server is used at runtime.

The bundled profiles use the latest available history and do not support predictions for a selected past date. Player predictions are available only when both matchup teams have player-model history.

The `Refresh Kaggle NBA models` workflow checks daily for a new version of [the Kaggle NBA dataset](https://www.kaggle.com/datasets/eoinamoore/historical-nba-data-and-player-box-scores). When one is available, it downloads only the four CSVs needed by the predictors, retrains both models, regenerates the JSON assets, commits only those assets and the source version marker to `main`, and deploys the updated site. Unchanged Kaggle versions are skipped.

To enable downloads, add a repository Actions secret named `KAGGLE_API_TOKEN` containing an API token from Kaggle's account settings. Do not commit or share the token. The workflow needs `contents: write`; repository branch protection must permit the GitHub Actions bot to push the generated update commits to `main`.

The workflow can also be started manually with `workflow_dispatch`. Updates depend on the Kaggle dataset publisher releasing a new version; the workflow does not publish stale or unchanged source data. Training datasets and Python model binaries are not part of the Pages artifact.
