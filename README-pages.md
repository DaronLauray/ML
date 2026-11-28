# GitHub Pages Static App

The Pages workflow deploys only the `site/` directory. The game-winner and player-performance models run in the browser from the JSON assets under `site/assets/`; no Flask server is used at runtime.

The bundled profiles use the latest available history and do not support predictions for a selected past date. Player predictions are available only when both matchup teams have player-model history.

The `Refresh Kaggle NBA models` workflow checks daily for a new version of [the Kaggle NBA dataset](https://www.kaggle.com/datasets/eoinamoore/historical-nba-data-and-player-box-scores). When one is available, it downloads only the four CSVs needed by the predictors, retrains both models, regenerates the JSON assets, and opens or updates a pull request from `kaggle-model-updates`. Merge that PR to publish the assets; the Pages workflow deploys after the merge. Unchanged Kaggle versions are skipped, including when an update PR is still open.

To enable downloads, add a repository Actions secret named `KAGGLE_API_TOKEN` containing an API token from Kaggle's account settings. Do not commit or share the token. The workflow needs `contents: write` and `pull-requests: write`; in **Settings > Actions > General > Workflow permissions**, enable read/write access and **Allow GitHub Actions to create and approve pull requests**. No bypass for `main` is required.

The workflow can also be started manually with `workflow_dispatch`. Updates depend on the Kaggle dataset publisher releasing a new version; the workflow does not publish stale or unchanged source data. Training datasets and Python model binaries are not part of the Pages artifact.
