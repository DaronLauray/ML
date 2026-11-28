import json
import os
import shutil
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / 'Data'
VERSION_FILE = ROOT / '.github' / 'kaggle-dataset-version.txt'
DATASET = 'eoinamoore/historical-nba-data-and-player-box-scores'
DATASET_API_URL = f'https://www.kaggle.com/api/v1/datasets/view/{DATASET}'
SOURCE_FILES = (
    'Games.csv',
    'TeamStatistics.csv',
    'TeamStatisticsExtended.csv',
    'PlayerStatisticsExtended.csv',
)


def parse_dataset_version(metadata):
    version = metadata.get('currentVersionNumberNullable')
    if version is None:
        version = metadata.get('currentVersionNumber')
    if not isinstance(version, int) or version < 1:
        raise RuntimeError('Kaggle returned an invalid dataset version.')
    return version


def get_kaggle_api_token():
    token = os.environ.get('KAGGLE_API_TOKEN', '').strip()
    if not token:
        raise RuntimeError(
            'Configure the KAGGLE_API_TOKEN GitHub Actions secret before querying Kaggle.'
        )
    return token


def latest_dataset_version():
    token = get_kaggle_api_token()
    request = Request(
        DATASET_API_URL,
        headers={
            'Authorization': f'Bearer {token}',
            'User-Agent': 'NBA-model-refresh/1.0',
        },
    )
    try:
        with urlopen(request, timeout=30) as response:
            metadata = json.load(response)
    except URLError as error:
        raise RuntimeError(f'Could not query Kaggle dataset metadata: {error}') from error
    return parse_dataset_version(metadata)


def version_changed(latest_version, recorded_version):
    return str(latest_version) != str(recorded_version or '').strip()


def read_recorded_version():
    versions = []
    branch_version = os.environ.get('KAGGLE_RECORDED_VERSION')
    if branch_version and branch_version.strip():
        versions.append(branch_version.strip())
    if VERSION_FILE.exists():
        main_version = VERSION_FILE.read_text(encoding='utf-8').strip()
        if main_version:
            versions.append(main_version)

    if not versions:
        return None
    if not all(version.isdigit() for version in versions):
        raise RuntimeError('A stored Kaggle dataset version marker is invalid.')
    return str(max(int(version) for version in versions))


def write_github_output(name, value):
    output_path = os.environ.get('GITHUB_OUTPUT')
    if output_path:
        with open(output_path, 'a', encoding='utf-8') as output:
            output.write(f'{name}={value}\n')


def download_source_files(version):
    get_kaggle_api_token()

    import kagglehub

    versioned_dataset = f'{DATASET}/versions/{version}'
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for filename in SOURCE_FILES:
        downloaded = Path(kagglehub.dataset_download(
            versioned_dataset,
            path=filename,
            force_download=True,
            output_dir=str(DATA_DIR),
        ))
        if not downloaded.is_file() or downloaded.stat().st_size == 0:
            raise RuntimeError(f'Kaggle did not produce a valid {filename}.')

        destination = DATA_DIR / filename
        if downloaded.resolve() != destination.resolve():
            shutil.copy2(downloaded, destination)
        print(f'Downloaded {filename} ({destination.stat().st_size:,} bytes)')


def main():
    version = latest_dataset_version()
    recorded_version = read_recorded_version()
    changed = version_changed(version, recorded_version)
    write_github_output('version', version)
    write_github_output('changed', str(changed).lower())

    if not changed:
        print(f'Kaggle dataset is still at version {version}; skipping retraining.')
        return

    print(f'Updating training data from Kaggle dataset version {version}.')
    download_source_files(version)


if __name__ == '__main__':
    main()
