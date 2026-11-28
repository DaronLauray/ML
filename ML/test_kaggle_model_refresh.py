import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd

import nba_winner_predictor as winner
import refresh_kaggle_models as refresh


class KaggleVersionTests(unittest.TestCase):
    def test_metadata_request_authenticates_with_kaggle_api_token(self):
        response = MagicMock()
        response.__enter__.return_value = response
        response.read.return_value = b'{"currentVersionNumberNullable": 561}'

        with patch.dict('os.environ', {'KAGGLE_API_TOKEN': 'test-token'}):
            with patch.object(refresh, 'urlopen', return_value=response) as urlopen:
                version = refresh.latest_dataset_version()

        request = urlopen.call_args.args[0]
        self.assertEqual(request.get_header('Authorization'), 'Bearer test-token')
        self.assertEqual(version, 561)

    def test_metadata_request_requires_kaggle_api_token(self):
        with patch.dict('os.environ', {'KAGGLE_API_TOKEN': ''}):
            with self.assertRaisesRegex(RuntimeError, 'KAGGLE_API_TOKEN'):
                refresh.latest_dataset_version()

    def test_reads_current_version_from_dataset_metadata(self):
        self.assertEqual(
            refresh.parse_dataset_version({'currentVersionNumberNullable': 561}),
            561,
        )

    def test_rejects_metadata_without_a_version(self):
        with self.assertRaises(RuntimeError):
            refresh.parse_dataset_version({})

    def test_only_refreshes_when_the_published_version_changes(self):
        self.assertFalse(refresh.version_changed(561, '561'))
        self.assertTrue(refresh.version_changed(562, '561'))
        self.assertTrue(refresh.version_changed(561, None))

    def test_existing_update_branch_version_prevents_retraining(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            version_file = Path(temp_dir) / 'kaggle-dataset-version.txt'
            version_file.write_text('561', encoding='utf-8')
            with patch.object(refresh, 'VERSION_FILE', version_file):
                with patch.dict(
                    'os.environ',
                    {'KAGGLE_RECORDED_VERSION': '562'},
                ):
                    recorded = refresh.read_recorded_version()

        self.assertEqual(recorded, '562')

    def test_main_marker_wins_when_newer_than_update_branch(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            version_file = Path(temp_dir) / 'kaggle-dataset-version.txt'
            version_file.write_text('563', encoding='utf-8')
            with patch.object(refresh, 'VERSION_FILE', version_file):
                with patch.dict(
                    'os.environ',
                    {'KAGGLE_RECORDED_VERSION': '562'},
                ):
                    recorded = refresh.read_recorded_version()

        self.assertEqual(recorded, '563')


class KaggleTrainingCliTests(unittest.TestCase):
    def test_train_option_does_not_start_interactive_console(self):
        with patch('sys.argv', ['nba_winner_predictor.py', '--train']):
            with patch.object(winner, 'train_model') as train_model:
                with patch.object(winner, 'run_console_ui') as run_console_ui:
                    winner.main()

        train_model.assert_called_once_with()
        run_console_ui.assert_not_called()


class KaggleCsvFallbackTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.data_dir = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_team_ratings_are_loaded_from_extended_stats(self):
        pd.DataFrame({
            'gameId': ['001'],
            'gameDateTimeEst': ['2026-01-01'],
            'teamId': ['10'],
            'netRating': ['4.5'],
            'offensiveRating': ['112.5'],
            'defensiveRating': ['108.0'],
        }).to_csv(self.data_dir / 'TeamStatisticsExtended.csv', index=False)

        with patch.object(winner, 'DATA_DIR', str(self.data_dir)):
            ratings = winner.load_team_advanced()

        self.assertEqual(
            ratings[['netRating', 'offRating', 'defRating']].iloc[0].tolist(),
            [4.5, 112.5, 108.0],
        )
        self.assertEqual(ratings.iloc[0]['gameId'], '001')

    def test_usage_percentages_are_loaded_from_extended_player_stats(self):
        pd.DataFrame({
            'gameId': ['001'],
            'playerteamName': ['Celtics'],
            'usagePercentage': ['0.275'],
        }).to_csv(self.data_dir / 'PlayerStatisticsExtended.csv', index=False)

        with patch.object(winner, 'DATA_DIR', str(self.data_dir)):
            usage = winner.load_player_usage()

        self.assertEqual(usage.iloc[0]['usgPct'], 0.275)
        self.assertEqual(usage.iloc[0]['gameId'], '001')


if __name__ == '__main__':
    unittest.main()
