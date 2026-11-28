import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

import nba_winner_predictor as winner
from refresh_kaggle_models import parse_dataset_version, version_changed


class KaggleVersionTests(unittest.TestCase):
    def test_reads_current_version_from_dataset_metadata(self):
        self.assertEqual(
            parse_dataset_version({'currentVersionNumberNullable': 561}),
            561,
        )

    def test_rejects_metadata_without_a_version(self):
        with self.assertRaises(RuntimeError):
            parse_dataset_version({})

    def test_only_refreshes_when_the_published_version_changes(self):
        self.assertFalse(version_changed(561, '561'))
        self.assertTrue(version_changed(562, '561'))
        self.assertTrue(version_changed(561, None))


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
