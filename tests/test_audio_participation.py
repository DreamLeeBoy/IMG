import unittest

from util.audio_participation import AudioParticipationStats


class TestAudioParticipationStats(unittest.TestCase):
    def test_counts_batches_and_deduplicates_audio_tracks(self):
        stats = AudioParticipationStats()
        records = [
            {"sample_id": 1, "vid": "a"},
            {"sample_id": 2, "vid": "a"},
            {"sample_id": 3, "vid": "b"},
        ]
        stats.update(records[:2], [[1, .7, .8, .6], [0, .2, 0, .35]])
        stats.update(records[2:], [[0, .1, 0, .3]])
        result = stats.summary()
        self.assertEqual(result["samples_total"], 3)
        self.assertEqual(result["samples_participating"], 1)
        self.assertEqual(result["samples_excluded"], 2)
        self.assertAlmostEqual(result["sample_participation_rate"], 1 / 3)
        self.assertEqual(result["audio_tracks_total"], 2)
        self.assertEqual(result["audio_tracks_participating"], 1)
        self.assertEqual(result["audio_tracks_fully_excluded"], 1)
        self.assertEqual(result["audio_tracks_partially_excluded"], 1)
        self.assertEqual(result["excluded_samples_with_nonzero_ap"], 2)
        self.assertEqual(result["zero_effective_ap_samples"], 0)
        self.assertAlmostEqual(result["mean_labela"], .8 / 3)
        self.assertAlmostEqual(result["mean_predicted_ap"], 1 / 3)
        self.assertAlmostEqual(result["mean_effective_ap"], 1.25 / 3)

    def test_epoch_reset_retains_cumulative_counts(self):
        stats = AudioParticipationStats()
        records = [
            {"sample_id": 1, "vid": "a"},
            {"sample_id": 2, "vid": "b"},
            {"sample_id": 3, "vid": "c"},
        ]
        stats.update(records, [[1, .8, .9, .8], [0, .1, 0, 0], [0, .2, 0, .2]])
        self.assertEqual(stats.summary()["samples_never_participated_cumulative"], 2)
        stats.reset_epoch()
        stats.update(records, [[0, .2, 0, .2], [1, .8, .9, .8], [0, 0, 0, 0]])
        result = stats.summary()
        self.assertEqual(result["samples_total"], 3)
        self.assertEqual(result["samples_participating"], 1)
        self.assertEqual(result["samples_seen_cumulative"], 3)
        self.assertEqual(result["samples_never_participated_cumulative"], 1)
        self.assertEqual(result["audio_tracks_never_participated_cumulative"], 1)
        self.assertEqual(result["zero_effective_ap_samples"], 1)
        self.assertEqual(result["excluded_samples_with_nonzero_ap"], 1)

    def test_empty_and_all_excluded(self):
        stats = AudioParticipationStats()
        self.assertEqual(stats.summary()["sample_participation_rate"], 0)
        stats.update([{"sample_id": 1, "vid": "a"}], [[0, 0, 0, 0]])
        result = stats.summary()
        self.assertEqual(result["samples_excluded"], 1)
        self.assertEqual(result["samples_participating"], 0)
        self.assertEqual(result["audio_tracks_fully_excluded"], 1)
        self.assertEqual(result["zero_effective_ap_samples"], 1)

    def test_mismatched_record_count(self):
        stats = AudioParticipationStats()
        with self.assertRaises(ValueError):
            stats.update([{"sample_id": 1, "vid": "a"}], [])


if __name__ == "__main__":
    unittest.main()
