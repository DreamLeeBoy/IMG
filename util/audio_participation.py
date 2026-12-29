"""Bookkeeping for IMG's audio auxiliary-loss mask and AV fusion weights.

All inputs are detached CPU values. This module does not change model training.
"""


class AudioParticipationStats:
    def __init__(self):
        self.seen_samples = set()
        self.ever_participating_samples = set()
        self.seen_audio_tracks = set()
        self.ever_participating_audio_tracks = set()
        self.reset_epoch()

    def reset_epoch(self):
        self.samples_total = 0
        self.samples_participating = 0
        self.audio_tracks = set()
        self.participating_audio_tracks = set()
        self.excluded_audio_tracks = set()
        self.labela_sum = 0.0
        self.predicted_ap_sum = 0.0
        self.effective_ap_sum = 0.0
        self.zero_effective_ap_samples = 0
        self.excluded_samples_with_nonzero_ap = 0

    @property
    def samples_excluded(self):
        return self.samples_total - self.samples_participating

    @property
    def participation_rate(self):
        return self.samples_participating / max(self.samples_total, 1)

    def update(self, records, values):
        """Record [boola, param_a, labela, effective_ap] for each query."""
        if len(records) != len(values):
            raise ValueError("Participation statistics must have one row per training sample")

        for record, (flag, predicted_ap, labela, effective_ap) in zip(records, values):
            sample_id = record["sample_id"]
            vid = record["vid"]
            self.samples_total += 1
            self.audio_tracks.add(vid)
            self.seen_samples.add(sample_id)
            self.seen_audio_tracks.add(vid)
            self.labela_sum += labela
            self.predicted_ap_sum += predicted_ap
            self.effective_ap_sum += effective_ap

            if effective_ap == 0.0:
                self.zero_effective_ap_samples += 1
            if flag == 1:
                self.samples_participating += 1
                self.participating_audio_tracks.add(vid)
                self.ever_participating_samples.add(sample_id)
                self.ever_participating_audio_tracks.add(vid)
            else:
                self.excluded_audio_tracks.add(vid)
                if effective_ap > 0.0:
                    self.excluded_samples_with_nonzero_ap += 1

    def summary(self):
        """Current epoch counts plus cumulative 'never selected' counts."""
        denominator = max(self.samples_total, 1)
        return {
            "samples_total": self.samples_total,
            "samples_participating": self.samples_participating,
            "samples_excluded": self.samples_excluded,
            "sample_participation_rate": self.participation_rate,
            "audio_tracks_total": len(self.audio_tracks),
            "audio_tracks_participating": len(self.participating_audio_tracks),
            "audio_tracks_fully_excluded": len(self.audio_tracks - self.participating_audio_tracks),
            "audio_tracks_partially_excluded": len(self.excluded_audio_tracks & self.participating_audio_tracks),
            "samples_seen_cumulative": len(self.seen_samples),
            "samples_never_participated_cumulative": len(self.seen_samples - self.ever_participating_samples),
            "audio_tracks_seen_cumulative": len(self.seen_audio_tracks),
            "audio_tracks_never_participated_cumulative": len(self.seen_audio_tracks - self.ever_participating_audio_tracks),
            "mean_labela": self.labela_sum / denominator,
            "mean_predicted_ap": self.predicted_ap_sum / denominator,
            "mean_effective_ap": self.effective_ap_sum / denominator,
            "zero_effective_ap_samples": self.zero_effective_ap_samples,
            "excluded_samples_with_nonzero_ap": self.excluded_samples_with_nonzero_ap,
        }
