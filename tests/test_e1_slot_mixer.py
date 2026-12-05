import unittest

import torch

from model.layers import (
    AsymmetricGroupSlotMixer,
    EventAudioFusionE1,
    SharedBiGRUTimeMixer,
)


class TestE1SlotMixer(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)

    def test_shared_bidirectional_gru_respects_padding_and_backpropagates(self):
        module = SharedBiGRUTimeMixer(dim=16, drop_rate=0.0)
        x = torch.randn(2, 7, 16, requires_grad=True)
        mask = torch.tensor(
            [[1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0, 0]],
            dtype=torch.float32,
        )

        output = module(x, mask)
        self.assertEqual(tuple(output.shape), (2, 7, 16))
        self.assertTrue(torch.allclose(output[1, 4:], torch.zeros_like(output[1, 4:])))
        output.square().mean().backward()
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_asymmetric_mask_blocks_video_to_audio_slot_flow(self):
        module = AsymmetricGroupSlotMixer(dim=16, num_heads=4, drop_rate=0.0)
        module.eval()
        video_slots = torch.randn(2, 3, 16)
        audio_slots = torch.randn(2, 3, 16)
        changed_video_slots = video_slots + 3.0 * torch.randn_like(video_slots)

        _, audio_out_1 = module(video_slots, audio_slots)
        _, audio_out_2 = module(changed_video_slots, audio_slots)
        self.assertTrue(torch.allclose(audio_out_1, audio_out_2, atol=1e-6, rtol=1e-6))

        changed_audio_slots = audio_slots + 3.0 * torch.randn_like(audio_slots)
        video_out_1, _ = module(video_slots, audio_slots)
        video_out_2, _ = module(video_slots, changed_audio_slots)
        self.assertFalse(torch.allclose(video_out_1, video_out_2, atol=1e-6, rtol=1e-6))

    def test_event_audio_fusion_e1_output_shape_and_finiteness(self):
        module = EventAudioFusionE1(
            dim=16,
            num_heads=4,
            event_num=3,
            slot_layers=2,
            drop_rate=0.0,
        )
        module.eval()
        video = torch.randn(2, 7, 16)
        audio = torch.randn(2, 7, 16)
        audio_importance = torch.sigmoid(torch.randn(2, 7, 1))
        mask = torch.tensor(
            [[1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 0, 0]],
            dtype=torch.float32,
        )

        output = module(video, audio, audio_importance, mask)
        self.assertEqual(tuple(output.shape), (2, 7, 16))
        self.assertTrue(torch.isfinite(output).all())
        self.assertTrue(torch.allclose(output[1, 5:], torch.zeros_like(output[1, 5:])))

    def test_e1_t_temporal_only_ablation(self):
        module = EventAudioFusionE1(
            dim=16,
            num_heads=4,
            event_num=3,
            slot_layers=2,
            drop_rate=0.0,
            use_asymmetric=False,
        )
        module.eval()
        video = torch.randn(2, 7, 16)
        audio = torch.randn(2, 7, 16)
        audio_importance = torch.sigmoid(torch.randn(2, 7, 1))
        mask = torch.tensor(
            [[1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 0, 0]],
            dtype=torch.float32,
        )
        output = module(video, audio, audio_importance, mask)
        self.assertEqual(tuple(output.shape), (2, 7, 16))
        self.assertTrue(torch.isfinite(output).all())


if __name__ == "__main__":
    unittest.main()
