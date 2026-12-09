import unittest

import torch

from model.layers import QueryConditionedAudioVisualInteraction


class QueryConditionedAudioVisualInteractionTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)
        self.module = QueryConditionedAudioVisualInteraction(
            dim=16, drop_rate=0.0
        )

    def test_output_shape_masking_and_gradients(self):
        video = torch.randn(2, 5, 16, requires_grad=True)
        audio = torch.randn(2, 5, 16, requires_grad=True)
        query_video = torch.randn(2, 4, 16, requires_grad=True)
        query_audio = torch.randn(2, 4, 16, requires_grad=True)
        video_mask = torch.tensor([
            [1, 1, 1, 1, 1],
            [1, 1, 1, 0, 0],
        ], dtype=torch.float32)
        query_mask = torch.tensor([
            [1, 1, 1, 1],
            [1, 1, 0, 0],
        ], dtype=torch.float32)

        output = self.module(
            video, audio, query_video, query_audio, video_mask, query_mask
        )

        self.assertEqual(output.shape, video.shape)
        self.assertTrue(torch.isfinite(output).all())
        self.assertTrue(torch.equal(
            output[1, 3:], torch.zeros_like(output[1, 3:])
        ))

        output.square().mean().backward()
        for tensor in (video, audio, query_video, query_audio):
            self.assertIsNotNone(tensor.grad)
            self.assertTrue(torch.isfinite(tensor.grad).all())

    def test_padded_audio_values_do_not_affect_valid_video_outputs(self):
        video = torch.randn(2, 5, 16)
        audio = torch.randn(2, 5, 16)
        query_video = torch.randn(2, 4, 16)
        query_audio = torch.randn(2, 4, 16)
        video_mask = torch.tensor([
            [1, 1, 1, 1, 1],
            [1, 1, 1, 0, 0],
        ], dtype=torch.float32)
        query_mask = torch.tensor([
            [1, 1, 1, 1],
            [1, 1, 0, 0],
        ], dtype=torch.float32)

        changed_audio = audio.clone()
        changed_audio[1, 3:] = 1e4

        with torch.no_grad():
            output_a = self.module(
                video, audio, query_video, query_audio,
                video_mask, query_mask
            )
            output_b = self.module(
                video, changed_audio, query_video, query_audio,
                video_mask, query_mask
            )

        self.assertTrue(torch.allclose(
            output_a[1, :3], output_b[1, :3], atol=1e-6, rtol=1e-6
        ))


if __name__ == "__main__":
    unittest.main()
