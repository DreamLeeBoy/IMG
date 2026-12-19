import unittest
from types import SimpleNamespace

import torch

from model.IMGNet import IMGNet, IMGNet4VLM
from model.losses import gaussian_cdl_loss


class EgoIMGIntegrationTest(unittest.TestCase):
    def _check_model(self, cls):
        torch.manual_seed(15)
        config = SimpleNamespace(
            dim=128, word_size=32, char_size=32, word_dim=300, char_dim=50,
            drop_rate=0.0, video_feature_dim=24, audio_feature_dim=16,
            text_feature_dim=32, num_heads=8, max_pos_len=16,
            event_num=3, slot_layers=1, layers=1,
            local_fusion_mode='ego', ego_alpha=12,
        )
        model = cls(config, word_vectors=None)
        video = torch.randn(2, 7, 24)
        audio = torch.randn(2, 7, 16)
        mask = torch.tensor([[1] * 5 + [0] * 2, [1] * 7], dtype=torch.float32)
        qmask = torch.ones(2, 4)
        start, end = torch.tensor([0, 1]), torch.tensor([2, 4])
        if cls is IMGNet:
            words = torch.randint(1, 32, (2, 4))
            chars = torch.randint(1, 32, (2, 4, 6))
            output = model(words, chars, video, mask, audio, qmask, 1.0)
        else:
            text = torch.randn(2, 4, 32)
            output = model(video, mask, audio, text, qmask, 1.0)

        self.assertEqual(len(output), 10)
        for logits in output[:6]:
            self.assertEqual(logits.shape, (2, 7))
        # Verify the original Gaussian CDL can train both content branches.
        loss = sum(gaussian_cdl_loss(logits, start if i % 2 == 0 else end,
                                     mask, 0.3).mean()
                   for i, logits in enumerate(output[:6]))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        fusion = model.local_audio_fusion
        for p in (fusion.gamma_a, fusion.gamma_v, fusion.contenta.key_proj.weight,
                  fusion.contenta.value_proj.weight, fusion.contentv.key_proj.weight,
                  fusion.contentv.value_proj.weight):
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.abs().sum().item(), 0.0)

    def test_imgnet(self):
        self._check_model(IMGNet)

    def test_imgnet4vlm(self):
        self._check_model(IMGNet4VLM)


if __name__ == '__main__':
    unittest.main()
