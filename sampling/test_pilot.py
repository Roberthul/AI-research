import unittest
import torch
from pilot import corrupt, probabilities


class PilotTests(unittest.TestCase):
    def test_noise(self):
        y = torch.arange(50000) % 10
        noisy = corrupt(y, 13)
        self.assertEqual(int((y != noisy).sum()), 5000)
        self.assertTrue(torch.equal(noisy, corrupt(y, 13)))
        self.assertTrue(torch.equal(y, torch.arange(50000) % 10))
        self.assertTrue(bool(((noisy >= 0) & (noisy < 10)).all()))

    def test_sampling(self):
        cache = torch.tensor([0., 1., 9.])
        p = probabilities(cache, "P")
        torch.testing.assert_close(p, probabilities(cache, "C"))
        torch.testing.assert_close(p.sum(), torch.tensor(1.))
        self.assertTrue(p[2] > p[1] > p[0])
        self.assertTrue(bool((1 / (3 * p) <= 5).all()))
        torch.testing.assert_close(probabilities(cache, "U"), torch.ones(3) / 3)

    def test_correction_in_expectation(self):
        p = probabilities(torch.tensor([1., 4., 12.]), "C")
        values = torch.tensor([3., -1., 7.])
        torch.testing.assert_close((p * (values / (3 * p))).sum(), values.mean())
