import unittest
import torch
from transformer.optimizer import CustomLearningRateScheduler


class SchedulerTest(unittest.TestCase):
    def test_warmup_then_decay(self):
        p = torch.nn.Parameter(torch.zeros(1))
        opt = torch.optim.Adam([p], lr=1.0)
        sch = CustomLearningRateScheduler(opt, d_model=64, warmup_steps=10)
        lrs = []
        for _ in range(30):
            lrs.append(opt.param_groups[0]['lr'])
            opt.step()
            sch.step()
        peak = max(lrs)
        self.assertTrue(lrs[0] < peak)
        self.assertTrue(lrs[-1] < peak)
        self.assertAlmostEqual(peak, 64 ** -0.5 * 10 ** -0.5, places=5)


if __name__ == '__main__':
    unittest.main()
