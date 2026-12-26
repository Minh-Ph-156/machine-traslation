from torch.optim.lr_scheduler import LRScheduler


class CustomLearningRateScheduler(LRScheduler):
    """lr = d_model^-0.5 * min(step^-0.5, step * warmup^-1.5). Gọi .step() sau MỖI batch."""

    def __init__(self, optimizer, d_model, warmup_steps=4000, last_epoch=-1):
        self.d_model = d_model
        self.warmup_steps = warmup_steps
        super(CustomLearningRateScheduler, self).__init__(optimizer, last_epoch)

    def get_lr(self):
        step_num = max(1, self.last_epoch + 1)
        lr = (self.d_model ** -0.5) * min(step_num ** -0.5, step_num * (self.warmup_steps ** -1.5))
        lrs = []
        for _ in self.base_lrs:
            lrs.append(lr)
        return lrs
