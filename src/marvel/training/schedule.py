def learning_rate_at(epoch: int, total_epochs: int, start: float = 1e-4, end: float = 1e-5) -> float:
    if total_epochs < 1 or not 0 <= epoch < total_epochs:
        raise ValueError("epoch is outside the schedule")
    if total_epochs == 1 or epoch == 0: return start
    if epoch == total_epochs-1: return end
    return start + (end-start)*epoch/(total_epochs-1)
