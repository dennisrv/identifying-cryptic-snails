import torch
import torch.nn as nn


class UncertaintyWeightedLoss(nn.Module):
    """Combine several task losses with learned, per-task uncertainty weighting.

    Implements the homoscedastic-uncertainty weighting of Kendall, Gal & Cipolla
    ("Multi-Task Learning Using Uncertainty to Weigh Losses ...", https://arxiv.org/pdf/1705.07115.pdf).
    For per-task losses ``L_i`` and learnable log-variance parameters ``s_i`` the combined loss is::

        sum_i exp(-s_i) * L_i + sum_i s_i

    ``exp(-s_i)`` is the precision (inverse variance) the optimizer learns for task ``i`` — noisier tasks
    get down-weighted automatically — while the ``+ sum_i s_i`` term penalises driving the weights to
    zero, so they cannot collapse. The parameters start at 0 (all tasks equally weighted, unit precision).

    The module owns the only learnable state, so callers register its parameters with the optimizer once
    (``optimizer.add_param_group({"params": loss.parameters()})``) and must place it on the right device
    (``.to(device)``); there is no need to re-move it every step.
    """

    def __init__(self, n_tasks: int):
        super().__init__()
        self.n_tasks = n_tasks
        # one log-variance per task; 0 -> exp(-0) == 1, i.e. all tasks equally weighted to start
        self.log_vars = nn.Parameter(torch.zeros(n_tasks))

    def forward(self, *losses: torch.Tensor) -> torch.Tensor:
        if len(losses) != self.n_tasks:
            raise ValueError(f"expected {self.n_tasks} task losses, got {len(losses)}")
        stacked_losses = torch.stack(losses, dim=0)
        return stacked_losses @ torch.exp(-self.log_vars) + self.log_vars.sum()
