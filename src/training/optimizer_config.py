from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import torch
from torch import nn

args_dict = dict[str, str | int | float | bool | None]

import math


@dataclass
class WeightDecayScheduler(ABC):
    optimizer: torch.optim.Optimizer
    base_value: float
    final_value: float
    total_steps: int
    last_step: int = -1

    @abstractmethod
    def get_last_value(self):
        ...

    @abstractmethod
    def step(self):
        ...


class CosineWDScheduler(WeightDecayScheduler):
    def step(self):
        self.last_step += 1
        t = min(self.last_step, self.total_steps)

        wd = self.final_value + 0.5 * (
                self.base_value - self.final_value
        ) * (1 + math.cos(math.pi * t / self.total_steps))

        for group in self.optimizer.param_groups:
            # optional: only update groups that actually use WD
            if group.get("weight_decay", 0.0) > 0:
                group["weight_decay"] = wd

    def get_last_value(self):
        t = min(self.last_step, self.total_steps)
        return self.final_value + 0.5 * (
                self.base_value - self.final_value
        ) * (1 + math.cos(math.pi * t / self.total_steps))


def filter_param_groups_for_weight_decay(model):
    regularized = []
    not_regularized = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        # we do not regularize biases nor Norm parameters
        if name.endswith(".bias") or len(param.shape) == 1 or "norm" in name.lower():
            not_regularized.append(param)
        else:
            regularized.append(param)
    return [{'params': regularized}, {'params': not_regularized, 'weight_decay': 0.}]


@dataclass
class OptimizerConfig:
    optimizer_class: type[torch.optim.Optimizer]
    optimizer_kwargs: args_dict

    lr_scheduler_class: type[torch.optim.lr_scheduler.LRScheduler] | None = None
    lr_scheduler_kwargs: args_dict = field(default_factory=dict)

    warmup: int = 0
    warmup_start_factor: float = 0.1

    gradient_clip_value: float = torch.inf

    weight_decay_scheduler_class: type[WeightDecayScheduler] | None = None
    weight_decay_scheduler_kwargs: args_dict = field(default_factory=dict)

    def make_optimizer(self, model: nn.Module):
        # always split out 1-D params (biases, BatchNorm/Norm affine) so weight decay never
        # applies to them -- decaying BN gamma in particular would shrink the embedding scale
        # and is standard practice to avoid regardless of whether a WD schedule is used.
        params = filter_param_groups_for_weight_decay(model)
        return self.optimizer_class(params, **self.optimizer_kwargs)

    def make_lr_scheduler(self, optimizer):
        main_scheduler = None
        if self.lr_scheduler_class is not None:
            main_scheduler = self.lr_scheduler_class(
                optimizer,
                **self.lr_scheduler_kwargs,
            )

        if self.warmup <= 0:
            return main_scheduler

        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=self.warmup_start_factor,
            end_factor=1.0,
            total_iters=self.warmup,
        )

        if main_scheduler is None:
            return warmup_scheduler

        return torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, main_scheduler],
            milestones=[self.warmup],
        )

    def make_weight_decay_scheduler(self, optimizer):
        if self.weight_decay_scheduler_class is None:
            return None
        return self.weight_decay_scheduler_class(
            optimizer,
            **self.weight_decay_scheduler_kwargs,
        )
