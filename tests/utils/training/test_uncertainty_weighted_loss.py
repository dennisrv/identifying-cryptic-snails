import math

import pytest
import torch

from src.training.styles.uncertainty_weighted_loss import UncertaintyWeightedLoss


def test_at_initialization_combines_as_plain_sum():
    # log_vars start at 0 -> exp(-0) == 1 for every task and sum(log_vars) == 0,
    # so the combined loss is just the unweighted sum of the task losses.
    # This pins down that the previous hardcoded 2x factor is gone.
    loss = UncertaintyWeightedLoss(n_tasks=2)

    combined = loss(torch.tensor(3.0), torch.tensor(5.0))

    assert torch.isclose(combined, torch.tensor(8.0))


def test_combine_matches_kendall_formula_for_nonzero_log_vars():
    loss = UncertaintyWeightedLoss(n_tasks=2)
    with torch.no_grad():
        loss.log_vars.copy_(torch.tensor([0.5, -1.0]))

    task_losses = (torch.tensor(2.0), torch.tensor(4.0))
    combined = loss(*task_losses)

    expected = (
            math.exp(-0.5) * 2.0
            + math.exp(1.0) * 4.0
            + (0.5 + -1.0)
    )
    assert torch.isclose(combined, torch.tensor(expected))


def test_log_vars_are_learnable_and_receive_gradients():
    loss = UncertaintyWeightedLoss(n_tasks=2)

    assert isinstance(loss.log_vars, torch.nn.Parameter)
    assert loss.log_vars.requires_grad
    # parameters() must expose them so callers can hand them to the optimizer
    assert any(p is loss.log_vars for p in loss.parameters())

    combined = loss(torch.tensor(3.0), torch.tensor(5.0))
    combined.backward()

    assert loss.log_vars.grad is not None
    assert loss.log_vars.grad.shape == (2,)


def test_gradients_flow_back_into_task_losses():
    loss = UncertaintyWeightedLoss(n_tasks=2)
    l1 = torch.tensor(3.0, requires_grad=True)
    l2 = torch.tensor(5.0, requires_grad=True)

    loss(l1, l2).backward()

    # at init the precision weights are 1, so d(combined)/d(l_i) == 1
    assert torch.isclose(l1.grad, torch.tensor(1.0))
    assert torch.isclose(l2.grad, torch.tensor(1.0))


@pytest.mark.parametrize("n_tasks", [1, 2, 3])
def test_parameter_shape_tracks_n_tasks(n_tasks):
    loss = UncertaintyWeightedLoss(n_tasks=n_tasks)
    assert loss.log_vars.shape == (n_tasks,)
    assert torch.equal(loss.log_vars.detach(), torch.zeros(n_tasks))


def test_wrong_number_of_losses_raises():
    loss = UncertaintyWeightedLoss(n_tasks=2)

    with pytest.raises(ValueError):
        loss(torch.tensor(1.0))

    with pytest.raises(ValueError):
        loss(torch.tensor(1.0), torch.tensor(2.0), torch.tensor(3.0))


def test_module_can_move_devices():
    # the training styles build the module then .to(device); ensure that keeps it usable
    loss = UncertaintyWeightedLoss(n_tasks=2).to("cpu")
    combined = loss(torch.tensor(1.0), torch.tensor(2.0))
    assert combined.device.type == "cpu"
