import torch
from torch import nn

from src.models import MultimodalNetwork


class _StubEncoder(nn.Module):
    """Maps an (b, image_embedding_dim) tensor straight through, so tests don't need a real
    image backbone."""

    def forward(self, x):
        return x


def _make_network(p_drop_image=0.0, p_drop_tabular=0.0, image_dim=8, num_tabular=6):
    return MultimodalNetwork(
        n_outputs=3,
        embedding_network=_StubEncoder(),
        image_embedding_dim=image_dim,
        num_tabular_features=num_tabular,
        p_drop_image=p_drop_image,
        p_drop_tabular=p_drop_tabular,
    )


def test_modality_dropout_zeros_image_branch():
    net = _make_network(p_drop_image=1.0)
    image_emb = torch.ones(4, 8)
    tabular_emb = torch.ones(4, 4)

    out_image, out_tabular = net._apply_modality_dropout(image_emb, tabular_emb)

    assert torch.all(out_image == 0.0)          # image dropped for every sample
    assert torch.all(out_tabular == 1.0)         # tabular untouched


def test_modality_dropout_zeros_tabular_branch():
    net = _make_network(p_drop_tabular=1.0)
    image_emb = torch.ones(4, 8)
    tabular_emb = torch.ones(4, 4)

    out_image, out_tabular = net._apply_modality_dropout(image_emb, tabular_emb)

    assert torch.all(out_image == 1.0)
    assert torch.all(out_tabular == 0.0)


def test_modality_dropout_never_drops_both():
    net = _make_network(p_drop_image=1.0, p_drop_tabular=1.0)
    image_emb = torch.ones(64, 8)
    tabular_emb = torch.ones(64, 4)

    out_image, out_tabular = net._apply_modality_dropout(image_emb, tabular_emb)

    image_alive = out_image.abs().sum(dim=1) > 0
    tabular_alive = out_tabular.abs().sum(dim=1) > 0
    # exactly one modality survives per sample (never both dropped, never both kept here)
    assert torch.all(image_alive ^ tabular_alive)


def test_no_dropout_when_probs_zero():
    net = _make_network(p_drop_image=0.0, p_drop_tabular=0.0)
    image_emb = torch.randn(4, 8)
    tabular_emb = torch.randn(4, 4)

    out_image, out_tabular = net._apply_modality_dropout(image_emb, tabular_emb)

    assert torch.equal(out_image, image_emb)
    assert torch.equal(out_tabular, tabular_emb)


def test_inference_mode_keeps_image_modality():
    # even with p_drop_image=1.0, eval mode must not drop anything: the image still influences output
    net = _make_network(p_drop_image=1.0)
    net.eval()

    features = torch.randn(4, 6)
    image_a = torch.randn(4, 8)
    image_b = torch.randn(4, 8)

    with torch.no_grad():
        out_a = net(image_a, features)
        out_b = net(image_b, features)

    assert not torch.allclose(out_a, out_b)  # output depends on the image => image not zeroed
