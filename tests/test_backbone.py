import torch
from models.backbone import load_backbone


def test_backbone_shapes_and_bn_only():
    bb = load_backbone(device="cpu")
    x = torch.randn(4, 3, 32, 32)
    f = bb.features(x); l = bb.logits(x)
    assert f.shape == (4, 128) and l.shape == (4, 10)
    assert bb.W.shape == (10, 128)
    trainable = [p for p in bb.model.parameters() if p.requires_grad]
    bn = bb.bn_affine_params()
    assert trainable and all(any(p is q for q in bn) for p in trainable)  # only BN affine trainable
