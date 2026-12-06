import torch
from dlejepa.compat import rename_legacy_keys


def test_rename_legacy_keys():
    sd = {"blocks.0.n1.weight": torch.zeros(1), "blocks.0.n2.bias": torch.zeros(1),
          "blocks.0.attn.qkv.weight": torch.zeros(1)}
    out = rename_legacy_keys(sd)
    assert set(out) == {"blocks.0.norm1.weight", "blocks.0.norm2.bias",
                        "blocks.0.attn.qkv.weight"}
