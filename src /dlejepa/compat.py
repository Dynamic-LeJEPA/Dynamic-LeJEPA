"""Checkpoint compatibility. The released Phase 3 checkpoints name the two
LayerNorms of each transformer block `n1`/`n2`; this package calls them
`norm1`/`norm2`. `load_state_dict_compat` accepts either."""


def rename_legacy_keys(state_dict):
    return {k.replace(".n1.", ".norm1.").replace(".n2.", ".norm2."): v
            for k, v in state_dict.items()}


def load_state_dict_compat(module, state_dict, strict=True):
    return module.load_state_dict(rename_legacy_keys(state_dict), strict=strict)
