"""Load released OSFAL checkpoints with explicit backward compatibility."""

import torch


OPTIONAL_TRAINING_BUFFERS = {
    "adaptive_view_layer_selector.last_candidate_index",
    "adaptive_view_layer_selector.routing_previous_index",
    "adaptive_view_layer_selector.routing_switch_count",
    "adaptive_view_layer_selector.routing_last_switch_at_epoch",
}

# These legacy entries do not participate in the paper's spectral-only path.
LEGACY_UNUSED_STATE = {
    "cfot.view_vectors",
    "cfot.view_running_means",
    "cfot.view_running_mean_initialized",
    "cfot.cell_prototypes",
    "cfot.cell_counts",
    "adaptive_view_layer_selector.routing_previous_index",
    "adaptive_view_layer_selector.routing_switch_count",
    "adaptive_view_layer_selector.routing_last_switch_at_epoch",
}


def load_checkpoint(model, path):
    payload = torch.load(path, map_location="cpu")
    state = payload.get("model", payload)
    state = {key.removeprefix("module."): value for key, value in state.items()}
    state = {
        key: value for key, value in state.items() if key not in LEGACY_UNUSED_STATE
    }
    incompatible = model.load_state_dict(state, strict=False)
    missing = set(incompatible.missing_keys) - OPTIONAL_TRAINING_BUFFERS
    if missing or incompatible.unexpected_keys:
        raise RuntimeError(
            f"Checkpoint mismatch: missing={sorted(missing)}, "
            f"unexpected={incompatible.unexpected_keys}"
        )
    return incompatible
