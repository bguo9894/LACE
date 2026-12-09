"""Read-only endpoint identity checks for the prespecified 80-epoch camera-ready protocol."""

PROTOCOL_ID = "aaai_camera_ready80_v1"
PRIMARY_EPOCH = 80


def is_primary_checkpoint(config, original, progress):
    a = config["safe_training"]
    b = original["safe_training"]
    if a.get("experiment_protocol") != b.get("experiment_protocol"):
        raise ValueError("Evaluation protocol differs from training checkpoint")
    protocol = b.get("experiment_protocol", {})
    if protocol.get("id") != PROTOCOL_ID or protocol.get("primary_checkpoint_epoch") != PRIMARY_EPOCH:
        raise ValueError(f"Expected the frozen {PROTOCOL_ID}/epoch{PRIMARY_EPOCH} protocol")
    if config["trainer"]["epochs"] != PRIMARY_EPOCH or original["trainer"]["epochs"] != PRIMARY_EPOCH:
        raise ValueError(f"Training budget must be {PRIMARY_EPOCH} epochs")
    return (
        b.get("role") == "formal"
        and progress.get("completed_epochs") == PRIMARY_EPOCH
        and progress.get("epoch") == PRIMARY_EPOCH + 1
        and progress.get("next_batch") == 0
    )
