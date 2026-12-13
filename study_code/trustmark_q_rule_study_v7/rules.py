"""We compare watermark receiver decisions on the same four observed views.

We compute scores on CUDA using the candidate observations. We encode abstention as
[0, 255, 0, ...], following the reference receiver."""

import torch


# We specify the maximum codeword distance and normalized mismatch mass for direct acceptance.
# We also specify the maximum raw payload distance for corroboration.
OPERATING_POINTS = {
    "joint_strict": (2, 0.022, 17),
    "joint_evidence": (3, 0.035, 20),
    "joint_relaxed": (4, 0.050, 23),
}
PRIMARY_RULE = "joint_evidence"
RULE_NAMES = (
    "official_first", "base_schema", "first_schema_gate", "continue_schema",
    "unique_schema", "hard_only", "evidence_only", "agreement_only",
    "relaxed_evidence_only", *OPERATING_POINTS,
)


@torch.inference_mode()
def apply_rules(views, correction_count, soft_cost, bits):
    """We return the per-image [accepted, schema, payload...] packet for each rule on the device.

    We order views as 0, 90, 180, and 270 degrees. We compute correction_count from
    the first 96 hard bits and the re-encoded candidate. We compute soft_cost from
    mismatching absolute logit mass divided by the total over those positions. We
    preserve all 100 raw hard bits in bits."""
    if views.ndim != 3 or views.shape[1:] != (4, 77) or views.dtype != torch.uint8:
        raise ValueError("Expected N x 4 x 77 byte view records")
    if bits.shape != (*views.shape[:2], 100) or bits.dtype not in (torch.bool, torch.uint8):
        raise ValueError("Expected N x 4 x 100 raw bits")
    if correction_count.shape != views.shape[:2] or soft_cost.shape != views.shape[:2]:
        raise ValueError("Evidence must have one value per view")
    if not views.is_cuda or any(t.device != views.device for t in (correction_count, soft_cost, bits)):
        raise ValueError("All decision evidence must reside on one CUDA device")

    accepted = views[:, :, 0].bool()
    valid = accepted & (views[:, :, 1] == 1)
    payload = views[:, :, 2:63]
    raw_payload = bits[:, :, :61].bool()
    same_payload = (payload[:, :, None] == payload[:, None, :]).all(-1)
    other_orientation = ~torch.eye(4, dtype=torch.bool, device=views.device)[None]
    repeat = (same_payload & other_orientation & valid[:, None, :]).any(-1)
    mismatch = (payload[:, :, None].bool() != raw_payload[:, None, :]).sum(-1)
    nearest = mismatch.masked_fill(~other_orientation, 62).amin(-1)
    rejected = torch.zeros_like(views[:, 0])
    rejected[:, 1] = 255
    image_ix = torch.arange(views.size(0), device=views.device)

    def decide(mask, *, abstain_on_conflict):
        first = mask.to(torch.uint8).argmax(1)
        allow = mask.any(1)
        if abstain_on_conflict:
            identical = same_payload[image_ix, first]
            allow = allow & ~(mask & ~identical).any(1)
        return torch.where(allow[:, None], views[image_ix, first], rejected)

    first = decide(accepted, abstain_on_conflict=False)
    rules = {
        "official_first": first,
        "base_schema": torch.where(valid[:, :1], views[:, 0], rejected),
        "first_schema_gate": torch.where((first[:, 1] == 1)[:, None], first, rejected),
        "continue_schema": decide(valid, abstain_on_conflict=False),
        "unique_schema": decide(valid, abstain_on_conflict=True),
    }
    # We count a duplicate valid payload from another direction as corroboration.
    # We also check the raw payload bits from the other directions.
    moderate = valid & (correction_count <= 5) & (soft_cost <= 0.080)
    for name, (hard_cut, soft_cut, distance_cut) in OPERATING_POINTS.items():
        hard = valid & (correction_count <= hard_cut)
        strong = hard & (soft_cost <= soft_cut)
        corroborated = repeat | (nearest <= distance_cut)
        rules[name] = decide(strong | (moderate & corroborated), abstain_on_conflict=True)
        if name == PRIMARY_RULE:
            rules["hard_only"] = decide(hard, abstain_on_conflict=True)
            rules["evidence_only"] = decide(strong, abstain_on_conflict=True)
            rules["agreement_only"] = decide(valid & corroborated, abstain_on_conflict=True)
            rules["relaxed_evidence_only"] = decide(moderate, abstain_on_conflict=True)
    return {name: rules[name] for name in RULE_NAMES}
