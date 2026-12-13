"""We calculate prospective single-endpoint operating characteristics from assumed rates."""
import math
import torch


@torch.inference_mode()
def sample_plan():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for the prospective sample plan")
    n = 2000
    count = torch.arange(n + 1, device="cuda", dtype=torch.float64)
    log_choose = torch.lgamma(count.new_tensor(n + 1.0)) - torch.lgamma(count + 1) - torch.lgamma(n - count + 1)

    def cdf(p):
        log_prob = log_choose + count * math.log(p) + (n - count) * math.log1p(-p)
        return torch.logcumsumexp(log_prob, dim=0).exp()

    rows = []
    for phase, roles in (("calibration", 7), ("test", 3)):
        tail = .025 / (2 * roles * 6 * 5)
        for label, limit, alternatives in (("error", .01, (.0005, .001, .002, .005, .01)),
                                            ("miss_or_wrong", .10, (.025, .05, .075, .09, .10))):
            eligible = torch.where(cdf(limit) <= tail)[0]
            maximum = int(eligible[-1]) if eligible.numel() else -1
            rows.append(dict(phase=phase, roles=roles, n=n, metric=label, tail=tail,
                             max_events=maximum, minimum_exact=n-maximum if label=="miss_or_wrong" else None,
                             minimum_zero_error_n=math.ceil(math.log(tail) / math.log1p(-limit)),
                             probability_of_passing_single_endpoint={
                                 str(p):float(cdf(p)[maximum]) if maximum >= 0 else 0.0 for p in alternatives}))
    return {"calibration_n_per_stratum":n, "test_n_per_stratum":n, "development_n_per_stratum":32,
            "interpretation":"Prospective binomial single-endpoint probabilities. Shared sources induce dependence; these values must not be multiplied to estimate joint power.",
            "cells":rows}
