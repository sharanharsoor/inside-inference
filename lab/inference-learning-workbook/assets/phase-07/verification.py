"""Greedy n-gram speculation plus an exact, one-position sampling exercise."""
from fractions import Fraction


def propose(prefix, limit, min_width=2, max_width=5):
    """Use an earlier continuation of the longest recent matching suffix."""
    if limit < 1:
        return []
    for width in range(min(len(prefix) - 1, max_width), min_width - 1, -1):
        suffix = prefix[-width:]
        for start in range(len(prefix) - width - 1, -1, -1):
            if prefix[start:start + width] == suffix:
                return prefix[start + width:start + width + limit]
    return []


def verify_greedy(draft, target):
    """The final target position predicts the bonus after an accepted draft."""
    if len(target) != len(draft) + 1:
        raise ValueError("Need one target prediction per proposal plus one.")
    for i, proposed in enumerate(draft):
        if proposed != target[i]:
            return draft[:i] + [target[i]], i, "correction"
    return draft + [target[-1]], len(draft), "bonus" if draft else "ordinary"


def decode(prompt, forward, eos, budget=16, max_draft=4):
    """One function call to forward scores the full candidate prefix each turn."""
    if not prompt or budget <= 0 or max_draft < 0:
        raise ValueError("Check prompt, budget and draft count.")
    emitted, trace = [], []
    while len(emitted) < budget:
        prefix = prompt + emitted
        # Reserve space for either a correction or the bonus.
        limit = min(max_draft, budget - len(emitted) - 1)
        proposal = propose(prefix, limit)
        if eos in proposal:
            proposal = proposal[:proposal.index(eos)]
        predicted = forward(prefix, proposal)
        accepted, matched, result = verify_greedy(proposal, predicted)
        emitted.extend(accepted)
        trace.append({
            "input_positions": len(prefix) + len(proposal),
            "proposal": proposal, "target_greedy": predicted, "matched": matched,
            "discarded": len(proposal) - matched, "action": result, "committed": accepted,
        })
        if emitted[-1] == eos:
            break
    return {
        "ids": emitted, "calls": len(trace), "trace": trace,
        "stop": "eos" if emitted[-1] == eos else "budget",
        "positions_processed": sum(t["input_positions"] for t in trace),
        "proposed": sum(len(t["proposal"]) for t in trace),
        "accepted": sum(t["matched"] for t in trace),
    }


def probability_check():
    """Exhaustively account for a three-token distribution using rational numbers."""
    p = [Fraction(i, 10) for i in (5, 3, 2)]  # target
    q = [Fraction(i, 10) for i in (2, 7, 1)]  # draft
    conditional_accept = [min(1, a / b) for a, b in zip(p, q)]
    kept = [a * b for a, b in zip(q, conditional_accept)]
    rejection = 1 - sum(kept)
    residual = [max(a - b, 0) / rejection for a, b in zip(p, q)]
    recovered = [a + rejection * b for a, b in zip(kept, residual)]
    if recovered != p:
        raise ArithmeticError("The reconstructed distribution differs.")
    return {key: [str(x) for x in values] for key, values in {
        "target": p, "draft": q, "accept_given_proposal": conditional_accept,
        "accepted_mass": kept, "rejected_mass": [rejection],
        "correction_distribution": residual, "recovered": recovered,
    }.items()}


if __name__ == "__main__":
    import json
    print(json.dumps(probability_check(), indent=2))
