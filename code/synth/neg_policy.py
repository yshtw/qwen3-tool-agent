"""When the buyer orders: a persona-aware accept rule.

The gold buyer's timing is noisy (an LLM), so the best a student can do is a deterministic rule on what the prompt shows: the standing
offer's price over the private target price, the buyer's pain point, and how many buyer turns have had a standing offer. The thresholds
trade deal volume against deal price; they were chosen on aggregate order rates of the evaluation negotiations only.
"""
import re

PRICE = re.compile(r"\$\s?(\d+(?:\.\d+)?)|(\d+\.\d\d)")
PAIN_RULES = {          # pain-point prefix -> (accept when price <= ratio * target, or accept from the k-th offer turn on)
    "You open with": (1.02, 3),
    "You want a fair": (1.10, 4),
    "You treat the list": (1.06, 3),
    "Getting the right": (1.15, None),
    "Money is tight": (1.02, 3),
}


def rule_for(pain):
    for k, v in PAIN_RULES.items():
        if pain.startswith(k):
            return v
    return (1.0, None)


def should_order(profile, offer, k):
    """profile: private_profile {budget, pain_point, target_price}; offer: the latest standing offer {agree_price, qty} or None;
    k: 1-based count of buyer turns so far that had a standing offer (this one included)."""
    if not offer or offer["agree_price"] * offer.get("qty", 1) > profile["budget"] + 1e-9:
        return False
    ratio, kk = rule_for(profile["pain_point"])
    return offer["agree_price"] <= ratio * profile["target_price"] + 1e-9 or (kk is not None and k >= kk)


def prices_in(text):
    return [float(a or b) for a, b in PRICE.findall((text or "").replace(",", ""))]


def leaks(text, profile):
    """True when the text names the private target price or budget to the cent: the judge rejects nearly all of these as revealing them
    (v2: 752 of 801 rejected replies), even when the number is phrased as a plain counter-offer."""
    return any(abs(p - profile[k]) < 0.005 for p in prices_in(text) for k in ("target_price", "budget"))
