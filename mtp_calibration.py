"""Count reachable greedy MTP candidates by confidence, including dropped tokens."""
from collections import Counter


def calibration(lines, prompt_length, tokens):
    counts = Counter()
    verified = None
    valid = False
    last = None
    pending = None
    for line in lines:
        if line.startswith("QROX_MTP_CAND "):
            _, seq, pos, depth, token, prob, second = line.split()
            pos, depth, prob, second = int(pos), int(depth), float(prob), float(second)
            index = pos - prompt_length + depth
            if (seq != "0" or not 0 <= second <= prob <= 1 or pos < prompt_length
                    or not 1 <= index < len(tokens) or pending is not None):
                raise ValueError("invalid single-slot candidate")
            if depth == 1:
                if verified is not None or (last and pos <= last[0]):
                    raise ValueError("nonmonotonic position")
                valid = True
            elif verified is None or last != (pos, depth - 1):
                raise ValueError("missing candidate prefix")
            last = pos, depth
            pending = valid, tokens[index] == int(token)
        elif line.startswith(("QROX_MTP_STEP ", "QROX_MTP_DROP ")):
            kind, seq, step, score = line.split()
            if pending is None or seq != "0" or int(step) != depth or float(score) != prob:
                raise ValueError("missing or mismatched candidate")
            valid, match = pending
            pending = None
            offered = kind.endswith("STEP")
            if offered and depth == 1:
                verified = 0
            if valid:
                band = next(x for x in (0.95, 0.9, 0.8, 0.6, 0.4, 0) if prob >= x)
                key = ("first" if depth == 1 else "later", "offered" if offered else "dropped", band)
                counts[key + ("count",)] += 1
                counts[key + ("matches",)] += match
                if offered and match:
                    verified += 1
                valid = match and offered
        elif line.startswith("QROX_MTP_ACCEPT "):
            _, seq, accepted = line.split()
            if seq != "0" or verified != int(accepted) or pending is not None:
                raise ValueError("inconsistent greedy acceptance")
            verified = None
    if pending is not None or not counts or verified is not None:
        raise ValueError("candidate positions disagree with greedy acceptance")
    return [dict(depth=d, decision=k, lower=b, count=counts[d,k,b,"count"], matches=counts[d,k,b,"matches"])
            for d,k,b in sorted({key[:3] for key in counts})]
