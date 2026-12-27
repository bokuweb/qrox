"""Replay greedy MTP cutoffs on all positions of a single target completion."""


def survey(lines, prompt, tokens):
    # Reserve a final target token after the last speculative token.
    rows = [[] for _ in range(len(tokens) - 2)]
    for line in lines:
        if not line.startswith("QROX_MTP_CAND "):
            continue
        _, seq, pos, depth, token, prob, second = line.split()
        i, d, p = int(pos) - prompt, int(depth), float(prob)
        if (seq != '0' or not 0 <= i < len(rows) or d != len(rows[i]) + 1
                or d > min(4, len(rows) - i) or not 0 <= float(second) <= p <= 1):
            raise ValueError("invalid survey position or probability")
        rows[i].append((p, int(token) == tokens[i + d]))
    if not rows or any(len(row) != min(4, len(rows)-i) for i, row in enumerate(rows)):
        raise ValueError("incomplete survey, use a fixed-length mtp4 completion")
    return rows


def replay(rows, first, later, prefix):
    i = offered = attempts = rounds = 0
    widths = [0] * 5
    while i <= len(rows):
        rounds += 1
        if i == len(rows):
            widths[0] += 1
            break
        before = offered
        hits = 0
        confidence = 1.
        for depth, (p, match) in enumerate(rows[i]):
            attempts += 1
            if p < first or (depth and p < later):
                break
            offered += 1
            if hits == depth and match:
                hits += 1
            confidence *= p
            if confidence < prefix:
                break
        widths[offered - before] += 1
        i += 1 + hits
    return dict(widths=widths, rounds=rounds, verified_rows=rounds+offered, attempts=attempts,
                accepted=len(rows)+1-rounds, dropped=attempts-offered)


def ideal_rounds(rows):
    """Fewest target calls if an oracle always knows where each draft goes wrong."""
    best = [0] * (len(rows) + 2)
    best[-2] = 1
    for i in reversed(range(len(rows))):
        hits = 0
        for _, match in rows[i]:
            if not match:
                break
            hits += 1
        best[i] = 1 + min(best[i+1:i+2+hits])
    return best[0]


def summary(lines, prompt, tokens):
    rows = survey(lines, prompt, tokens)
    return dict(ideal_rounds=ideal_rounds(rows), serial_rounds=len(rows)+1,
                policies=[dict(first=first, later=later, prefix=prefix,
                               **replay(rows, first, later, prefix))
                          for first in (.6, .7, .8, .9, .95)
                          for later in (.8, .9, .95, .98, .99)
                          for prefix in (.9, .95, .98, .99) if later >= first])
