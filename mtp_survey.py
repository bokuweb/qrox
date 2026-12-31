"""Replay greedy MTP cutoffs on all positions of a single target completion."""


import math


def survey(lines, prompt, tokens, depth_limit=4):
    # Reserve a final target token after the last speculative token.
    rows = [[] for _ in range(len(tokens) - 2)]
    for line in lines:
        if not line.startswith("QROX_MTP_CAND "):
            continue
        _, seq, pos, depth, token, prob, second = line.split()
        i, d, p = int(pos) - prompt, int(depth), float(prob)
        if (seq != '0' or not 0 <= i < len(rows) or d != len(rows[i]) + 1
                or d > min(depth_limit, len(rows) - i) or not 0 <= float(second) <= p <= 1):
            raise ValueError("invalid survey position or probability")
        rows[i].append((p, int(token) == tokens[i + d]))
    if not rows or any(len(row) != min(depth_limit, len(rows)-i) for i, row in enumerate(rows)):
        raise ValueError("incomplete survey, use a fixed-length MTP completion")
    return rows


def replay(rows, first, later, prefix):
    i = offered = attempts = rounds = 0
    widths = [0] * (1 + max(4, max(map(len, rows))))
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


def gap_policies(rows, candidates, prompt):
    """Approximate a logit gap from the rounded probabilities of two candidates."""
    gaps = [[] for _ in rows]
    for line in candidates:
        if line.startswith("QROX_MTP_CAND "):
            _, _, pos, _, _, first, second = line.split()
            p, q = float(first), float(second)
            gaps[int(pos) - prompt].append(math.log(p / q) if q else math.inf)
    for depth in (2, 3, 5):
        if depth > len(rows[0]):
            continue
        for threshold in (0, 1, 2, 3, 4):
            truncated = []
            for row, margins in zip(rows, gaps):
                stop = next((i + 1 for i, gap in enumerate(margins[:depth])
                             if gap < threshold), depth)
                truncated.append(row[:stop])
            yield dict(depth=depth, min_gap=threshold, **replay(truncated, 0, 0, 0))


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


def branch_bound(ranks, k):
    """Allow one alternative leaf at the first miss. No descendants on that branch."""
    if not 1 <= k <= 4:
        raise ValueError("rank outside recorded range")
    rows = []
    for row in ranks:
        path = []
        for p, rank in row:
            path.append((p, 1 <= rank <= k))
            if rank != 1:
                break
        rows.append(path)
    return ideal_rounds(rows)


def summary(lines, prompt, tokens, depth_limit=4):
    events = [line for line in lines if line.startswith(("QROX_MTP_CAND ", "QROX_MTP_ALT "))]
    rows = survey(events, prompt, tokens, depth_limit)
    alternatives = {}
    for line in events:
        if not line.startswith("QROX_MTP_ALT "):
            continue
        _, seq, pos, depth, *ids = line.split()
        i, d = int(pos)-prompt, int(depth)
        if (seq != "0" or not 0 <= i < len(rows) or not 1 <= d <= len(rows[i])
                or (i,d) in alternatives or len(ids) != 3):
            raise ValueError("invalid alternative")
        alternatives[i,d] = list(map(int, ids))
    if alternatives and len(alternatives) != sum(map(len, rows)):
        raise ValueError("partial alternative trace")
    ranks = []
    for i, row in enumerate(rows):
        ranks.append([])
        for d, (p, hit) in enumerate(row, 1):
            ids = alternatives.get((i,d), [])
            rank = 1 if hit else ids.index(tokens[i+d])+2 if tokens[i+d] in ids else 0
            ranks[-1].append((p, rank))
    top_k = 4 if alternatives else 1
    depths = {d: ideal_rounds([row[:d] for row in rows])
              for d in sorted({1, 2, 4, depth_limit}) if d <= depth_limit}
    return dict(ranks=ranks, gap_policies=list(gap_policies(rows, events, prompt)),
                top_k=top_k, ideal_rounds=depths[depth_limit],
                depth_bounds=depths, serial_rounds=len(rows)+1,
                branch_bounds=[branch_bound(ranks, k) for k in range(1, top_k + 1)],
                policies=[dict(first=first, later=later, prefix=prefix,
                               **replay(rows, first, later, prefix))
                          for first in (.6, .7, .8, .85, .9, .95)
                          for later in (.8, .9, .95, .98, .99)
                          for prefix in (.9, .95, .97, .98, .99) if later >= first])
