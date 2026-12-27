"""Opt-in retrieval for independent single-line records keyed by the first field."""
import re

# Keep compound IDs together so that 'A-12' never selects 'A-1' or '12'.
ID = re.compile(r"[\w.-]+")


def lookup(prompt, start, stop):
    """Select one unambiguous key mentioned before the records, or preserve the input."""
    if not start or not stop or prompt.count(start) != 1 or prompt.count(stop) != 1:
        return prompt
    prefix, _, rest = prompt.partition(start)
    body, sep, suffix = rest.partition(stop)
    if not sep:
        return prompt
    records = {}
    for line in body.splitlines():
        fields = line.split(None, 1)
        if len(fields) != 2 or not ID.fullmatch(fields[0]) or fields[0] in records:
            return prompt
        records[fields[0]] = line
    matches = records.keys() & set(ID.findall(prefix))
    if len(matches) != 1:
        return prompt
    return prefix + start + records[matches.pop()] + sep + suffix
