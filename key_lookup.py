"""Opt-in retrieval for independent single-line records keyed by the first field."""
import re

# Keep compound IDs together so that 'A-12' never selects 'A-1' or '12'.
ID = re.compile(r"[\w.-]+")


def _lookup(prompt, start, stop):
    """Return prefix, matching row and suffix for a unique key, or None."""
    if not start or not stop or prompt.count(start) != 1 or prompt.count(stop) != 1:
        return None
    prefix, _, rest = prompt.partition(start)
    body, sep, suffix = rest.partition(stop)
    if not sep:
        return None
    records = {}
    for line in body.splitlines():
        fields = line.split(None, 1)
        if len(fields) != 2 or not ID.fullmatch(fields[0]) or fields[0] in records:
            return None
        records[fields[0]] = line
    matches = records.keys() & set(ID.findall(prefix))
    if len(matches) != 1:
        return None
    return prefix + start, records[matches.pop()], sep + suffix


def lookup(prompt, start, stop):
    result = _lookup(prompt, start, stop)
    return "".join(result) if result else prompt


def draft_record(prompt, bounds, schema):
    """Extract a tentative response from one keyed line. Never change the prompt."""
    from string import Template
    if not bounds:
        return ""
    selected = _lookup(prompt, **bounds)
    if not selected:
        return ""
    line = selected[1]
    match = re.fullmatch(schema["record"], line)
    if not match:
        return ""
    return Template(schema["response"]).substitute(match.groupdict())
