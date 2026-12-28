"""Which experiments belong to one piece of work: those that read one another, then those that share its name."""

import os
import re
from collections import Counter, defaultdict

HASH = re.compile(r"-[0-9a-f]{8}$")
SHARED_WORDS = 2   # experiments that read nothing are only grouped by at least this much of their names


def words(experiment: str) -> list[str]:
    return HASH.sub("", experiment).split("-")


def shared(names: list[list[str]]) -> list[str]:
    return list(os.path.commonprefix(names))


def title(members: list[str]) -> str:
    """The words all names start with; when there are none, those of the members with the commonest first word."""
    names = [words(member) for member in members]
    if not shared(names):
        [(first, _)] = Counter(name[0] for name in names).most_common(1)
        names = [name for name in names if name[0] == first]
    return "-".join(shared(names))


def groups(sources: dict[str, tuple[str, ...]]) -> dict[str, str]:
    """The group of each experiment, given the experiments each one reads."""
    linked: dict[str, set[str]] = {name: {name} for name in sources}
    for name, read in sources.items():
        for other in read:
            if other in linked and linked[other] is not linked[name]:
                linked[name] |= linked[other]
                for member in linked[other]:
                    linked[member] = linked[name]
    connected = {min(members): sorted(members) for members in linked.values() if len(members) > 1}
    found = {member: title(members) for members in connected.values() for member in members}

    titles, alone = sorted(set(found.values()), key=len, reverse=True), defaultdict(list)
    for name in sorted(sources.keys() - found.keys()):
        near = next((each for each in titles if words(name)[:len(each.split("-"))] == each.split("-")), None)
        if near is not None:
            found[name] = near
        else:
            alone[tuple(words(name)[:SHARED_WORDS])].append(name)
    return found | {member: title(members) for members in alone.values() for member in members}
