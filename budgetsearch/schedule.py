"""A morning of meetings. Slot 0 starts at 09:00, slot 16 at 13:00."""
from itertools import combinations
from random import Random

from .model import Meeting, Plan, Request

ROOMS = {"Oak": 2, "Pine": 4, "Elm": 6}
REQUESTS = {
    "Design": Request(frozenset("ABCD"), 3, 2, 3),
    "Review": Request(frozenset("BE"), 2, 5, 4),
    "Demo": Request(frozenset("ACDEF"), 3, 8, 2),
    "Intake": Request(frozenset("FG"), 2, 3, 2),
    "Sync": Request(frozenset("CGH"), 2, 10, 1),
}
INITIAL = (
    Meeting("Design", "Pine", 0, 3),
    Meeting("Review", "Oak", 3, 2),
    Meeting("Demo", "Elm", 6, 3),
    Meeting("Intake", "Oak", 0, 2),
    Meeting("Sync", "Pine", 12, 2),
)


def validate(plan: Plan) -> float | None:
    """Return None for infeasible assignments and a raw score otherwise."""
    if len(plan) != len(REQUESTS) or {m.id for m in plan} != REQUESTS.keys():
        return None
    score = 100
    for meeting in plan:
        request = REQUESTS[meeting.id]
        if (type(meeting.start) is not int or type(meeting.duration) is not int
                or meeting.duration != request.duration
                or meeting.start < 0 or meeting.start + meeting.duration > 16
                or ROOMS.get(meeting.room, 0) < len(request.participants)):
            return None
        score -= request.weight * abs(meeting.start - request.preferred)

    for a, b in combinations(plan, 2):
        if a.start + a.duration <= b.start or b.start + b.duration <= a.start:
            continue
        if a.room == b.room or REQUESTS[a.id].participants & REQUESTS[b.id].participants:
            return None
    return score


def refine(plan: Plan, rng: Random) -> Plan:
    """Propose one edit, leaving all feasibility checks to the validator."""
    entries = list(plan)
    i = rng.randrange(len(entries))
    a = entries[i]
    action = rng.choice(("shift", "room", "swap"))
    if action == "shift":
        entries[i] = a._replace(start=a.start + rng.choice((-1, 1)))
    elif action == "room":
        room = rng.choice([r for r in ROOMS if r != a.room])
        entries[i] = a._replace(room=room)
    else:
        options = [j for j, b in enumerate(entries) if b.start != a.start]
        if not options:
            entries[i] = a._replace(start=a.start + 1)
        else:
            j = rng.choice(options)
            b = entries[j]
            entries[i], entries[j] = a._replace(start=b.start), b._replace(start=a.start)
    return tuple(entries)


def clock(slot: int) -> str:
    hour, minute = divmod(9 * 60 + slot * 15, 60)
    return f"{hour:02}:{minute:02}"
