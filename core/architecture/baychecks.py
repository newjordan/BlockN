"""Inspect built bays, without trusting the architect's layout or regenerating it."""
from collections import defaultdict
from itertools import pairwise

from .baywork import ORDERS
from .grammar import Bearing, Bounds, TOL


STACK = {f"bay.{role}" for role in ("plinth", "pedestal", "table", "base", "shaft", "neck", "capital", "impost")}


def _profile(p):
    """World XY vertices of an extruded stone, including the ends of its radial joints."""
    return [(p.position[0] + x * p.dimensions[0], p.position[1] + y * p.dimensions[1])
            for x, y, z in p.parameters.get("vertices", ()) if z > 0]


def _joint(a, b):
    # Adjacent wedges share a whole cut edge, not just a touching envelope.
    def near(p, q):
        return abs(p[0] - q[0]) < TOL and abs(p[1] - q[1]) < TOL

    # The two front faces have opposite winding along a shared edge.
    return any(near(p, v) and near(q, u) for p, q in pairwise(a + a[:1]) for u, v in pairwise(b + b[:1]))


def _seated(foot, block, seat):
    bed = [x for x, y in foot if abs(y - seat.high[1]) < TOL]
    return (len(bed) >= 2 and min(bed) >= seat.low[0] - TOL and max(bed) <= seat.high[0] + TOL
            and max(bed) - min(bed) > TOL and seat.overlap(block, 2) >= .9 * block.span(2))


def _continuous_bed(members, boxes):
    # The bed beneath the cornice must be carried across the entire frontage.
    # Intersect the actual top edges, not the wide bounding boxes of the haunches.
    bed = [boxes[p.id] for p in members.values() if p.role == "bay.bed"]
    if not bed:
        return False
    level = min(b.low[1] for b in bed)
    start, end = min(b.low[0] for b in bed), max(b.high[0] for b in bed)
    edges = []
    for p in members.values():
        if p.role == "bay.spandrel" and boxes[p.id].low[2] < 0 < boxes[p.id].high[2]:
            top = [x for x, y in _profile(p) if abs(y - level) <= TOL]
            if len(top) >= 2:
                edges.append((min(top), max(top)))
    cursor = start
    for x0, x1 in sorted(edges):
        if abs(x0 - cursor) > TOL:
            return False
        cursor = x1
    return abs(cursor - end) < TOL


def bay_checks(document):
    from .quality import _check, _envelope_connectivity_checks
    req = document.request
    variant = req.parameters.get("variant") if req.variant == "auto" else req.variant
    order = ORDERS.get(str(variant).strip().lower())
    if not order:
        return []
    members = {p.id: p for p in document.placements}
    boxes = {key: Bounds.of(p) for key, p in members.items()}
    stacks, spans = defaultdict(list), defaultdict(list)
    for p in document.placements:
        if p.role in STACK:
            stacks[p.parameters.get("host_id")].append(p)
        if p.role in ("bay.lintel", "bay.keystone", "bay.voussoir"):
            spans[p.parameters.get("host_id")].append(p)
    seats = sorted((p for p in members.values() if p.role == "bay.impost"), key=lambda p: p.position[0])
    count = len(seats) - 1
    explicit = req.bays if req.bays is not None else req.parameters.get("bays")
    if isinstance(explicit, str) and explicit.strip().isdigit():
        explicit = int(explicit)
    complete = count > 0 and len(stacks) == count + 1 and (explicit is None or explicit == count)
    bad_stacks, bad_heads, blocked = set(), set(), set()
    for stack in stacks.values():
        stack.sort(key=lambda p: p.position[1])
        base = stack[0]
        if (base.role != "bay.plinth" or abs(boxes[base.id].low[1]) > TOL or stack[-1].role != "bay.impost"
                or not {"bay.shaft", "bay.capital"} <= {p.role for p in stack}):
            bad_stacks.add(base.id)
        for a, b in pairwise(stack):
            if (not Bearing(b.id, a.id).holds(members)
                    or any(abs(b.position[axis] - base.position[axis]) > TOL for axis in (0, 2))):
                bad_stacks.update((a.id, b.id))

    default = "mixed" if req.product == "facade" else "arch"
    mode = req.openings if req.openings != "auto" else str(req.parameters.get("openings", default)).strip().lower()
    player = req.player_profile()
    clearance = player.clearances() if player else None
    for i, (a, b) in enumerate(pairwise(seats)):
        left, right = boxes[a.id], boxes[b.id]
        if abs(left.high[1] - right.high[1]) > TOL:
            bad_stacks.update((a.id, b.id))
        x0, x1, spring = left.high[0], right.low[0], left.high[1]
        window = mode == "window" or (mode == "mixed" and abs(2 * i + 1 - count) > 1)
        floor = 0.
        if window:
            floor = max((boxes[p.id].high[1] for p in members.values()
                         if p.role == "bay.sill" and x0 < p.position[0] < x1), default=0.)
            if floor <= 0 or spring - floor < 1.05 - TOL:
                blocked.update((a.id, b.id))
        elif spring < max(2.1, clearance.door_height if clearance else 0.) - TOL:
            blocked.update((a.id, b.id))
        if x1 - x0 < max(1.05, clearance.door_width if clearance and not window else 0.) - TOL:
            blocked.update((a.id, b.id))
        void = Bounds((x0, floor, left.low[2]), (x1, spring, left.high[2]))
        blocked.update(key for key, box in boxes.items() if void.intersects(box))

        stones = spans.get(f"{req.product}.000.span.{i:03d}", [])
        if not order.rings:
            if (len(stones) != 1 or stones[0].role != "bay.lintel" or any(
                    not Bearing(stones[0].id, p.id, minimum_fraction=.14).holds(members) for p in (a, b))):
                bad_heads.update((a.id, b.id))
            continue
        for j in range(order.rings):
            ring = sorted((p for p in stones if p.parameters.get("course") == j),
                          key=lambda p: p.parameters.get("stone_index", -1))
            mid = len(ring) // 2
            if (len(ring) < 3 or len(ring) % 2 == 0 or ring[mid].role != "bay.keystone"
                    or sum(p.role == "bay.keystone" for p in ring) != 1):
                bad_heads.update((a.id, b.id))
                continue
            profiles = [_profile(p) for p in ring]
            for p, edge, seat in ((ring[0], profiles[0], left), (ring[-1], profiles[-1], right)):
                if not _seated(edge, boxes[p.id], seat):
                    bad_heads.add(p.id)
            for k, (u, v) in enumerate(pairwise(profiles)):
                p, q = ring[k:k + 2]
                if not _joint(u, v) or abs(p.position[2] - q.position[2]) > TOL:
                    bad_heads.update((p.id, q.id))

    return [*_envelope_connectivity_checks(document, "craft.bays"),
            _check("craft.bays.cornice", _continuous_bed(members, boxes), "Spandrels meet beneath the cornice.",
                   "The cornice lacks a continuous bearing across the frontage."),
            _check("craft.bays.supports", complete and not bad_stacks, "Supports stack to a common spring line.",
                   "A support is missing, displaced or not seated.", primitive_ids=bad_stacks),
            _check("craft.bays.heads", len(spans) == count and not bad_heads,
                   "Every head closes between its two imposts.", "Missing key, open joint or unseated head.",
                   primitive_ids=bad_heads),
            _check("craft.bays.openings", count > 0 and not blocked, "Every opening is clear to its spring.",
                   "An opening is missing, obstructed or too small.", primitive_ids=blocked)]
