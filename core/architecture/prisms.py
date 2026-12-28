"""Side contact of convex members extruded along Z, in Y-up metres."""
from itertools import pairwise
from math import hypot

from .grammar import Bounds, TOL


def convex_outline(points):
    """Counterclockwise boundary, discarding points inside a straight edge."""
    def chain(seq):
        out = []
        for x, y in seq:
            while len(out) >= 2:
                (a, b), (c, d) = out[-2:]
                if (c-a)*(y-b) > (d-b)*(x-a):
                    break
                out.pop()
            out.append((x, y))
        return out[:-1]

    ordered = sorted(set(points))
    return chain(ordered) + chain(reversed(ordered))


def prism_section(member):
    """XY boundary of a box or straight convex mesh with matching end rings.

    Not a hull approximation for arbitrary solids: reject extra vertices,
    missing corners and sloped end cuts. Assumes closed, valid members.
    """
    if member.block_type == 'CUBE':
        box = Bounds.of(member)
        x, y, _ = box.low
        u, v, _ = box.high
        return [(x, y), (u, y), (u, v), (x, v)]
    if member.block_type != 'MESH':
        return []
    vertices = {tuple(v) for v in member.parameters.get('vertices', ())}
    ring = convex_outline((x, y) for x, y, z in vertices)
    if len(ring) < 3 or vertices != {(x, y, z) for x, y in ring for z in (-.5, .5)}:
        return []
    a, b, _ = member.position
    w, h, _ = member.dimensions
    return [(a+x*w, b+y*h) for x, y in ring]


def _edge_gaps(section, other):
    for (x, y), (u, v) in pairwise([*section, section[0]]):
        length = hypot(u-x, v-y)
        dx, dy = (u-x)/length, (v-y)/length
        # Outward normal of this edge is (dy, -dx).
        distances = [(a-x)*dy-(b-y)*dx for a, b in other]
        gap = min(distances)
        width = 0.
        if abs(gap) <= TOL:
            along = [(a-x)*dx+(b-y)*dy for (a, b), d in zip(other, distances) if abs(d) <= TOL]
            width = max(0., min(length, max(along))-max(0., min(along)))
        yield gap, width


def side_contact(a, b, overlap):
    """Return (penetration, face area) for XY sections sharing `overlap` m of Z.

    A separating edge on either polygon rules out penetration. Coincident
    corners alone do not supply a bearing face. Excludes end-cap contacts.
    """
    if overlap <= TOL:
        return 0., 0.
    gap, width = max(max(_edge_gaps(a, b)), max(_edge_gaps(b, a)))
    return max(0., -gap), width*overlap


def closed_sides(section, thickness, neighbours):
    """Is the entire lateral area matched, with no penetrating neighbour?

    For a tessellation of straight prisms with disjoint contact patches.
    Pass (section, Z overlap) pairs, including any intentional openings as
    virtual neighbours. Split joints can thus close one long edge in parts.
    """
    perimeter = sum(hypot(u-x, v-y) for (x, y), (u, v) in pairwise([*section, section[0]]))
    covered = 0.
    for other, overlap in neighbours:
        depth, area = side_contact(section, other, overlap)
        if depth > TOL:
            return False
        covered += area
    return abs(perimeter-covered/thickness) <= TOL
