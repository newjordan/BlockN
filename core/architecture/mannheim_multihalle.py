"""Herzogenriedpark · a 1975 Multihalle construction study, metres, Y up.

https://mannheim-multihalle.de/architektur/ describes the two linked shells,
50 cm grid, Canadian hemlock and translucent skin. Not a survey or equilibrium
model. Here the smaller festival court is skinned; the larger concert bowl
is open to show the net. Reduced spans, circular generators, punch schedule,
fasteners, blocking and stage are interpretations. No prestress simulation.
"""
import numpy as np
import trimesh

from .kigumi import block


PITCH = .5
PLY = .055
LAND = .125  # half-length of a flat clamping table on the bent strip
SLOT = .034  # half the straight extension, before the octagonal end cuts
LAYERS = ('soffit', 'weft', 'warp', 'crown')
UP = np.array([0., 1., 0.])
# Half-widths in meshes; a ten-bay half-neck links the two domes.
WIDTH = np.interp(np.arange(151), [0, 28, 60, 85, 104, 129, 150],
                  [7, 35, 35, 10, 29, 29, 8]).astype(int)
MID = max(WIDTH)


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def generator(directions):
    """Equal chords. Bisect at stations, including at changes of curvature."""
    steps = unit(directions)
    points = np.vstack((np.zeros(3), np.cumsum(PITCH*steps, axis=0)))
    return points, unit(np.vstack((steps[0], steps[1:]+steps[:-1], steps[-1])))


class Net:
    """Discrete Chebyshev net: translations preserve BOTH sets of chord lengths."""
    def __init__(self):
        i = np.arange(150)+.5
        a = np.radians(np.interp(i, [0, 42, 75, 94, 119, 150], [66, 0, -49, 45, 0, -66]))
        u, self.u = generator(np.column_stack((np.cos(a), np.sin(a), .16*np.cos(i/16))))
        b = (MID-.5-np.arange(2*MID))/15*PITCH
        v, self.v = generator(np.column_stack((0*b, np.sin(b), np.cos(b))))
        self.p = u[:, None]+v-v[MID]+[0, 3.65, 0]
        self.n = unit(np.cross(self.v, self.u[:, None]))
        self.inside = abs(np.arange(-MID, MID+1)) <= WIDTH[:, None]

    def frames(self, i, j, axis=0):
        """Point then right-handed (travel, common normal, lateral) triad."""
        j = np.asarray(j)+MID
        p, n = self.p[i, j], self.n[i, j]
        t = np.broadcast_to(self.v[j] if axis else self.u[i], n.shape)
        return np.stack((p, t, n, np.cross(t, n)), axis=-2)

    def runs(self, axis):
        # Some longitudinal strips end at the waist and resume on the far dome.
        for k, line in enumerate(self.inside if axis else self.inside.T):
            for a, b in np.flatnonzero(np.diff(np.r_[False, line, False])).reshape(-1, 2):
                r = np.arange(a, b)
                yield (k, r-MID) if axis else (r, k-MID)

    def rim(self):
        i = np.arange(len(WIDTH))
        return np.vstack([self.frames(i, -WIDTH), self.frames(i[-1], np.arange(1-WIDTH[-1], WIDTH[-1])),
                          self.frames(i[::-1], WIDTH[::-1]), self.frames(0, np.arange(WIDTH[0]-1, -WIDTH[0], -1))])


def quads(rows):
    return np.asarray(rows).reshape(-1, 4)[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)


def solid(points, faces):
    return trimesh.Trimesh(points.reshape(-1, 3), faces, process=False)


def ribbon(rings):
    """Four arrises in order: low near, low far, high far, high near."""
    a = np.arange(4*(len(rings)-1)).reshape(-1, 4)
    b = np.roll(a, -1, axis=1)
    bands = np.stack([a, a+4, b+4, b], axis=2)
    bands[:, 2] = np.roll(bands[:, 2], 1, axis=1)
    sides = quads(bands)
    cap = quads([[0, 1, 2, 3]])
    return solid(rings, np.vstack((cap, sides, a.size+cap[:, ::-1])))


def octagon(r, travel=0.):
    a = r*(np.sqrt(2)-1)
    x = np.array([-r, -a, a, r, r, a, -a, -r])
    return np.column_stack((x+np.sign(x)*travel, [-a, -r, -r, -a, a, r, r, a]))


def drift(frames, axis):
    """Register the slotted ply to the round-drilled ply's developed pitch.

    Re-index the drilling jig every six punches. Between resets, charge the
    difference in bent lengths to the slot, splitting the range at its middle.
    The two flat half-tables cancel in the difference of the two lengths.
    """
    p, t, n, _ = frames.transpose(1, 0, 2)

    def lengths(y):
        span = np.diff(p+y*n, axis=0)-LAND*(t[1:]+t[:-1])
        return np.linalg.norm(span, axis=1)

    sign = 1 if axis else -1
    d = np.r_[0., np.cumsum(lengths(-sign*PLY/2)-lengths(sign*1.5*PLY))]
    for a in range(0, len(d), 6):
        group = d[a:a+6]
        group -= (group.min()+group.max())/2
    return d


# Each station has two annuli: rectangular table outside, octagonal punch
# inside. No transverse caps between stations: each run is ONE pierced solid.
_FACE = np.array([(k, (k+1)%4, 4+(2*k+2)%8) for k in range(4)] +
                 [(k, 4+(2*k+s)%8, 4+2*k+s-1) for k in range(4) for s in (1, 2)])
_WALL = quads([[4+k, 4+(k+1)%8, 16+(k+1)%8, 16+k] for k in range(8)] +
              [[0, 12, 13, 1], [2, 14, 15, 3]])
_TABLE = np.vstack((_FACE, 12+_FACE[:, ::-1], _WALL))
# Same diagonal on both bearing faces of the bridge and the shear block.
_BRIDGE = quads([[1, 24, 27, 2], [13, 14, 39, 36], [2, 27, 39, 14], [1, 13, 36, 24]])


def lath(frames, layer, offsets):
    n = len(frames)
    w = PLY/2
    slotted = layer in (0, 3)
    outline = [[-LAND, -w], [LAND, -w], [LAND, w], [-LAND, w]]
    xz = np.vstack((outline, octagon(.007, SLOT if slotted else 0)))
    local = np.empty((n, 2, 12, 3))
    local[:, :, :, 0] = xz[:, 0]
    local[:, :, :, 2] = xz[:, 1]
    local[:, :, :, 1] = np.array([[layer-2], [layer-1]])*PLY
    if slotted:
        local[:, :, 4:, 0] += offsets[:, None, None]
    points = local.reshape(n, 24, 3) @ frames[:, 1:] + frames[:, :1]
    base = 24*np.arange(n)[:, None, None]
    faces = np.vstack(((base+_TABLE).reshape(-1, 3), (base[:-1]+_BRIDGE).reshape(-1, 3),
                       quads([[3, 15, 12, 0]]), 24*(n-1)+quads([[1, 13, 14, 2]])))
    return solid(points, faces)


def strip(frames, axis, phase):
    """Alternating stack: longitudinal, transverse, longitudinal, transverse."""
    offsets = drift(frames, axis)
    bottom = lath(frames, axis, offsets)
    top = lath(frames, axis+2, offsets)
    # Snapshot both beds BEFORE yielding: the instancing exporter recentres
    # yielded stock in place. Keep the matching diagonals even on twisted beds.
    k = np.arange(phase % 4, len(frames)-1, 4)
    ends = 24*k[:, None, None]+np.array([[1, 2], [24, 27]])
    blocks = np.concatenate([bottom.vertices[ends+12], top.vertices[ends[:, :, ::-1]]], axis=2)
    yield LAYERS[axis], bottom
    yield LAYERS[axis+2], top
    for rings in blocks:
        yield 'cleat', ribbon(rings)


def hardware():
    """Forged broad head and shank; independently removable flanged nut."""
    k = np.arange(24)
    j = k+1-8*(k%8 == 7)
    sides = quads(np.column_stack((k, k+8, j+8, j)))
    cap = np.array([[0, i, i+1] for i in range(1, 7)])
    for nut in (False, True):
        low, high = (.110, .130) if nut else (-.126, -.110)
        profile = [(.022, low), (.022, high), (.0055, high), (.0055, low if nut else .138)]
        v = np.array([[(x, y, z) for x, z in octagon(r)] for r, y in profile])
        if nut:
            faces = np.vstack((sides, (sides[:16]+24)%32))
        else:
            faces = np.vstack((cap, sides, cap[:, ::-1]+24))
        yield 'nut' if nut else 'stud', solid(v, faces)


def lattice(net):
    for axis in (0, 1):
        for k, (i, j) in enumerate(net.runs(axis)):
            yield from strip(net.frames(i, j, axis), axis, k)
    i, j = np.nonzero(net.inside)
    f = net.frames(i, j-MID)
    for role, metal in hardware():
        for points in metal.vertices @ f[:, 1:] + f[:, :1]:
            yield role, solid(points, metal.faces.copy())


def section(centres, half, rise):
    return np.stack([centres-half, centres+half, centres+half+rise, centres-half+rise], axis=1)


def braces(net):
    """Two families of diagonal steel tapes. Drop one below the other at Xs."""
    inside = net.inside.copy()
    inside[1:-1] &= inside[:-2] & inside[2:]
    inside[:, 1:-1] &= inside[:, :-2] & inside[:, 2:]
    inside[[0, -1]] = False
    inside[:, [0, -1]] = False
    for sign in (-1, 1):
        for intercept in range(-184, 185, 8):
            i = np.arange(len(WIDTH))
            j = sign*i+intercept
            take = (abs(j) <= MID) & inside[i, (j+MID).clip(0, 2*MID)]
            for a, b in np.flatnonzero(np.diff(np.r_[False, take, False])).reshape(-1, 2):
                if b-a < 2:
                    continue
                r, s = i[a:b], j[a:b]
                p, t, n, _ = net.frames(r, s).transpose(1, 0, 2)
                side = unit(np.cross(t+sign*net.v[s+MID], n))
                lower = .132+.006*((r+s)%8 == 0) if sign == 1 else .132
                yield 'diagonal', ribbon(section(p-n*np.reshape(lower, (-1, 1)), .009*side, .006*n))


def edge(net):
    """Curved three-course glulam. Level 160 mm landings under inclined heads."""
    rim = net.rim()
    bed = rim[:, 0]-.126*rim[:, 2]
    centre = bed-.20*UP
    step = unit((np.roll(centre, -1, axis=0)-centre)*[1, 0, 1])
    along = unit(step+np.roll(step, 1, axis=0))
    across = np.cross(along, UP)
    for k, (_, t, _, w) in enumerate(rim):
        shoe = block(-1, 1, 0, 1, -1, 1)
        x, y, z = shoe.vertices.T[:, :, None]
        shoe.vertices = ((centre[k]+.044*(x*along[k]+z*across[k]))*(1-y) +
                         (bed[k]+.014*(x*t+z*w))*y)
        yield 'shoe', shoe
        if k % 8 == 0:
            top = centre[k]-.48*UP
            post = block(-1, 1, 0, top[1], -1, 1)
            x, y, z = post.vertices.T[:, :, None]
            post.vertices = (top*[1, 0, 1]+y*UP+.07*x*along[k]+(.07+.028*y/top[1])*z*across[k])
            yield 'fork', post
    centres = (centre[:, None]+np.array([-.08, .08])[:, None]*along[:, None]).reshape(-1, 3)
    for d, rise, role in [(.48, .085, 'flange'), (.395, .31, 'web'), (.085, .085, 'flange')]:
        rings = section(centres-d*UP, .12*np.repeat(across, 2, axis=0), rise*UP)
        for a in range(0, len(rings), 16):
            yield role, ribbon(rings[np.arange(a, min(a+16, len(rings))+1) % len(rings)])


def membrane(net):
    """Cloth gores over the eastern dome, leaving the west in erection view."""
    def hem(i, width):
        w = WIDTH[i]
        j = np.arange(MID-w, MID+w+1)
        p, n = net.p[i, j], net.n[i, j]
        edges = np.stack([p+.138*n, p+.146*n], axis=1)
        if w != width:
            # Extra half stations on the shorter edge: retain every bolt tip.
            mids = (edges[1:]+edges[:-1])/2
            edges = np.concatenate([edges[:1], mids[:1], edges[1:-1], mids[-1:], edges[-1:]])
        return edges

    for i in range(85, 150):
        w = max(WIDTH[i:i+2])
        left, right = hem(i, w), hem(i+1, w)
        yield 'linen' if i%6 else 'welt', ribbon(np.stack([right[:, 0], left[:, 0], left[:, 1], right[:, 1]], axis=1))


def concert():
    """Board stage, fluted sound reflector and three fans of bent bench slats."""
    yield 'lawn', block(-4, 67, -.36, 0, -18, 18)
    yield 'floor', block(30, 61, 0, .04, -3, 3)
    yield 'parquet', block(4, 30, 0, .04, -10, 10)
    for x in (5, 6.8, 8.6, 10.4):
        yield 'web', block(x-.09, x+.09, .04, .54, -5, 5)
    for j in range(50):
        z = -5+.2*j
        yield 'maple', block(4.8, 10.6, .54, .60, z, z+.199)
        x = 5.05+.036*z*z
        yield 'flute' if j%4 else 'red', block(x, x+.16, .60, 4.25-.06*z*z, z, z+.17)
    for i in range(4):
        yield 'maple', block(10.6+.32*i, 10.92+.32*i, .04, .60-.14*i, -1.6, 1.6)
    for row in range(12):
        r = 7+1.14*row
        for middle in (-.39, 0, .39):
            angles = np.linspace(middle-.14, middle+.14, 13)
            radii = np.column_stack((np.cos(angles), 0*angles, np.sin(angles)))
            for radial in radii[[1, 6, 11]]:
                leg = block(-.23, .23, .04, .45, -.044, .044)
                leg.vertices = leg.vertices @ [radial, UP, np.cross(radial, UP)]+[7, 0, 0]+r*radial
                yield 'iron', leg
            for d in (-.18, -.06, .06, .18):
                yield 'red' if row%3 else 'ochre', ribbon(section([7, .45, 0]+(r+d)*radii, -.057*radii, .065*UP))


def members():
    net = Net()
    yield from lattice(net)
    yield from braces(net)
    yield from edge(net)
    yield from membrane(net)
    yield from concert()


def slot_limits(tables, studs):
    """Signed remaining pin travel (+/- along grain), from actual metal and cuts.

    Inputs are batches of tables (two faces of 12 points) and corresponding
    studs (four octagons). For a prismatic punch it suffices to test the
    shank at BOTH plane intersections against all eight inward half-spaces.
    Returns two travel limits and the smallest perpendicular clearance, in m.
    A negative clearance means the current pose already fouls a wall.
    """
    t = unit(tables[:, 0, 1]-tables[:, 0, 0])
    n = unit(np.cross(tables[:, 0, 3]-tables[:, 0, 0], t))
    cut = tables[:, :, 4:]
    wall = unit(np.cross(np.roll(cut, -1, axis=2)-cut, n[:, None, None]))
    start = studs[:, None, 2]
    shaft = studs[:, None, 3]-start

    def depth(v):
        return (v*n[:, None, None]).sum(axis=-1, keepdims=True)

    fraction = depth(cut[:, :, :1]-start)/depth(shaft)
    pin = start+fraction*shaft
    offsets = pin[:, :, None]-cut[:, :, :, None]
    gaps = np.einsum('nfijk,nfik->nfij', offsets, wall).min(axis=-1)
    grain = np.einsum('nfik,nk->nfi', wall, t)
    limits = [np.min(np.divide(gaps, s*grain, where=s*grain > 1e-5,
                               out=np.full_like(gaps, np.inf)), axis=(1, 2)) for s in (-1, 1)]
    return np.column_stack([*limits, gaps.min(axis=(1, 2))])


def contact_error(cheeks, beds):
    """Worst corner mismatch between opposed triangles; cyclic starts allowed."""
    opposite = beds[:, ::-1]
    return np.minimum.reduce([np.linalg.norm(cheeks-np.roll(opposite, k, axis=1), axis=2).max(axis=1)
                              for k in range(3)])
