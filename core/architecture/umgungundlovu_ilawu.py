"""uMgungundlovu, eMakhosini · a Zulu royal enclosure study. Metres, Y up.

* KwaZulu-Natal Amafa and Research Institute, Mgungundlovu Multimedia
  Centre: Dingane's capital, occupied 1829–38.
  https://amafainstitute.org.za/interpretive-centres-museum/
* Layout prompts only: https://en.wikipedia.org/wiki/UMgungundlovu
  (Encampment and Royal enclosure; secondary account, sparsely sourced).
  Oval double fence, split entry, cattle space, screened royal end; take
  the reported ~10 m floor, three of the possible entrances and 22
  bead-covered supports as design constraints, NOT excavation data.
* Rebuilt grass houses, not period fabric: Herboude iQhugwane and
  Herboude iNdlunkulu en iLawu, https://commons.wikimedia.org/wiki/Category:UMgungundlovu

Drastically compressed cast and distances on a level field. The radial
saplings, alternately threaded withes, prop forks, bead patterns, grass
packing, crawl hoods and all dimensions of the carpentry are proposals.
A switch is continuous packed stock: no splice, strain or strength model.
"""
from dataclasses import dataclass
from itertools import combinations
from math import cos, pi, sin, tan

import numpy as np
import trimesh

from core.architectural_geometry import extrude_profile
from .canandaigua_elm import roundwood, shell
from .kigumi import block
from .woolhall import cut_stock


@dataclass(frozen=True)
class Dome:
    radius: float
    count: int                  # meridians, always even
    steps: int                  # tangent planes to the quarter circle
    open_rows: int              # courses broken by door openings
    doors: tuple
    splits: int                 # sheaves abreast on one meridian

    @property
    def pitch(self):
        return 2*pi/self.count

    @property
    def rise(self):
        return pi/(2*self.steps)


ILAWU = Dome(5., 36, 10, 2, (0, 12, 24), 8)
HOUSE = Dome(2.56, 18, 8, 3, (0,), 4)
D = .030                       # half sapling depth
FLAT = .026                    # half bearing width
WIDTH = .034                   # half width including chamfers
EDGE = .042                    # end of the straight at each crossing
BAND = .025                    # half width of the switch
THICK = .016
LAP = .104                     # meridional cover, measured along the slope
GRASS = ('honey', 'oat', 'straw', 'tawny', 'dry')


def spin(angle):
    """Row vectors. Zero faces +Z, the divided gate end of the court."""
    c, s = cos(angle), sin(angle)
    return np.array([[c, 0., -s], [0., 1., 0.], [s, 0., c]])


def stock(mesh, angle=0., offset=(0., 0., 0.)):
    return trimesh.Trimesh(mesh.vertices @ spin(angle)+offset, mesh.faces, process=False)


def rib(h):
    """Unbroken bent octagon; the high mitre lands on the crown plug."""
    x = np.array([-FLAT, FLAT, WIDTH, WIDTH, FLAT, -FLAT, -WIDTH, -WIDTH])
    r = h.radius+np.array([D, D, .019, -.019, -D, -D, -.019, .019])
    rings = [np.column_stack([x, x*0-.36, r])]
    for j in range(h.steps):
        a = (j+.5)*h.rise
        rings.append(np.column_stack([x, r*sin(a)/cos(h.rise/2), r*cos(a)/cos(h.rise/2)]))
    return shell(rings)


def switch(h, j, *, flip=(), thickness=THICK):
    """Weave across entire lands before changing side in the free bay.

    Below the heads, stop short of the door bays. Above, the last sector's
    return joins the first on their common radial bisector, without a butt.
    'flip' rethreads selected ribs without altering the width of any land.
    """
    if not 0 <= j < h.steps or not .010 <= thickness <= THICK or h.count%2:
        raise ValueError('switch stock or weave')
    c, s = cos(j*h.rise), sin(j*h.rise)
    p = np.array([-BAND, BAND, BAND, -BAND])+(.162 if j == 0 else 0.)
    depth = h.radius+np.array([-.5, -.5, .5, .5])*thickness

    def section(r, x):
        z = c*r-s*p
        return np.column_stack([x if x is not None else -z*tan(h.pitch/2), c*p+s*r, z])

    rings = []
    for i in range(h.count):
        rotation = spin((i+.5)*h.pitch)
        if j < h.open_rows and i in h.doors:
            if rings:
                yield shell(rings)
                rings = []
        else:
            rings.append(section(depth, None) @ rotation)
        side = 1 if (i+j+(i in flip))%2 == 0 else -1
        face = depth+side*(D+thickness/2)
        for x in (-EDGE, EDGE):
            rings.append(section(face, np.full(4, x)) @ rotation)
    yield shell(rings, closed=j >= h.open_rows)


def shoe(h, j):
    """A packed bundle before narrowing X to its two meridional boundaries.

    The outer butt runs back ON THE PREVIOUS tangent, where the course below
    is thinned. Thus no double solid at the weather lap. The corners at the
    root and the tip remain in the mesh, even under the exterior flare.
    """
    inside = h.radius+D+THICK
    bed, skin = h.radius+.124, h.radius+.202
    t = tan(h.rise/2)

    def arris(k, r, drop=0.):
        if k < 0:
            return .018, r
        c, s = cos(k*h.rise), sin(k*h.rise)
        return s*r+c*(t*r-drop), c*r-s*(t*r-drop)

    profile = [arris(j-1, inside), arris(j, inside)]
    if j+1 < h.steps:
        profile.extend([arris(j, bed), arris(j, bed, LAP), arris(j, skin, LAP)])
    else:
        profile.append(arris(j, skin))
    if j:
        profile.extend([arris(j-1, skin), arris(j-1, skin+.024, LAP),
                        arris(j-1, bed, LAP), arris(j-1, bed)])
    else:
        profile.append(arris(-1, skin+.018))
    m = extrude_profile(profile, 2.)
    m.vertices[:] = m.vertices[:, [2, 0, 1]]
    return m


def thatch(h):
    t = tan(h.pitch/2)
    blanks = [shoe(h, j) for j in range(h.steps)]
    # Keep the last short bundle above the door on its brow. Same upper
    # rebate as a full one, but no projecting butt in the crawl space.
    yz = blanks[h.open_rows-1].vertices[:6, 1:].copy()
    for a, b in ((0, 1), (5, 4)):
        yz[a] += (yz[b]-yz[a])*(.925-yz[a, 0])/(yz[b, 0]-yz[a, 0])
    clipped = extrude_profile(yz, 2.)
    clipped.vertices[:] = clipped.vertices[:, [2, 0, 1]]
    for i in range(h.count):
        rot = spin((i+.5)*h.pitch)
        for k in range(h.splits):
            # One bay open between two adjacent meridians, not a black decal.
            start = h.open_rows if (i+(k >= h.splits//2))%h.count in h.doors else 0
            for j in range(max(start-1, 0), h.steps):
                m = clipped if j < start else blanks[j]
                v = m.vertices.copy()
                v[:, 0] = v[:, 2]*t*((2*k+1+v[:, 0])/h.splits-1.)
                colour = GRASS[(13*i+3*k+2*j+k*j+i*j)%len(GRASS)]
                yield colour, trimesh.Trimesh(v @ rot, m.faces, process=False)


def crown(h):
    t = tan(h.rise/2)
    for role, start, end in [('plug', -D, D+THICK), ('tuft', D+THICK, .202)]:
        heights = [(h.radius+d, (h.radius+d)*t) for d in (start, end)]
        if role == 'tuft':
            heights.extend([(h.radius+.253, (h.radius+.202)*t+.035),
                            (h.radius+.32, (h.radius+.202)*t*.64), (h.radius+.36, .048)])
        yield role, stock(roundwood(0, 0, heights, h.count), h.pitch/2)


# Four of the innermost props and eighteen under the haunches. An index is
# the rib ABOVE a prop. Both circles leave the entrance lines unobstructed.
PROPS = [(i, 5) for i in range(0, 36, 2)]+[(i, 8) for i in range(4, 36, 9)]


def fork(j):
    """Scribe both lips to the sloping, eased underside of a sapling."""
    a = j*ILAWU.rise
    z = (ILAWU.radius-D)*cos(a)+.172*sin(a)
    y = (ILAWU.radius-D-z*cos(a))/sin(a)
    xs = [-.080, -WIDTH, -FLAT, FLAT, WIDTH, .080]
    m = cut_stock(xs, [-.32, y-.28, y, y+.023], [-.080, .080],
                  lambda i, k, _: k < 2 or i in (0, 4))
    x, v, w = m.vertices.T
    high = v >= y
    v[high] += (-w[high]*cos(a)+.011*(abs(x[high]) >= WIDTH))/sin(a)
    w += z
    return m, y, z


def props():
    for i, j in PROPS:
        rot = (i+.5)*ILAWU.pitch
        post, y, z = fork(j)
        yield 'prop', stock(post, rot)
        # Glass represented at the scale of bands on a square core; open
        # sleeves, not blocks embedded in the post.
        heights = np.linspace(.047, y-.31, 38)
        corners = np.array([[-1, 1], [1, 1], [1, -1], [-1, -1]])
        roles = ('night', 'milk', 'lagoon', 'milk', 'night', 'ochre', 'brickred', 'milk', 'night')
        for k, (lo, hi) in enumerate(zip(heights, heights[1:])):
            r = .090 if k%9 in (0, 8) else .087
            sleeve = shell([[(x*q, a, z+w*q) for q, a in
                             ((.08, lo), (r, lo), (r, hi), (.08, hi))] for x, w in corners[::-1]], closed=True)
            yield roles[k%9], stock(sleeve, rot)


# Every bent portal has a small straight run before its nine tangent flats.
MOUTH = .30
SPRING = .49
DEPTHS = (-.285, .094, .474)


def tunnel(r, outer, lo, hi, foot):
    """An open-bottom return swept from left foot up, around and back down."""
    radii = np.array([r, outer, outer, r])
    z = [lo, lo, hi, hi]
    first = np.column_stack([-radii, np.full(4, foot), z])
    rings = [first]
    for j in range(-4, 4):
        a = (j+.5)*pi/8
        rings.append(np.column_stack([radii*sin(a)/cos(pi/16), SPRING+radii*cos(a)/cos(pi/16), z]))
    return shell(rings+[first*[-1, 1, 1]])


def porch():
    for z in DEPTHS:
        yield 'bow', tunnel(MOUTH, .346, z-.037, z+.037, -.18)
    yield 'hood', tunnel(.346, .390, -.327, .56, .006)
    for z in (DEPTHS[0], DEPTHS[-1]):
        yield 'cord', tunnel(.390, .407, z-.019, z+.019, .021)
    # A packed brow over the continuous hood. Fill in behind the curved
    # haunches up to the cut grass. Keep the jamb edges inside the two ribs.
    edge = [(.390*sin((i+.5)*pi/8)/cos(pi/16), SPRING+.390*cos((i+.5)*pi/8)/cos(pi/16))
            for i in range(-4, 4)]
    profile = edge+[(.39, .925), (-.39, .925)]
    yield 'brow', extrude_profile(profile, .57).apply_translation([0, 0, .04])


def hut(h, dressed=True):
    stave = rib(h)
    for i in range(h.count):
        yield 'sapling', stock(stave, (i+.5)*h.pitch)
    for j in range(h.steps):
        for b in switch(h, j):
            yield ('switch' if j >= h.open_rows else 'skirt'), b
    if h is ILAWU:
        yield from props()
    for i in h.doors:
        for role, m in porch():
            m.vertices[:, 2] += h.radius
            yield role, stock(m, i*h.pitch)
    for role, m in crown(h):
        if dressed or role == 'plug':
            yield role, m
    if dressed:
        yield from thatch(h)


# Measurements on the actual triangles. The GLB writer preserves face
# order. Decode quadrangular sweeps without relying on vertex IDs, model
# transforms or regenerated reference meshes.
def _sections(t, width, closed=False):
    count = len(t) if closed else len(t)-2*(width-2)
    sides = t[:count].reshape(-1, width, 2, 3, 3)
    lower = sides[:, :, 0, 0]
    upper = sides[:, :, 1, 2]
    if not np.array_equal(upper[:-1], lower[1:]) or (
            closed and not np.array_equal(upper[-1], lower[0])):
        raise ValueError('broken sweep')
    return lower if closed else np.concatenate([lower, upper[-1:]])


def _dot(a, b):
    return (a*b).sum(axis=-1)


def _unit(v):
    return v/np.linalg.norm(v, axis=-1, keepdims=True)


def crossing(ribs, courses):
    """Seat error, covered area, smallest edge reserve and threading sign.

    Pick the nearer face on each member, not the side prescribed by the
    design. Measure both edges of the land, the belt's full width and the
    two free overhangs. Area assumes the full land is covered (reserve>=0).
    """
    rods = np.array([_sections(t, 8) for t in ribs])
    ties = np.array([_sections(t, 4, True) for t in courses])
    top = rods[:, -len(ties)-1:].swapaxes(0, 1)
    outer = np.stack([top[:-1, :, :2], top[1:, :, :2]], axis=2)
    inner = np.stack([top[:-1, :, 5:3:-1], top[1:, :, 5:3:-1]], axis=2)
    belt = ties.reshape(len(courses), len(ribs), 3, 4, 3)[:, :, 1:]
    n = _unit((outer-inner).mean(axis=(2, 3)))
    offset = belt.mean(axis=(2, 3))-(outer+inner).mean(axis=(2, 3))/2
    side = _dot(offset, n) > 0
    mask = side[:, :, None, None, None]
    patch = np.where(mask, outer, inner)
    land = np.where(mask, belt[:, :, :, :2], belt[:, :, :, 3:1:-1])
    along = _unit((patch[:, :, 1]-patch[:, :, 0]).mean(axis=2))
    across = _unit((patch[:, :, :, 1]-patch[:, :, :, 0]).mean(axis=2))
    n = _unit(np.cross(across, along))
    # Check the eight corners, including nonplanar damage to one member.
    def extent(t, axis):
        p = _dot(t, axis[:, :, None, None])
        return p.min(axis=(2, 3)), p.max(axis=(2, 3))

    a, b = extent(patch, n)
    c, d = extent(land, n)
    err = np.maximum(b, d)-np.minimum(a, c)
    x0, x1 = extent(patch, across)
    y0, y1 = extent(land, along)
    # Average the two ends instead of enlarging a slightly skew float32
    # land by the bounding-box effect of a full meridian facet.
    area = (_dot(patch[:, :, :, 1]-patch[:, :, :, 0], across[:, :, None]).mean(axis=2)*
            _dot(land[:, :, :, 1]-land[:, :, :, 0], along[:, :, None]).mean(axis=2))
    reserve = np.minimum.reduce([
        x0-_dot(land[:, :, 0], across[:, :, None]).max(axis=2),
        _dot(land[:, :, 1], across[:, :, None]).min(axis=2)-x1,
        y0-_dot(patch[:, :, 0], along[:, :, None]).max(axis=2),
        _dot(patch[:, :, 1], along[:, :, None]).min(axis=2)-y1])
    return err, area, reserve, np.where(side, 1, -1)


def _det(a, b):
    return a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]


def links(ribs, courses):
    """Integer linking of each switch with each adjacent-rib window.

    Close the two rib centrelines with chords between their feet and
    between their heads. Count signed OVERcrossings in a generic parallel
    projection of the two closed polygons. No inference from fitted faces
    or expected parity. Retry a projection through a vertex; never silently
    round a centreline intersection. Window chords are virtual gauges.
    """
    r = np.array([_sections(t, 8) for t in ribs]).mean(axis=2)
    windows = np.concatenate([r, np.roll(r[:, ::-1], -1, axis=0)], axis=1)
    w = windows.reshape(-1, 3)
    v = np.roll(windows, -1, axis=1).reshape(-1, 3)-w
    result = []
    for t in courses:
        p = _sections(t, 4, True).mean(axis=1)[:, None]
        u = np.roll(p, -1, axis=0)-p
        for dx, dy in ((.366, -.481), (-.29, .725), (.652, .381)):
            def project(a):
                return a[..., :2]-a[..., 2:]*[dx, dy]
            a, b, delta = project(u), project(v), project(w-p)
            det = _det(a, b)
            with np.errstate(divide='ignore', invalid='ignore'):
                tau, lam = _det(delta, b)/det, _det(delta, a)/det
            e = np.minimum.reduce((tau, lam, 1-tau, 1-lam))
            if np.any(abs(e) < 1e-9) or np.isnan(e).any():
                continue
            i, k = np.nonzero(e > 0)
            dz = (p[i, 0, 2]+tau[i, k]*u[i, 0, 2])-(w[k, 2]+lam[i, k]*v[k, 2])
            if np.any(abs(dz) < 1e-8):
                raise ValueError('intersecting centre curves')
            winding = np.zeros(len(r), dtype=int)
            np.add.at(winding, k//windows.shape[1], np.sign(det[i, k]).astype(int)*(dz > 0))
            result.append(winding)
            break
        else:
            raise ValueError('singular projection')
    return np.array(result)


def _bed(t, index):
    # End fans precede the sides on a packed sheaf (extrude_profile).
    count = (len(t)+4)//4
    a, b = t[-2*count:].reshape(count, 2, 3, 3)[index]
    return np.array([a[0], a[1], a[2], b[2]])


def weather(sheaves):
    """Worst corner mismatch, shorter cover and contact trapezoid per lap."""
    lower = np.array([_bed(t, 2) for t in sheaves[:-1]])
    upper = np.array([_bed(t, -2) for t in sheaves[1:]])[:, [1, 0, 3, 2]]
    err = np.linalg.norm(upper-lower, axis=2).max(axis=1)
    # Drop the transverse component introduced by converging side edges.
    transverse = lower[:, 3]-lower[:, 0]
    normal = np.cross(lower[:, 0]-lower[:, 1], transverse)
    direction = _unit(np.cross(transverse, normal))
    cover = np.minimum(_dot(upper[:, 0]-upper[:, 1], direction),
                       _dot(upper[:, 3]-upper[:, 2], direction))
    width = (lower[:, 3]+lower[:, 2]-lower[:, 0]-lower[:, 1])/2
    return err, cover, np.linalg.norm(np.cross(width, direction), axis=1)*cover


def gauge(bows):
    """Largest round plug sliding parallel to local Z, with centre free in XY.

    Intersect every upper lumen half-plane at BOTH edges of each hoop and
    Y>=0. For these convex openings translated straight along Z this is the
    exact common aperture, not a centre ray or the minimum individual bore.
    Solve the inscribed-disc LP by enumerating triples of active constraints.
    """
    sections = np.array([_sections(t, 4)[:, [0, 3], :2] for t in bows])
    edges = np.diff(sections, axis=1)
    normals = _unit(edges[..., ::-1]*[-1, 1])
    rhs = _dot(normals, sections[:, :-1])
    # Parallel lines: keep only the tightest. Retain even small skews.
    walls = np.column_stack([normals.reshape(-1, 2), rhs.ravel()])
    walls = np.vstack([walls, [0., -1., 0.]])
    order = walls[:, 2].argsort()
    _, ix = np.unique(walls[order, :2], axis=0, return_index=True)
    active = walls[order[ix]]
    sets = active[np.array(list(combinations(range(len(active)), 3)))]
    a = np.concatenate([sets[:, :, :2], np.ones((*sets.shape[:2], 1))], axis=2)
    valid = abs(np.linalg.det(a)) > 1e-9
    points = np.linalg.solve(a[valid], sets[valid, :, 2:])[:, :, 0]
    slack = walls[:, 2]-points[:, 2:]-points[:, :2] @ walls[:, :2].T
    points = points[(slack.min(axis=1) >= -1e-9) & (points[:, 2] > 0)]
    if not len(points):
        raise ValueError('blocked aperture')
    return points[points[:, 2].argmax()]


def fork_fit(rib_faces, post_faces, j):
    """In one meridian's frame, test all three bearing facets on BOTH rims.

    Intersect the measured edges of the sloped rib with the front and back
    planes of the post. Return worst mismatch and area on the central flat.
    """
    lower, upper = _sections(rib_faces, 8)[j:j+2, 3:7]
    v = np.unique(post_faces.reshape(-1, 3), axis=0)
    head = v[v[:, 1] > v[:, 1].max()-.24]
    rims = []
    for mask in (head[:, 2] < head[:, 2].mean(), head[:, 2] > head[:, 2].mean()):
        pts = head[mask]
        pts = pts[np.argsort(pts[:, 0])]
        # Between ears: the lower inside corner of each lip, and the flat.
        rims.append([pts[2:4][pts[2:4, 1].argmin()], pts[4], pts[5],
                     pts[6:8][pts[6:8, 1].argmin()]])
    seat = np.array(rims)[:, ::-1]
    frac = (seat[:, :, 2:3]-lower[:, 2:3])/(upper[:, 2:3]-lower[:, 2:3])
    if frac.min() < 0 or frac.max() > 1:
        raise ValueError('fork off facet')
    fit = lower+frac*(upper-lower)
    area = np.linalg.norm(np.cross(seat[0, 2]-seat[0, 1], seat[1, 1]-seat[0, 1]))
    return np.linalg.norm(seat-fit, axis=2).max(), area


def furnishings():
    # Woven floor. Orient the split mats radially short of the front props.
    yield 'floor', roundwood(0, 0, [(-.04, 1.5), (.0, 1.5)], 36)
    for i in range(36):
        a = i*ILAWU.pitch
        # The four inner poles go through breaks in the mat, not the weave.
        inner = 1.86 if i%9 in (4, 5) else 1.5
        panel = block(-1., 1., -.04, 0., inner, 3.43)
        panel.vertices[:, 0] *= panel.vertices[:, 2]*tan(pi/36)
        yield 'floor' if i%2 else 'reedmat', stock(panel, a)
        if i%12 not in (0, 1, 11):
            for k in range(10):
                m = block(-1., 1., 0., .022, 3.88+.088*k, 3.966+.088*k)
                x, _, z = m.vertices.T
                x *= z*tan(pi/36)*.987
                yield 'edge' if k in (1, 8) else 'mat', stock(m, a)
        if i%6 in (2, 4):
            # Open woven containers, packed courses on a solid foot.
            x, z = 2.885*sin(a), 2.885*cos(a)
            r = np.array([.14, .199, .234, .25, .24, .194, .183])
            theta = np.arange(12)*pi/6
            yield 'mat', roundwood(x, z, [(0., .134), (.045, .134)], 12)
            for k, (lo, hi) in enumerate(zip(r, r[1:])):
                y = .045+.067*k
                yield ('edge' if k in (2, 5) else 'rush'), shell([
                    [(x+q*sin(t), b, z+q*cos(t)) for q, b in
                     ((lo-.023, y), (hi-.023, y+.067), (hi, y+.067), (lo, y))]
                    for t in theta], closed=True)


# Radial pairs of wards; leave one house at frame stage for comparison.
def wards():
    for side in (1, -1):
        yield side*9., -1., side*-.59, True
        for rx, rz, degrees in ((16.9, 19.4, range(20, 141, 24)),
                                (23.6, 25.9, (15, 30, 47, 64, 82, 100, 118, 136))):
            for d in degrees:
                a = side*d*pi/180
                yield rx*sin(a), 22+rz*cos(a), a+pi, side*d != 116


def screen(a, b, h=1.98):
    """Full uninterrupted split withes threaded back and forth on square uprights."""
    dx, dz = np.subtract(b, a)
    length = np.hypot(dx, dz)
    turn = np.arctan2(-dz, dx)
    at = [a[0], 0, a[1]]
    stations = np.linspace(.11, length-.11, max(2, round(length/.40)))
    for i, x in enumerate(stations):
        yield 'pale', stock(block(x-.045, x+.045, -.29, h+.014*(i*13%7), -.042, .042), turn, at)
    for j in range(int((h-.11)/.086)):
        rings = []
        for i, x in enumerate(stations):
            s = (-1)**(i+j)
            for off in (-.064, .064):
                rings.append([(x+off, .048+.086*j+y, s*.056+z)
                              for y, z in ((0, -.014), (.08, -.014), (.08, .014), (0, .014))])
        yield ('twig', 'reed', 'osier')[j%3], stock(shell(rings), turn, at)


def oval(rx, rz, start, stop, density, height, close):
    """Pointed stockade or the open cattle rails. Angles from the entrance."""
    angles = np.linspace(start, stop, density+1)*pi/180
    x, z = rx*np.sin(angles), rz*np.cos(angles)+22.
    for k, (px, pz) in enumerate(zip(x, z)):
        big = k in (0, density) or k%10 == 0
        top = height+.03*(k*13%8)+.38*big
        r = (.086 if close else .098) if big else (.062 if close else .067)
        yield ('gate' if big else ('log', 'pale', 'wood')[k%3]), roundwood(
            px, pz, [(-.36, r), (top-.16, r), (top, r*.51)], 6)
    for y in (.36, height-.21):
        run = []
        for a, px, pz in zip(angles, x, z):
            run.append([(px+t*sin(a), y+u, pz+t*cos(a)) for u, t in
                        ((0, .101), (.103, .101), (.103, .158), (0, .158))])
        yield 'rail', shell(run)


def enclosure():
    yield from oval(27.7, 31., 7, 353, 978, 2.02, True)
    for side in (-1, 1):
        # Rear opening to the royal court; two small stocks within the oval.
        for rx, rz, a, b, n in [(11.12, 12., 13, 165, 64), (8., 8.8, 56, 123, 21)]:
            lo, hi = sorted((side*a, side*b))
            yield from oval(rx, rz, lo, hi, n, 1.28, False)
        for a, b in [((2.6, 10.32), (6.02, 7.8)), ((6.02, 7.8), (6.02, -1.85)),
                     ((6.02, -3.58), (6.02, -6.64)), ((6.02, -6.64), (0, -7.55)),
                     ((6.02, 4.37), (8.46, 3.19)), ((10.23, 3.09), (12.63, 2.62)),
                     ((12.63, 2.62), (12.63, -4.83)), ((12.63, -4.83), (6.02, -6.64))]:
            yield from screen((side*a[0], a[1]), (side*b[0], b[1]))
        for z in (34.1, 37.7, 43.3, 46.7, 50., 53.5):
            yield 'gate', roundwood(side*2.66, z, [(-.52, .16), (2.54, .16), (2.87, .083)])
        yield from screen((side*2.66, 50.3), (side*2.66, 53.23))
    yield from screen((0., 46.), (0., 54.15), 1.52)


def members():
    yield from hut(ILAWU)
    yield from furnishings()
    frame = tuple(hut(HOUSE, False))
    complete = tuple(hut(HOUSE))
    for x, z, angle, dressed in wards():
        for role, m in complete if dressed else frame:
            yield role, stock(m, angle, (x, 0, z))
    yield from enclosure()
