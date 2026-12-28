"""Railway platform shelters: paired posts, tied frames and a tiled shed roof."""
import math
import sys

import numpy as np

from .historic import Composer, hull, number
from .schema import ArchitectInfo
from .sonnet import form

ARCHITECT = ArchitectInfo('railway', '1.0.0', 'Railway Platform Canopy Architect')
STYLE = 'railway-platform-timber'
PRODUCT = 'railway-canopy'
VARIANTS = ('low-shed', 'high-shed')
KINDS = {'pad': 'foundation', 'post': 'column', 'tie': 'beam', 'purlin': 'beam',
         'purlin_stand': 'beam', 'rafter': 'beam', 'batten': 'beam', 'tile': 'roof'}
DEFAULT_SUBSTANCE = 'softwood'
PURLIN_WIDTH, PURLIN_MIN_DEPTH = .18, .16
BATTEN_WIDTH, BATTEN_DEPTH = .05, .04
SUBSTANCES = {'pad': 'cast-concrete', 'tile': 'clay-roof-tile'}
SIZE = {'width': (8, 24), 'height': (4, 6), 'depth': (4, 6)}
FORMS = {PRODUCT: form(PRODUCT, 'Open railway shelter with paired timber frames and clay tiles.',
                       (12, 5, 5), VARIANTS, KINDS, lines={}, size=SIZE,
                       controls={'bays': (4, 2, 8)}, max_bay_span=4., tile_module=[.30, .40])}


class Canopy(Composer):
    module = sys.modules[__name__]
    SIZE = (4., 24.)
    TIMBER_KINDS = frozenset({'column', 'beam'})
    PALETTE = {'pad': (146, 147, 145, 255), 'tile': (151, 75, 50, 255),
               'column': (78, 103, 89, 255), 'beam': (99, 119, 103, 255)}

    def compose(self):
        w, h, d = (number(value, key, *SIZE[key]) for value, key in
                   zip((self.w, self.h, self.d), SIZE))
        bays = self.control('bays', 2, 8)
        span = (w - .8) / bays
        if not 1.5 <= span <= 4.:
            raise ValueError('railway-canopy requires bays between 1.5 and 4 metres wide')
        rise = (.85 if self.variant == 'low-shed' else 1.35) * self.vary('rise', .08)
        slope = rise / d
        stations = [-w / 2 + .4 + i * span for i in range(bays + 1)]
        z0, z1 = -d / 2 + .35, d / 2 - .35
        # A continuous sloping top is cut into the purlins. Account for the
        # vertical offset of the underside of the rafters, not their AABB.
        def roof(z):
            return h + slope * (z - d / 2)

        tile_depth, batten_depth, rafter_depth = .03, BATTEN_DEPTH, .16

        def underside(z):
            return roof(z) - (tile_depth + batten_depth + rafter_depth) * math.sqrt(1 + slope**2)

        half_purlin = PURLIN_WIDTH / 2
        bed = underside(z0-half_purlin) - .43

        def tie_top(z):
            return underside(z) - PURLIN_MIN_DEPTH

        for x in stations:
            for z in (z0, z1):
                self.member('pad', x-.3, x+.3, 0, .25, z-.3, z+.3)
                self.member('post', x-.11, x+.11, .25, bed, z-.11, z+.11)
            # A level tie seats flat on both post heads.
            self.member('tie', x-.09, x+.09, bed, bed+.20, z0-.11, z1+.11)
        for z in (z0, 0., z1):
            for x in stations:
                top = tie_top(z-half_purlin)
                self.member('purlin_stand', x-.09, x+.09, bed+.20, top, z-.09, z+.09)
            for a, b in zip([-w/2, *stations[1:-1]], [*stations[1:-1], w/2]):
                self.mesh('purlin', hull([(x, y, zz) for x in (a, b) for zz in (z-half_purlin, z+half_purlin)
                                           for y in (tie_top(z-half_purlin), underside(zz))]))
        self.roof_plane('tile', [(-w/2, roof(-d/2), -d/2), (w/2, roof(-d/2), -d/2),
                                 (w/2, h, d/2), (-w/2, h, d/2)], thickness=tile_depth,
                        course=.30, piece=.40, rafter='rafter', spacing=.6,
                        section=(.08, rafter_depth), underlay_depth=batten_depth)
        # A separate 50 × 40 mm batten under each tile course. Break stock
        # over rafter centers, in groups of at most five rafter intervals.
        normal = np.array((0., 1., -slope)) / math.sqrt(1 + slope**2)
        rows = math.ceil(d * math.sqrt(1 + slope**2) / .30 - 1e-9)
        intervals = math.ceil(w / .6 - 1e-9)
        cuts = [-w/2, *(-w/2 + w*k/intervals for k in range(5, intervals, 5)), w/2]
        half = (BATTEN_WIDTH / 2) / math.sqrt(1 + slope**2)
        host = self.host('batten')
        for j in range(rows):
            center = -d/2 + d*(j + .5)/rows
            for a, b in zip(cuts, cuts[1:]):
                self.mesh('batten', hull([np.array((x, roof(z), z)) - normal * offset
                                          for x in (a, b) for z in (center-half, center+half)
                                          for offset in (tile_depth, tile_depth + batten_depth)]),
                          host_id=host, course=j)
        return self.document({'bays': bays, 'bay_span': span, 'roof_rise': rise})


def build_document(request):
    return Canopy(request).compose()


def random_controls(product, rng):
    bays = rng.randint(3, 6)
    return dict(width=3*bays, height=rng.randint(5, 6), depth=rng.randint(4, 6), bays=bays)


def _bearing_faces(member, upward):
    """World-space triangles facing the seat, including their actual planes."""
    if member.block_type != 'MESH':
        return []
    vertices = np.asarray(member.position) + np.asarray(member.dimensions) * member.parameters['vertices']
    triangles = vertices[np.asarray(member.parameters['faces'])]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    return [(tri, normal / length) for tri, normal, length in zip(triangles, normals, lengths)
            if length > 1e-10 and upward * normal[1] > .8 * length]


def _face_contact(lower, upper):
    a, normal = lower
    b, opposite = upper
    if normal @ opposite > -1 + 1e-8 or np.max(np.abs((b - a[0]) @ normal)) > 1e-5:
        return False
    # Separating axes of the projected triangles: an edge or point alone
    # does not count as a seat. XZ projection is valid for these roof faces.
    a, b = a[:, [0, 2]], b[:, [0, 2]]
    for polygon in (a, b):
        for delta in np.roll(polygon, -1, axis=0) - polygon:
            axis = np.array([-delta[1], delta[0]]) / np.linalg.norm(delta)
            pa, pb = a @ axis, b @ axis
            if min(pa.max(), pb.max()) - max(pa.min(), pb.min()) <= 1e-6:
                return False
    return True


def _covers_width(intervals, lo, hi):
    edge = lo
    for start, end in sorted(intervals):
        if start > edge + 1e-6:
            break
        edge = max(edge, end)
        if edge >= hi - 1e-6:
            return True
    return False


def rule_checks(document, form):
    roles = {role: [p for p in document.placements if p.role == role] for role in KINDS}
    def bearings(member, supports):
        return [p for p in supports if abs(member.position[1] - member.dimensions[1]/2
                                           - p.position[1] - p.dimensions[1]/2) < 1e-5
                and all(abs(p.position[i] - member.position[i]) < (p.dimensions[i] + member.dimensions[i])/2 - .01
                        for i in (0, 2))]
    unsupported = []
    for post in roles['post']:
        pads = bearings(post, roles['pad'])
        if len(pads) != 1 or any(
                abs(post.position[i] - pads[0].position[i]) + post.dimensions[i]/2
                > pads[0].dimensions[i]/2 + 1e-6 for i in (0, 2)):
            unsupported.append(post.id)
    for tie in roles['tie']:
        seats = bearings(tie, roles['post'])
        if len(seats) != 2 or not min(p.position[2] for p in seats) < tie.position[2] < max(p.position[2] for p in seats):
            unsupported.append(tie.id)
    yield ('frame_bearings', not unsupported, 'Each tie bears on two posts, each fully seated on one pad.',
           'A post lacks full seating on one pad or a tie lacks bearing.', unsupported)
    stands = [p.id for p in roles['purlin_stand'] if len(bearings(p, roles['tie'])) != 1]
    for purlin in roles['purlin']:
        # A stand must cover the full transverse width of the purlin,
        # including where two purlin ends share that stand.
        seats = [p for p in bearings(purlin, roles['purlin_stand'])
                 if abs(p.position[2] - purlin.position[2]) + purlin.dimensions[2]/2
                 <= p.dimensions[2]/2 + 1e-6]
        if not any(p.position[0] < purlin.position[0] for p in seats) or not any(
                p.position[0] > purlin.position[0] for p in seats):
            stands.append(purlin.id)
    yield ('purlin_bearings', not stands, 'Each purlin spans between founded stands.',
           'A purlin or stand is missing a bearing.', stands)
    off_size = []
    for p in roles['purlin']:
        if p.block_type != 'MESH':
            off_size.append(p.id)
            continue
        vertices = np.asarray(p.dimensions) * p.parameters['vertices']
        y, z = vertices[:, 1], vertices[:, 2]
        # The top is bevelled: stock depth is specified at the low edge.
        low_edge = y[np.abs(z - z.min()) <= 1e-6]
        if (abs(np.ptp(z) - PURLIN_WIDTH) > 1e-6
                or abs(low_edge.max() - y.min() - PURLIN_MIN_DEPTH) > 1e-6):
            off_size.append(p.id)
    yield ('purlin_stock', bool(roles['purlin']) and not off_size,
           'Purlins are 180 mm wide and 160 mm deep at the low edge.',
           'A purlin is absent or does not match its bevelled stock section.', off_size)
    purlin_faces = [(p, _bearing_faces(p, 1)) for p in roles['purlin']]
    unseated = []
    for rafter in roles['rafter']:
        faces = _bearing_faces(rafter, -1)
        rows = {}
        for p, tops in purlin_faces:
            if abs(p.position[0] - rafter.position[0]) >= (p.dimensions[0] + rafter.dimensions[0])/2:
                continue
            for top in tops:
                if any(_face_contact(top, bottom) for bottom in faces):
                    xs = top[0][:, 0]
                    rows.setdefault(round(p.position[2], 6), []).append((xs.min(), xs.max()))
        # A rafter over a purlin splice can seat on both abutting pieces,
        # but each row must cover its full width without a gap.
        lo, hi = (rafter.position[0] + sign * rafter.dimensions[0]/2 for sign in (-1, 1))
        if len(rows) != 3 or not all(_covers_width(intervals, lo, hi) for intervals in rows.values()):
            unseated.append(rafter.id)
    yield ('rafter_seating', bool(roles['rafter']) and not unseated,
           'Every rafter seats across its full width on three purlin rows.',
           'A rafter is absent or lacks full-width face bearing on a purlin row.', unseated)
    tiles = [p.id for p in roles['tile'] if sorted(p.dimensions)[2] > .401 or sorted(p.dimensions)[1] > .32]
    yield ('tile_stock', not tiles, 'Roof covering uses handheld tiles.', 'An oversized tile was found.', tiles)

    def contacts(member, bottoms, supports):
        return [p for p, tops in supports
                if all(abs(p.position[i] - member.position[i]) <
                       (p.dimensions[i] + member.dimensions[i])/2 for i in (0, 2))
                and any(_face_contact(top, bottom) for top in tops for bottom in bottoms)]

    off_size = []
    for batten in roles['batten']:
        tops = _bearing_faces(batten, 1)
        if not tops:
            off_size.append(batten.id)
            continue
        normal = tops[0][1]
        across = np.cross((1., 0., 0.), normal)
        # Project the mesh, not its axis-aligned box: both section axes tilt.
        vertices = np.asarray(batten.dimensions) * batten.parameters['vertices']
        if (abs(np.ptp(vertices @ normal) - BATTEN_DEPTH) > 1e-6 or
                abs(np.ptp(vertices @ across) - BATTEN_WIDTH) > 1e-6):
            off_size.append(batten.id)
    yield ('batten_stock', bool(roles['batten']) and not off_size,
           'Battens use 50 × 40 mm timber stock.',
           'A batten is absent or has an off-size cross-section.', off_size)

    rafter_tops = [(p, _bearing_faces(p, 1)) for p in roles['rafter']]
    missing = []
    rows = {}
    for p in roles['batten']:
        seats = contacts(p, _bearing_faces(p, -1), rafter_tops)
        lo, hi = p.position[0] - p.dimensions[0]/2, p.position[0] + p.dimensions[0]/2
        left, right = ({q.id for q in seats
                        if abs(q.position[0] - end) <= q.dimensions[0]/2 + 1e-6}
                       for end in (lo, hi))
        if not left or not right:
            missing.append(p.id)
        rows.setdefault(round(p.position[2], 6), []).append((lo, hi, p.id, left, right))
    yield ('batten_seating', bool(roles['batten']) and not missing,
           'Every batten ends on rafters.', 'A batten is absent or lacks end bearing.', missing)
    bad_splices = set()
    for row in rows.values():
        ordered = sorted(row, key=lambda segment: segment[0])
        for (_, end, a, _, right), (start, _, b, left, _) in zip(ordered, ordered[1:]):
            if abs(end - start) > 1e-6 or not right.intersection(left):
                bad_splices.update((a, b))
    yield ('batten_splices', bool(rows) and not bad_splices,
           'Adjacent battens meet over the same rafter.',
           'A batten row is absent or has a gap, overlap, or unshared splice seat.',
           sorted(bad_splices))
    batten_tops = [(p, _bearing_faces(p, 1)) for p in roles['batten']]
    floating = [p.id for p in roles['tile'] if not contacts(p, _bearing_faces(p, -1), batten_tops)]
    yield ('tile_seating', bool(roles['tile']) and not floating,
           'Every tile contacts a course batten.', 'A tile is absent or lacks batten contact.', floating)
    mislaid, complete = _tile_layout(roles['tile'], rafter_tops)
    yield ('tile_layout', complete and not mislaid,
           'Tile courses cover the roof without gaps or overlaps.',
           'Tiles are missing, overlapping, or out of course alignment.', mislaid)


def _tile_layout(tiles, rafter_tops):
    # Reconstruct the covering grid from the framing, not tile bounds (a
    # missing edge tile must not shrink the expected roof) or course labels.
    faces = [face for _, tops in rafter_tops for face in tops]
    if not faces:
        return [tile.id for tile in tiles], False
    normal = faces[0][1]
    upslope = np.cross((1., 0., 0.), normal)
    points = np.concatenate([triangle for triangle, _ in faces])
    origin = np.array((points[:, 0].min(), (points @ upslope).min()))
    extent = np.array((np.ptp(points[:, 0]), np.ptp(points @ upslope)))
    counts = np.ceil(extent / (.40, .30) - 1e-9).astype(int)
    if np.any(counts < 1):
        return [tile.id for tile in tiles], False
    pitch = extent / counts
    occupied, invalid = {}, []
    for tile in tiles:
        tops = _bearing_faces(tile, 1)
        if not tops:
            invalid.append(tile.id)
            continue
        corners = np.concatenate([triangle for triangle, _ in tops])
        if np.any(np.abs((corners - points[0]) @ normal - .07) > 1e-5):
            invalid.append(tile.id)
            continue
        flat = np.column_stack((corners[:, 0], corners @ upslope))
        lo, hi = flat.min(axis=0), flat.max(axis=0)
        index = np.rint((lo - origin) / pitch).astype(int)
        start = origin + index * pitch
        if (np.any(index < 0) or np.any(index >= counts)
                or np.any(np.abs(lo - start) > 1e-5) or np.any(np.abs(hi - start - pitch) > 1e-5)
                or abs(sum(np.linalg.norm(np.cross(t[1] - t[0], t[2] - t[0])) / 2
                           for t, _ in tops) - np.prod(pitch)) > 1e-6):
            invalid.append(tile.id)
            continue
        key = tuple(index)
        if key in occupied:
            invalid.extend((occupied[key], tile.id))
        occupied[key] = tile.id
    return list(dict.fromkeys(invalid)), len(occupied) == int(np.prod(counts))
