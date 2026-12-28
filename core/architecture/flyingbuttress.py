"""Roofless Gothic nave: transverse flyers carry the clerestory line to outer piers."""
from collections import Counter
import math
import sys

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll

ARCHITECT = ArchitectInfo('flyingbuttress', '1.0.0', 'Gothic Flying Buttress Architect')
PRODUCT = STYLE = 'gothic-flying-buttress-nave'
SIZE = {'width': (10, 16), 'height': (9, 15), 'depth': (9, 27)}
VARIANTS = ('pale-limestone', 'rose-sandstone')
KINDS = dict(paving='floor', pier='wall', base='wall', arcade='wall', clerestory='wall',
             arch_stone='wall', flyer='wall', pinnacle='wall', coping='wall')
FORMS = {PRODUCT: form(PRODUCT, 'Roofless Gothic nave with open clerestory and paired masonry flyers.',
                       (12, 11, 15), VARIANTS, KINDS, lines={}, size=SIZE)}
RING = .22


class FlyingButtress(Composer):
    module = sys.modules[__name__]
    SIZE = (9, 27)

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        bays = _bond(-self.d/2+.55, self.d/2-.55,
                     math.ceil((self.d-1.1)/(3.7*self.vary('bay-spacing', .09))), False)
        nave_x = self.w*.23
        radius = self.w/2-.65-nave_x
        return bays, nave_x, radius, math.ceil(math.pi*(radius+RING)/1.05)

    def substance(self, role, kind):
        return 'sandstone' if self.variant == VARIANTS[1] else 'limestone'

    def wall(self, role, x, thickness, a, b, lo, hi):
        self.ashlar(role, (x, (lo+hi)/2, (a+b)/2), (thickness, hi-lo, b-a), axis='z')

    def pointed_bay(self, role, x, mid, half, sill, top, spring, bay, face):
        offset = half*.67
        radius = half+offset
        for side in (-1, 1):
            def arc(r, step):
                angle = math.acos(offset/r)*step/5
                return (side*(r*math.cos(angle)-offset), spring+r*math.sin(angle))

            for j in range(5):
                outer = [arc(radius+RING, k) for k in (j, j+.5, j+1)]
                inner = [arc(radius, k) for k in (j+1, j+.5, j)]
                self.mesh('arch_stone', oriented_profile(outer+inner, .44, 'z', mid, x),
                          unit='voussoir', tier=role, bay=bay, face=face, side=side, stone=j)
                # Individually cut spandrel blocks, rather than filling across the light.
                self.mesh(role, oriented_profile(outer+[(outer[-1][0], top), (outer[0][0], top)],
                                                 .44, 'z', mid, x))
            a, b = sorted((mid+side*half, mid+side*(half+RING)))
            self.wall(role, x, .44, a, b, sill, spring)

    def compose(self):
        bays, nave_x, radius, count = self.layout()
        warm = self.variant == VARIANTS[1]
        self.PALETTE = dict.fromkeys(KINDS, (178, 121, 102, 255) if warm else (199, 190, 165, 255))
        self.PALETTE.update(arch_stone=(205, 150, 128, 255) if warm else (224, 214, 185, 255),
                            paving=(140, 112, 98, 255) if warm else (158, 153, 139, 255))
        split = self.h*.58
        bearing = self.h-.83
        spring = bearing-radius
        for i, (lo, hi) in enumerate(_bond(-nave_x-.24, nave_x+.24, math.ceil(2*nave_x/.72), False)):
            for a, b in _bond(-self.d/2, self.d/2, math.ceil(self.d/.88), i%2):
                self.member('paving', lo, hi, 0, .15, a, b)
        for face in (-1, 1):
            x = face*nave_x
            pier = face*(nave_x+radius)
            for station, z in enumerate([bays[0][0], *(b for _, b in bays)]):
                self.member('base', pier-.65, pier+.65, 0, .28, z-.55, z+.55, face=face, station=station)
                self.wall('pier', pier, .98, z-.46, z+.46, .28, spring+.16)
                self.wall('pier', pier, .72, z-.36, z+.36, spring+.16, spring+.71)
                self.mesh('pinnacle', oriented_profile([(-.32, spring+.71), (.32, spring+.71),
                          (0, spring+1.55)], .55, 'x', pier, z))
                for j in range(count):
                    def arc(r, k):
                        t = math.pi/2*k/count
                        return (face*(nave_x+r*math.cos(t)), spring+r*math.sin(t))
                    profile = ([arc(radius+RING, k) for k in (j, j+.5, j+1)] +
                               [arc(radius, k) for k in (j+1, j+.5, j)])
                    self.mesh('flyer', oriented_profile(profile, .43, 'x', 0, z),
                              unit='voussoir', face=face, station=station, stone=j)
            self.wall('clerestory', x, .44, -self.d/2, self.d/2, split, split+.21)
            for role, sill, top, scale in [('arcade', .15, split, 1),
                                           ('clerestory', split+.21, self.h-.22, .65)]:
                start = -self.d/2
                for i, (a, b) in enumerate(bays):
                    mid = (a+b)/2
                    light = ((b-a)/2-.53)*scale
                    bound = light+RING
                    rise = math.sqrt((1.67*light+RING)**2-(light*.67)**2)
                    self.wall(role, x, .44, start, mid-bound, sill, top)
                    self.pointed_bay(role, x, mid, light, sill, top,
                                     top-rise-.16, i, face)
                    start = mid+bound
                self.wall(role, x, .44, start, self.d/2, sill, top)
            self.wall('coping', x, .56, -self.d/2, self.d/2, self.h-.22, self.h)
        return self.document({'bays': len(bays), 'flyers_per_side':len(bays)+1, 'flyer_radius':radius})


def substances_for(form):
    return {'limestone', 'sandstone'}


def build_document(request):
    return FlyingButtress(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    architect = FlyingButtress(document.request)
    bays, x, _, count = architect.layout()
    members = [p for p in document.placements if p.role == 'flyer']
    expected = Counter((face, i, j) for face in (-1, 1) for i in range(len(bays)+1) for j in range(count))
    actual = Counter(tuple(p.parameters.get(k) for k in ('face', 'station', 'stone')) for p in members)
    yield ('flyer_courses', actual == expected, 'Each transverse station has two complete stone flyers.',
           'A flyer stone is missing or repeated.', [p.id for p in members])
    probes = [(0, 1.15, 0, x-.4, .95, architect.d/2)]
    for a, b in bays:
        for face in (-1, 1):
            probes.extend([(face*x, 1.15, (a+b)/2, .21, .9, .23),
                           (face*x, architect.h*.58+.49, (a+b)/2, .21, .25, .19)])
    blocked = [p.id for p in document.placements if any(
        all(abs(v-c) < h+w/2-1e-6 for v,c,h,w in zip(p.position, q[:3], q[3:], p.dimensions))
        for q in probes)]
    yield ('nave_openings', not blocked, 'The nave and the lower portions of the lights are open.',
           'A member obstructs the nave, arcade or clerestory.', blocked)


def rampant_ring(head, foot, thickness):
    """Parabolic rampant arch. Plumb end beds, splayed joints along the run.

    Offset the extrados outward along the rising normal, easing to zero
    horizontal offset at the skewbacks so both ends butt flat against piers.
    """
    x, y = head
    run, fall = foot[0] - x, y - foot[1]
    count = math.ceil(max(abs(run)/.72, 2*fall/.32, 4))
    beds = []
    for i in range(count + 1):
        u = i / count
        base = (x + run*u, y - fall*u*u)
        slope = 2*fall*u/run
        shift = thickness*slope / math.hypot(1, slope) * min(1, 4*(1-u))
        beds.append((base, (base[0]+shift, base[1]+thickness)))
    for (a, b), (c, d) in zip(beds, beds[1:]):
        yield [a, c, d, b]


def bonded_coping(ring, t, z):
    """Saddle-back stones following the extrados, jointed over voussoir centres."""
    import trimesh
    from .masonry import MAX_COURSE, MAX_STRETCHER

    # In Y,Z order the first end faces +X. A projecting eave either
    # side sheds water clear of the arch; the underside stays level across Z.
    section = [(0,-.62), (.19,-.62), (.37,0), (.19,.62), (0,.62)]
    path = [ring[0][3]]
    for _, _, b, a in ring:
        path.extend([((a[0]+b[0])/2, (a[1]+b[1])/2), b])
    start = 0
    while start < len(path)-1:
        # Monotone run and fall: bound the whole stone by its terminal beds.
        x, y = path[start]
        end = start
        for i in range(start+1, len(path)):
            if abs(path[i][0]-x) > MAX_STRETCHER or y-path[i][1]+.37*t > MAX_COURSE:
                break
            if i % 2 or i == len(path)-1:
                end = i
        if end == start:
            raise ValueError('voussoir too large for bonded coping')
        stations = [path[start], *(path[i] for i in range(start+1,end) if not i%2), path[end]]
        vertices = [(u,v+dy*t,z+dz*t) for u,v in stations for dy,dz in section]
        last = len(vertices)-5
        faces = []
        for i in range(1,4):
            faces.extend([(0,i,i+1),(last,last+i+1,last+i)])
        for j in range(0,last,5):
            for k in range(5):
                a,b = j+k,j+(k+1)%5
                faces.extend([(a,a+5,b+5),(a,b+5,b)])
        stone = trimesh.Trimesh(vertices, faces, process=False)
        if path[end][0] > x:
            stone.invert()
        yield stone
        start = end
