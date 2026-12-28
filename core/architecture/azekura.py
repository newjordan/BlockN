"""Raised Japanese azekura storehouse with ridged horizontal timbers."""
from dataclasses import replace
import math
import sys

import trimesh

from core.architectural_geometry import mesh_parameters

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll

ARCHITECT = ArchitectInfo('azekura', '1.0.0', 'Japanese Azekura Storehouse Architect')
PRODUCT = STYLE = 'japanese-azekura-storehouse'
SIZE = {'width': (5, 9), 'height': (5.5, 9), 'depth': (5, 11)}
VARIANTS = ('warm-hinoki-and-grey-tile', 'silvered-hinoki-and-charcoal-tile')
KINDS = dict(pad='wall', post='beam', sill='beam', joist='beam', board='floor',
             log='wall', jamb='beam', gable='wall', tie='beam', rafter='beam', tile='roof')
DEFAULT_SUBSTANCE = 'cedar'
SUBSTANCES = dict(pad='granite', tile='clay-roof-tile')
FORMS = {PRODUCT: form(PRODUCT, 'Raised Japanese treasure store with ridged horizontal wall timbers.',
                      (6.4, 6.5, 8), VARIANTS, KINDS, lines={}, size=SIZE)}
FORMS[PRODUCT] = replace(FORMS[PRODUCT], parameters=('access_stair',))
STAIR = dict(footing='wall', leg='beam', cap='beam', runner='beam',
             stringer='beam', tread='floor', landing='floor')
KINDS.update(STAIR)
SUBSTANCES['footing'] = 'granite'
GOING = .30
FLOOR = 1.46
WALL = .28
DOOR = .66


def _lapped_log(axis, sign, outer, span, a, b, y, step, lower):
    """Sweep two half-sections. Leave square stock at the crossing and
    cut away one half there only, retaining full-depth projecting horns.
    """
    stations = [a, b]
    for end in (-1, 1):
        stations.extend(t for t in (end*span, end*(span-WALL), end*(span-WALL-.16))
                        if a < t < b)
    stations.sort()
    vertices, shell = {}, {}

    def ring(t, half):
        # A narrow flat bed behind the triangular nose supports the next log.
        bevel = .18 if abs(t) < span-WALL-.08 else 0
        indices = []
        for outside, level in ((False,half), (True,half), (True,half+1), (False,half+1)):
            inset = (0 if level == 1 else bevel) if outside else WALL
            u, h = sign*(outer-inset), y+step*level/2
            point = (u,h,t) if axis == 'x' else (t,h,u)
            indices.append(vertices.setdefault(point, len(vertices)))
        return indices

    def quad(ids):
        # Cancel internal faces before splitting quads into triangles.
        key = tuple(sorted(ids))
        if key in shell:
            del shell[key]
        else:
            shell[key] = ids

    for l, r in zip(stations, stations[1:]):
        crossing = span-WALL < abs((l+r)/2) < span
        for half in (0, 1):
            if crossing and (half == 0) != lower:
                continue
            start, end = ring(l, half), ring(r, half)
            quad(start[::-1])
            quad(end)
            for i in range(4):
                quad([start[i-1], start[i], end[i], end[i-1]])
    faces = [tri for i,j,k,m in shell.values() for tri in ((i,j,k),(i,k,m))]
    mesh = trimesh.Trimesh(list(vertices), faces, process=False)
    if mesh.volume < 0:
        mesh.invert()
    return mesh


class Storehouse(Composer):
    module = sys.modules[__name__]
    SIZE = (5, 11)
    TIMBER_KINDS = frozenset(('beam', 'floor'))

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        x, z = self.w/2-.54, self.d/2-.64
        rise = min(self.w*.28*self.vary('roof-pitch', .14), self.h-FLOOR-2.44)
        eave = self.h - rise*x/(self.w/2) - .26
        courses = math.ceil((eave-FLOOR)/(.32*self.vary('log-section', .07)))
        bays = math.ceil(2*z/(2.2*self.vary('bent-spacing', .08)))
        grid = [-z + 2*z*i/bays for i in range(bays+1)]
        return x, z, rise, eave, courses, grid

    def log_schedule(self):
        x, z, _, eave, courses, _ = self.layout()
        step = (eave-FLOOR)/courses
        door_top = FLOOR + step*math.ceil(1.86/step)
        for i in range(courses):
            y = FLOOR + step*i
            # Reverse lap order each course; the lower horn projects farther.
            for face, span, outer, axis, sign in (('front', x, z, 'z', -1),
                    ('back', x, z, 'z', 1), ('left', z, x, 'x', -1), ('right', z, x, 'x', 1)):
                lower = (axis == 'z') == (i % 2 == 0)
                end = span + (.20 if lower else .12)
                jamb = DOOR+.10
                runs = ((-end, -jamb), (jamb, end)) if face == 'front' and y < door_top-1e-8 else ((-end, end),)
                for segment, (a, b) in enumerate(runs):
                    yield (face, i, segment), _lapped_log(
                        axis, sign, outer, span, a, b, y, step, lower)

    def access_stair(self, z):
        """A freestanding flight: lift away without cutting the store's sill."""
        lip = -z-.90
        toe = lip-7*GOING
        rise = FLOOR/8
        self.member('footing', -.73,.73,0,.06,toe,toe+GOING)
        # Lower bent catches both stringer heels. Two taller bents carry
        # longitudinal runners under the three cross-laid landing planks.
        for offset, top in ((-.15,1.), (.18,FLOOR-.21), (.72,FLOOR-.21)):
            at = lip+offset
            for x in (-.5,.5):
                self.member('footing', x-.15,x+.15,0,.16,at-.15,at+.15)
                self.member('leg', x-.09,x+.09,.16,top-.16,at-.09,at+.09)
            self.member('cap', -.71,.71,top-.16,top,at-.10,at+.10)

        profile = [(toe,.06),(toe+GOING,.06),(lip-GOING,1.),(lip,1.)]
        for i in reversed(range(7)):
            a,b = toe+i*GOING, toe+(i+1)*GOING
            h = (i+1)*rise
            profile.extend([(b,h-.06),(a,h-.06)])
            self.member('tread', -.68,.68,h-.06,h,a,b)
        for x in (-.5,.5):
            self.mesh('stringer', oriented_profile(profile,.16,'z',0,x))
            self.member('runner', x-.08,x+.08,FLOOR-.21,FLOOR-.06,lip,-z)
        for a,b in _bond(lip,-z,3,False):
            self.member('landing', -.71,.71,FLOOR-.06,FLOOR,a,b)

    def compose(self):
        x, z, rise, eave, courses, grid = self.layout()
        pale = self.variant == VARIANTS[1]
        self.PALETTE = dict(footing=(124,123,120,255), pad=(124,123,120,255), beam=(83,63,47,255),
                            wall=(142,139,129,255) if pale else (167,114,68,255),
                            floor=(154,115,77,255), tile=(51,55,63,255) if pale else (89,98,110,255))

        def roof(u):
            return self.h-rise*abs(u)/(self.w/2)

        def sloping(role, l, r, a, b, drop, thickness, **tags):
            yl, yr = roof(l)-drop, roof(r)-drop
            self.mesh(role, oriented_profile([(l,yl-thickness),(r,yr-thickness),(r,yr),(l,yl)],
                                              b-a, 'x', 0, (a+b)/2), **tags)

        for i, at in enumerate(grid):
            for u in (-x+.15, x-.15):
                self.member('pad', u-.25,u+.25,0,.24,at-.25,at+.25)
                self.member('post',u-.14,u+.14,.24,1.16,at-.14,at+.14)
            self.member('tie',-x,x,eave-.03,eave+.11,at-.08,at+.08)
            for side in (-1, 1):
                l, r = sorted((0, side*self.w/2))
                sloping('rafter', l,r,at-.07,at+.07,.12,.14,frame=i,side=side)
        for a,b in zip(grid, grid[1:]):
            for u in (-x+.15, x-.15):
                self.member('sill',u-.14,u+.14,1.16,1.32,a,b)
        # Deck-board ends share joists on the bent grid. Intermediate
        # joists keep the board spans bounded within each bay.
        joists = [-z, z]
        for a,b in zip(grid, grid[1:]):
            joists.extend(j for j,_ in _bond(a,b,math.ceil((b-a)/.48),False) if j != -z)
        for at in joists:
            self.member('joist',-x,x,1.32,1.41,max(-z,at-.065),min(z,at+.065))
        for a,b in _bond(-x,x,math.ceil(2*x/.26),False):
            for c,d in zip(grid,grid[1:]):
                self.member('board',a,b,1.41,FLOOR,c,d)

        for (face, course, segment), mesh in self.log_schedule():
            self.mesh('log', mesh, face=face, course=course, segment=segment)
        step = (eave-FLOOR)/courses
        head = FLOOR + step*math.ceil(1.86/step)
        for l,r in ((-DOOR-.10,-DOOR),(DOOR,DOOR+.10)):
            self.member('jamb',l,r,FLOOR,head,-z,-z+WALL)
        for face in (-1,1):
            for l,r in ((-x,0),(0,x)):
                for a,b in _bond(l,r,math.ceil((r-l)/.28),False):
                    self.mesh('gable', oriented_profile([(a,eave),(b,eave),(b,roof(b)-.18),
                                                         (a,roof(a)-.18)], .14,'x',0,face*(z-.14)))
        for side in (-1,1):
            l,r = sorted((0,side*self.w/2))
            for row,(a,b) in enumerate(_bond(l,r,math.ceil((r-l)/.37),False)):
                for c,d in _bond(-self.d/2,self.d/2,math.ceil(self.d/.54),row%2):
                    sloping('tile',a,b,c,d,0,.12)
        access = self.request.parameters.get('access_stair', False)
        if not isinstance(access, bool):
            raise ValueError('access_stair must be boolean')
        if access:
            self.access_stair(z)
        return self.document({'log_courses': courses, 'roof_frames': len(grid), 'loading_sill': FLOOR})


def substances_for(form):
    return {DEFAULT_SUBSTANCE, *SUBSTANCES.values()}


def build_document(request):
    return Storehouse(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    store = Storehouse(document.request)
    _, z, *_ = store.layout()
    logs = [p for p in document.placements if p.role == 'log']
    expected = {key: mesh_parameters(mesh) for key, mesh in store.log_schedule()}
    invalid = []
    remaining = set(expected)
    for p in logs:
        key = tuple(p.parameters.get(k) for k in ('face','course','segment'))
        if key not in remaining or p.block_type != 'MESH' or p.parent_id or any(
                p.parameters.get(k) != v for k,v in expected[key][2].items()) or any(abs(a-b)>1e-6 for actual, target in
                zip((p.position,p.dimensions),expected[key][:2]) for a,b in zip(actual,target)):
            invalid.append(p.id)
        else:
            remaining.remove(key)
    yield ('azekura_courses', not remaining and not invalid,
           'Ridged timbers interlock with alternating half-laps at the corners.',
           'A wall timber is missing, duplicated, displaced or miscut.', invalid)
    blocked = [p.id for p in document.placements if all(
        abs(v-c)<h+w/2-1e-6 for v,c,h,w in
        zip((0,FLOOR+.91,-z+WALL/2), p.position, (DOOR-.02,.90,WALL/2),p.dimensions))]
    yield ('azekura_entry', not blocked, 'The raised loading opening is clear.',
           'A member obstructs the loading opening.', blocked)
    if document.request.parameters.get('access_stair'):
        store.access_stair(z)
        required = {p.id: p for p in store.placements}
        bad = []
        for p in document.placements:
            if p.role in STAIR:
                target = required.pop(p.id, None)
                if (not target or p.role != target.role or p.parent_id or
                        p.block_type != target.block_type or p.position != target.position or
                        p.dimensions != target.dimensions or any(p.parameters.get(k) != target.parameters[k]
                        for k in ('vertices','faces') if k in target.parameters)):
                    bad.append(p.id)
        yield ('azekura_bearings', not required and not bad, 'Flight and landing seated.',
               'Missing or altered stair member.', bad + list(required))
        blocked = set()
        for i in range(10):
            h = min(i+1,8)*FLOOR/8
            center = (0,h+.9,-z-(9.5-i)*GOING)
            for p in document.placements:
                if p.role != 'stringer' and all(abs(v-c)<r+w/2-1e-6 for v,c,r,w in
                        zip(p.position,center,(.5,.9,GOING/2),p.dimensions)):
                    blocked.add(p.id)
        yield ('azekura_ascent', not blocked, 'Clear approach to loading opening.',
               'Stair or landing obstructed.', sorted(blocked))
