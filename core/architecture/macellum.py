"""Roman macellum: inward-facing shops and a freestanding market tholos."""
from collections import Counter
from functools import cached_property
import math
import sys

from .historic import Composer, _bond, hull, number, oriented_profile, sector_mesh
from .schema import ArchitectInfo
from .sonnet import form, roll

ARCHITECT = ArchitectInfo('macellum', '1.0.0', 'Roman Macellum Architect')
PRODUCT = STYLE = 'roman-tholos-macellum'
SIZE = {'width': (16, 30), 'height': (5, 9), 'depth': (16, 42)}
VARIANTS = ('red-brick-and-limestone', 'buff-brick-and-sandstone')
KINDS = dict(shop_wall='wall', stall_lintel='beam', stall_rafter='beam',
             stall_tile='roof', plinth='foundation', base='column', drum='column',
             capital='column', ring_beam='beam', tholos_rafter='beam',
             tholos_tile='roof', finial='roof')
DEFAULT_SUBSTANCE = 'limestone'
SUBSTANCES = dict(shop_wall='fired-clay-brick', stall_rafter='oak', tholos_rafter='oak',
                  stall_lintel='oak', ring_beam='oak',
                  stall_tile='clay-roof-tile', tholos_tile='clay-roof-tile')
FORMS = {PRODUCT: form(PRODUCT, 'Roman market court with open-front shops and a columned tholos.',
                       (20, 6.5, 26), VARIANTS, KINDS, lines={}, size=SIZE)}


class Macellum(Composer):
    module = sys.modules[__name__]
    SIZE = (5, 42)

    @cached_property
    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        end = self.d/2
        bays = math.ceil(self.d / (3.65*self.vary('stall-pitch', .09)))
        grid = [-end+self.d*i/bays for i in range(bays+1)]
        radius = min(self.w, self.d)*.19*self.vary('tholos-radius', .1)
        eave = self.h - min(self.h*.33, radius*.71*self.vary('tholos-rise', .14))
        inner = self.w/2-min(self.w*.25, 4.5)
        columns = 4*math.ceil(math.tau*radius/(4*2.5))
        return inner, grid, radius, eave, columns

    def substance(self, role, kind):
        if self.variant == VARIANTS[1] and role not in SUBSTANCES:
            return 'sandstone'
        return super().substance(role, kind)

    def compose(self):
        inner, grid, radius, eave, columns = self.layout
        outer = self.w/2
        buff = self.variant == VARIANTS[1]
        stone = (204, 174, 135, 255) if buff else (215, 204, 177, 255)
        tile = (155, 93, 60, 255) if buff else (150, 64, 43, 255)
        self.PALETTE = dict.fromkeys(KINDS, stone)
        self.PALETTE.update(shop_wall=(180, 137, 93, 255) if buff else (164, 84, 62, 255),
                            stall_tile=tile, tholos_tile=tile,
                            **dict.fromkeys(('stall_lintel', 'stall_rafter', 'ring_beam', 'tholos_rafter'),
                                            (109, 75, 46, 255)))

        def wall(a, b, top, cross, axis, thickness):
            rows = math.ceil(top/.30)
            for j in range(rows):
                y, yy = top*j/rows, top*(j+1)/rows
                c, d = cross-thickness/2, cross+thickness/2
                for u,v in _bond(a,b,math.ceil((b-a)/.59),j%2):
                    self.member('shop_wall', *((u,v,y,yy,c,d) if axis == 'x' else (c,d,y,yy,u,v)))

        def cyl(role, x, z, low, high, r, **tags):
            self.member(role,x-r,x+r,low,high,z-r,z+r,'CYLINDER',**tags)

        front = min(3.65, eave-.02)
        for side in (-1,1):
            lo, hi = sorted((side*inner, side*outer))

            def roof(x):
                return front-.62*(abs(x)-inner)/(outer-inner)

            def profile(role, x, xx, z0, z1, under, thick, **tags):
                self.mesh(role, oriented_profile([(x,roof(x)-under-thick),
                    (xx,roof(xx)-under-thick),(xx,roof(xx)-under),(x,roof(x)-under)],
                    z1-z0,'x',0,(z0+z1)/2), **tags)

            for i,z in enumerate(grid):
                za, zb = max(grid[0],z-.16), min(grid[-1],z+.16)
                wall(lo,hi,roof(side*outer)-.42,(za+zb)/2,'x',zb-za)
                # Upper partition courses follow the roof rather than leaving a triangular gap.
                for x,xx in _bond(lo,hi,math.ceil((hi-lo)/.56),False):
                    bottom = roof(side*outer)-.42
                    self.mesh('shop_wall', oriented_profile([(x,bottom),(xx,bottom),
                        (xx,roof(xx)-.24),(x,roof(x)-.24)],zb-za,'x',0,(za+zb)/2))
                profile('stall_rafter', lo, hi, za, zb, .07, .17)
            for i,(a,b) in enumerate(zip(grid,grid[1:])):
                wall(a,b,roof(side*outer)-.07,side*(outer-.17),'z',.34)
                l,r = sorted((side*inner,side*(inner+.27)))
                self.member('stall_lintel',l,r,front-.29,front-.07,a,b,side=side,bay=i)
                courses = math.ceil((hi-lo)/.46)
                for j in range(courses):
                    x,xx = lo+(hi-lo)*j/courses,lo+(hi-lo)*(j+1)/courses
                    for u,v in _bond(a,b,math.ceil((b-a)/.45),j%2):
                        profile('stall_tile',x,xx,u,v,0,.07)

        # The shop roofs stop at the court edge. The tholos has its own
        # stone stylobate, column ring, polygonal timber roof and tile courses.
        for course, outer_r in enumerate((radius+.02, radius-.20)):
            low, high = .14*course, .14*(course+1)
            cyl('plinth',0,0,low,high,.35)
            rings = math.ceil((outer_r-.35)/.65)
            for j in range(rings):
                r,s = (.35+(outer_r-.35)*k/rings for k in (j,j+1))
                blocks = 4*math.ceil(math.tau*s/(4*.76))
                for k in range(blocks):
                    a,b = (n*math.tau/blocks for n in (k,k+1))
                    self.mesh('plinth', sector_mesh(0,0,r,s,a,b,low,high,segments=3))
        post_r = radius-.46
        roof_top = self.h-.17
        cyl('finial',0,0,roof_top-.02,self.h,.15)
        for i in range(columns):
            angle, next_angle = (k*math.tau/columns for k in (i,i+1))
            a = (math.cos(angle),math.sin(angle))
            b = (math.cos(next_angle),math.sin(next_angle))
            x,z = (post_r*v for v in a)
            cyl('base',x,z,.28,.46,.22,column=i)
            count = math.ceil((eave-.83)/.47)
            for j in range(count):
                low,high = (.46+(eave-.83)*k/count for k in (j,j+1))
                cyl('drum',x,z,low,high,.155-.028*j/count,column=i,course=j)
            cyl('capital',x,z,eave-.37,eave-.22,.22,column=i)
            self.mesh('ring_beam', hull([(r*v[0],y,r*v[1]) for r in (post_r-.14,post_r+.14)
                for v in (a,b) for y in (eave-.22,eave-.04)]), column=i)

            def roof_point(t, u, under=0):
                r = radius*t
                return (r*(a[0]+u*(b[0]-a[0])), roof_top+t*(eave-roof_top)-under,
                        r*(a[1]+u*(b[1]-a[1])))

            # Paired edges share the same roof pitch. Each facet is cut into
            # courses whose tile count falls as they approach the apex.
            self.mesh('tholos_rafter', hull([(x+offset*a[1],y,z-offset*a[0])
                for t in (.03,1) for under in (.08,.24) for offset in (-.063,.063)
                for x,y,z in (roof_point(t,0,under),)]), column=i)
            courses = math.ceil(radius/.43)
            for j in range(courses):
                t,s = j/courses,(j+1)/courses
                n = math.ceil(math.dist(a,b)*radius*s/.41)
                for u,v in _bond(0,1,n,j%2):
                    points = dict.fromkeys(roof_point(f,g,under)
                                           for f in (t,s) for g in (u,v) for under in (0,.08))
                    self.mesh('tholos_tile', hull(list(points)))
        return self.document({'stalls_per_range': len(grid)-1, 'tholos_columns': columns,
                              'tholos_radius': radius, 'tholos_eave': eave})


def substances_for(form):
    return {DEFAULT_SUBSTANCE, *SUBSTANCES.values(), "sandstone"}


def build_document(request):
    return Macellum(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    inner, grid, radius, eave, columns = Macellum(document.request).layout
    for role in ('base','capital','ring_beam','tholos_rafter'):
        parts = [p for p in document.placements if p.role == role]
        actual = Counter(p.parameters.get('column') for p in parts)
        yield (f'tholos_{role}_ring', actual == Counter(range(columns)),
               f'Each tholos station has one {role}.', f'Missing or duplicate {role}.',
               [p.id for p in parts])
    drums = [p for p in document.placements if p.role == 'drum']
    actual = Counter((p.parameters.get('column'),p.parameters.get('course')) for p in drums)
    expected = Counter((i,j) for i in range(columns) for j in range(math.ceil((eave-.83)/.47)))
    yield ('tholos_drum_courses', actual == expected, 'Column drums are complete.',
           'A column drum is missing or duplicated.', [p.id for p in drums])
    parts = [p for p in document.placements if p.role == 'stall_lintel']
    actual = Counter((p.parameters.get('side'),p.parameters.get('bay')) for p in parts)
    yield ('stall_lintel_grid', actual == Counter((s,i) for s in (-1,1) for i in range(len(grid)-1)),
           'Each stall has a lintel.', 'Missing or duplicate stall lintel.', [p.id for p in parts])

    points = [(s*(inner+offset),1.4,(a+b)/2) for s in (-1,1)
              for a,b in zip(grid,grid[1:]) for offset in (-.20,.20,1)]
    points += [(s*(inner+radius)/2,1.4,z) for s in (-1,1) for z in grid]
    blocked = [p.id for p in document.placements if any(all(
        abs(a-b) < d/2-1e-6 for a,b,d in zip(p.position,q,p.dimensions)) for q in points)]
    yield ('open_market_access', not blocked, 'Stall approaches and court paths are clear.',
           'A member blocks a stall approach or court path.', blocked)
