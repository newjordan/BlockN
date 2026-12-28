"""Belfast roof: circular timber bowstrings spanning a clear hangar floor."""
import math
import sys
from collections import Counter

from .historic import Composer, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll

ARCHITECT = ArchitectInfo('belfast', '1.0.0', 'Belfast Bowstring Architect')
PRODUCT = STYLE = 'belfast-bowstring-hangar'
SIZE = {'width': (12, 32), 'height': (7, 13), 'depth': (16, 72)}
VARIANTS = ('galvanized-and-brick', 'oxide-red-and-brick')
KINDS = dict(footing='foundation', pier='column', brick='wall', tie='beam', bow='beam',
             web='beam', splice='beam', purlin='beam', cladding='wall', roof='roof', jamb='column', header='beam')
DEFAULT_SUBSTANCE = 'softwood'
SUBSTANCES = dict(footing='cast-concrete', pier='fired-clay-brick', brick='fired-clay-brick',
                  roof='wrought-iron', cladding='wrought-iron', splice='wrought-iron')
FORMS = {PRODUCT: form(PRODUCT, 'Clear-span hangar under Belfast timber lattice bowstrings.',
                       (22, 9, 36), VARIANTS, KINDS, lines={}, size=SIZE)}


class Hangar(Composer):
    module = sys.modules[__name__]
    SIZE = (7, 72)

    def layout(self):
        w, h, d = (number(v, key, *SIZE[key]) for key, v in zip(SIZE, (self.w, self.h, self.d)))
        half = w/2-.30
        rise = min(h-4.6, w*.145*self.vary('sagitta', .12))
        spring = h-rise
        radius = (half**2+rise**2)/(2*rise)
        center = h-radius
        count = 2*math.ceil(half/1.16)
        angle = math.asin(half/radius)
        arc = [(radius*math.sin(angle*(2*i/count-1)),
                center+radius*math.cos(angle*(2*i/count-1))) for i in range(count+1)]
        end = d/2-.22
        bays = math.ceil(2*end/(4.2*self.vary('truss-run', .10)))
        frames = [end*(2*i/bays-1) for i in range(bays+1)]
        return arc, frames, spring

    def compose(self):
        arc, frames, spring = self.layout()
        self.PALETTE = dict(brick=(148, 82, 62, 255), pier=(126, 66, 50, 255),
                            beam=(117, 77, 47, 255), roof=(125, 141, 145, 255),
                            cladding=(100, 118, 123, 255))
        if self.variant == VARIANTS[1]:
            self.PALETTE.update(roof=(122, 57, 47, 255), cladding=(98, 51, 45, 255))
        half = self.w/2
        tie_y = spring-.32

        def profile(role, polygon, thickness, z, **tags):
            self.mesh(role, oriented_profile(polygon, thickness, 'x', 0, z), **tags)

        def brickwork(role, start, end, base, top, cross, thick, axis):
            # A concept model groups brickwork into small bonded modules;
            # the standard and fabrication models retain individual courses.
            course, stretcher = (.24, .64) if self.request.detail == 'concept' else (.12, .32)
            rows = math.ceil((top-base)/course)
            n = math.ceil((end-start)/stretcher)
            step = (end-start)/n
            for i in range(rows):
                low = base+(top-base)*i/rows
                high = base+(top-base)*(i+1)/rows
                cuts = [start] + [start+(j+.5*(i%2))*step
                                  for j in range(1-i%2, n)] + [end]
                for a, b in zip(cuts, cuts[1:]):
                    u, v = cross-thick/2, cross+thick/2
                    bounds = (a,b,low,high,u,v) if axis == 'x' else (u,v,low,high,a,b)
                    self.member(role, *bounds, course=i)

        skin = [(-half, spring-.07), *arc, (half, spring-.07)]
        tie_count = math.ceil(2*arc[-1][0]/8)
        for i, z in enumerate(frames):
            for sign in (-1, 1):
                a, b = sorted((sign*half, sign*(half-.60)))
                self.member('footing', a, b, 0, .24, z-.18, z+.18)
                brickwork('pier', a, b, .24, spring, z, .36, 'x')
            for k in range(tie_count):
                a, b = (arc[-1][0]*(2*j/tie_count-1) for j in (k, k+1))
                self.member('tie', a, b, tie_y-.11, tie_y+.11, z-.12, z+.12, frame=i, panel=k)
                if k:
                    for face in (-1, 1):
                        u, v = sorted((z+face*.115, z+face*.14))
                        self.member('splice', a-.27, a+.27, tie_y-.072, tie_y+.072, u, v)
            for j, ((a, y), (b, v)) in enumerate(zip(arc, arc[1:])):
                profile('bow', [(a,y-.33),(b,v-.33),(b,v-.16),(a,y-.16)], .24, z, frame=i, panel=j)
                # Two inclined plank webs per panel. They terminate at the tie and bow, not the floor.
                for k, (x, top) in enumerate(((a,y), (b,v))):
                    m = (a+b)/2
                    profile('web', [(m-.052,tie_y),(m+.052,tie_y),
                                    (x+.052,top-.24),(x-.052,top-.24)], .045,
                            z+(.084 if k else -.084), frame=i, panel=j, diagonal=k)

        for j, (a, b) in enumerate(zip(frames, frames[1:])):
            for sign in (-1, 1):
                x0, x1 = sorted((sign*half, sign*(half-.25)))
                # Brick spandrel and upper band bound a continuous daylight opening.
                for lo, hi in ((0, spring-1.66), (spring-.65, spring)):
                    brickwork('brick', a+.18, b-.18, lo, hi, (x0+x1)/2, x1-x0, 'z')
            for x, y in arc:
                self.member('purlin', x-.055, x+.055, y-.18, y-.010, a-.12, b+.12)
            z0 = -self.d/2 if j == 0 else a
            z1 = self.d/2 if j == len(frames)-2 else b
            sheets = math.ceil((z1-z0)/2.5)
            for k in range(sheets):
                run = (z1-z0)/sheets
                for (x, y), (u, v) in zip(skin, skin[1:]):
                    profile('roof', [(x,y-.012),(u,v-.012),(u,v),(x,y)], run, z0+(k+.5)*run)

        # End walls are set back from the roof edge; both sliding-door portals are shown open.
        portal = min(4.8, self.w*.29)
        head = min(4.2, tie_y-.19)
        for z in (frames[0], frames[-1]):
            for a, b in ((-half, -portal), (portal, half)):
                brickwork('brick', a, b, 0, head, z, .22, 'x')
            for x in (-portal-.13, portal+.13):
                self.member('jamb', x-.13, x+.13, 0, head+.18, z-.15, z+.15)
            self.member('header', -portal-.26, portal+.26, head, head+.18, z-.14, z+.14)
            for (x,y), (u,v) in zip(skin, skin[1:]):
                rows = math.ceil((max(y,v)-.012-head)/2.5)
                for k in range(rows):
                    a, b = k/rows, (k+1)/rows
                    rise_x, rise_u = y-.012-head, v-.012-head
                    profile('cladding', [(x,head+a*rise_x),(u,head+a*rise_u),
                                         (u,head+b*rise_u),(x,head+b*rise_x)], .012, z)
        return self.document({'frame_count': len(frames), 'bow_panels': len(arc)-1,
                              'roof_rise': self.h-spring, 'portal_size': [2*portal, head]})


def build_document(request):
    return Hangar(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    hangar = Hangar(document.request)
    arc, frames, spring = hangar.layout()
    trusses = [p for p in document.placements if p.role in {'tie', 'bow', 'web'}]
    expected = Counter()
    for i in range(len(frames)):
        for k in range(math.ceil(2*arc[-1][0]/8)):
            expected['tie', i, k, None] = 1
        for j in range(len(arc)-1):
            expected['bow', i, j, None] = 1
            for k in (0, 1):
                expected['web', i, j, k] = 1
    actual = Counter((p.role, p.parameters.get('frame'), p.parameters.get('panel'),
                      p.parameters.get('diagonal')) for p in trusses)
    yield ('bowstring_grid', expected == actual, 'Each bowstring has its complete triangulated web.',
           'The bowstring grid is missing or duplicates members.', [p.id for p in trusses])
    clearance = min(4.8, hangar.w*.29)
    height = min(4.2, spring-.51)
    blockers = [p.id for p in document.placements
                if abs(p.position[0])-p.dimensions[0]/2 < clearance-1e-6
                and p.position[1]-p.dimensions[1]/2 < height-1e-6
                and p.position[1]+p.dimensions[1]/2 > 1e-6]
    yield ('clear_hangar', not blockers, 'The opposing portals connect through a post-free floor.',
           'A member blocks the clear passage between portals.', blockers)
