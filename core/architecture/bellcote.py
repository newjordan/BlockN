"""English Gothic double bellcote, built as a gable-top fragment."""
from collections import Counter
from math import acos, ceil, cos, pi, sin, sqrt
import sys

import trimesh

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('bellcote', '1.0.0', 'English Gothic Bellcote Architect')
PRODUCT = STYLE = 'gothic-double-bellcote'
SIZE = {'width': (3.2, 5.6), 'height': (3.6, 6), 'depth': (1, 1.6)}
VARIANTS = ('ivory-limestone', 'honey-sandstone')
KINDS = dict(sill='wall', pier='wall', voussoir='wall', spandrel='wall',
             gable='wall', coping='wall', headstock='beam', bell='ornament')
FORMS = {PRODUCT: form(PRODUCT, 'Twin pointed bell openings with oak headstocks and hollow bronze bells.',
                       (4.4, 4.8, 1.25), VARIANTS, KINDS, size=SIZE,
                       lines={'arch-profile': ('drop', 'lancet')})}
RING = .19
SILL = .28


def bell_radius(half, spring):
    """Leave clearance above the sill even in a wide, low gable."""
    return min(.72*half, .46, (spring-.10-SILL-.16)/(.92*1.8))


class Bellcote(Composer):
    module = sys.modules[__name__]
    SIZE = (1, 6)

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        half = min(self.w*.145, .73)*self.vary('opening-span', .06)
        offset = half*(.8 if verse(self.request)['arch-profile'] == 'lancet' else .32)
        radius = half+offset
        rise = min(.36*self.w, .32*self.h)
        eaves = self.h-rise
        spring = eaves-.24-sqrt((radius+RING)**2-offset**2)
        bays = (-self.w/4, self.w/4)
        stones = ceil(radius*acos(offset/radius)/.22)+1
        return bays, half, offset, spring, eaves, stones

    def substance(self, role, kind):
        if role == 'bell':
            return 'bell-bronze'
        if role == 'headstock':
            return 'oak'
        return 'sandstone' if self.variant == VARIANTS[1] else 'limestone'

    def compose(self):
        bays, half, offset, spring, eaves, stones = self.layout()
        radius = half+offset
        edge, skin = self.w/2, self.d-.17
        warm = self.variant == VARIANTS[1]
        self.PALETTE = dict.fromkeys(KINDS, (182, 137, 89, 255) if warm else (198, 188, 163, 255))
        self.PALETTE.update(dict.fromkeys(('sill', 'voussoir', 'coping'),
                                         (216, 171, 115, 255) if warm else (229, 220, 195, 255)))
        self.PALETTE.update(headstock=(85, 56, 36, 255), bell=(112, 78, 49, 255))

        def masonry(role, a, b, bottom, top, depth=skin):
            self.ashlar(role, ((a+b)/2, (bottom+top)/2, 0),
                        (b-a, top-bottom, depth), axis='x')

        def cut(role, points, depth=skin, **tags):
            self.mesh(role, oriented_profile(points, depth, 'x', 0, 0), **tags)

        masonry('sill', -edge, edge, 0, SILL, self.d)
        edges = [-edge] + [mid+side*half for mid in bays for side in (-1, 1)] + [edge]
        for a,b in zip(edges[::2], edges[1::2]):
            masonry('pier', a, b, SILL, spring)
        outer_edges = [-edge] + [mid+side*(half+RING) for mid in bays for side in (-1, 1)] + [edge]
        for a,b in zip(outer_edges[::2], outer_edges[1::2]):
            masonry('spandrel', a, b, spring, eaves)

        for bay, mid in enumerate(bays):
            for side in (-1, 1):
                def arc(r, j):
                    t = acos(offset/r)*j/stones
                    x = 0 if j == stones else r*cos(t)-offset
                    return mid+side*x, spring+r*sin(t)

                for j in range(stones):
                    outer = [arc(radius+RING, k) for k in (j, j+.5, j+1)]
                    inner = [arc(radius, k) for k in (j+1, j+.5, j)]
                    cut('voussoir', outer+inner, unit='voussoir', bay=bay, side=side, stone=j)
                    # Split the infill vertically rather than spanning several courses.
                    top = max(y for _, y in outer)+.16
                    cut('spandrel', outer+[(outer[-1][0], top), (outer[0][0], top)])
                    masonry('spandrel', *sorted((outer[-1][0], outer[0][0])), top, eaves)
            self.member('headstock', mid-half-.12, mid+half+.12, spring-.10, spring+.055,
                        -.085, .085, bay=bay)
            # Revolve a closed casting section: the skirt and waist surround a hollow mouth.
            r = bell_radius(half, spring)
            profile = [(0, .92), (.35, .92), (.42, .82), (.49, .55), (.65, .22),
                       (1, .04), (1, 0), (.82, 0), (.58, .19), (.40, .49),
                       (.32, .78), (0, .78), (0, .92)]
            bell = trimesh.creation.revolve([(u*r, v*1.8*r) for u,v in reversed(profile)], sections=40)
            bell.apply_transform(trimesh.transformations.rotation_matrix(-pi/2, (1, 0, 0)))
            bell.apply_translation((mid, spring-.10-.92*1.8*r, 0))
            self.mesh('bell', bell, bay=bay)

        apex = self.h-.14
        rows = ceil((apex-eaves)/.28)
        for row in range(rows):
            a,b = row/rows, (row+1)/rows
            y0,y1 = (eaves+(apex-eaves)*f for f in (a,b))
            for u,v in _bond(-1, 1, ceil(2*edge*(1-a)/.5), row%2):
                top = [(0, y1)] if b == 1 else [(v*edge*(1-b), y1), (u*edge*(1-b), y1)]
                cut('gable', [(u*edge*(1-a), y0), (v*edge*(1-a), y0), *top])
        for side in (-1, 1):
            for a,b in _bond(0, 1, ceil(edge/.48), False):
                x0,x1 = side*edge*a, side*edge*b
                y0,y1 = (apex-(apex-eaves)*f for f in (a,b))
                cut('coping', [(x0,y0), (x1,y1), (x1,y1+.14), (x0,y0+.14)], self.d)
        return self.document({'bell_bays': len(bays), 'clear_span': 2*half, 'spring_height': spring})


def substances_for(form):
    return {'limestone', 'sandstone', 'oak', 'bell-bronze'}


def build_document(request):
    return Bellcote(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    bays, half, _, spring, _, stones = Bellcote(document.request).layout()
    for role, tags, expected in (
        ('voussoir', ('bay', 'side', 'stone'),
         [(i, s, j) for i in range(len(bays)) for s in (-1, 1) for j in range(stones)]),
        ('bell', ('bay',), [(i,) for i in range(len(bays))]),
        ('headstock', ('bay',), [(i,) for i in range(len(bays))]),
    ):
        members = [p for p in document.placements if p.role == role]
        actual = Counter(tuple(p.parameters.get(k) for k in tags) for p in members)
        yield ('complete_'+role, actual == Counter(expected), 'Every bay has its full member set.',
               'A bellcote member is missing or duplicated.', [p.id for p in members])
    gap_y = min(.52, spring-.1-.92*1.8*bell_radius(half, spring)-.04)
    blockers = [p.id for p in document.placements if p.position[1]-p.dimensions[1]/2 < gap_y
                and p.position[1]+p.dimensions[1]/2 > SILL+.01
                and any(abs(p.position[0]-mid) < p.dimensions[0]/2+half-.04 for mid in bays)]
    yield ('clear_bell_openings', not blockers, 'Both bell openings are clear below the skirts.',
           'A member blocks the clearance below a bell.', blockers)
