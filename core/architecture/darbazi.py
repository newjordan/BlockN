"""Georgian darbazi-inspired hall with a timber gvirgvini and open crown."""
from collections import defaultdict
from math import ceil
import sys

from .historic import Composer, Voids, _bond, hull, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('darbazi', '1.0.0', 'Georgian Darbazi Hall Architect')
PRODUCT = STYLE = 'georgian-darbazi-hall'
SIZE = dict(width=(4.8, 8.), height=(4.2, 6.4), depth=(5.2, 9.))
VARIANTS = ('warm-rubble-and-dry-earth', 'dark-basalt-and-mossy-earth')
PROFILES = ('compact-crown', 'wide-crown')
KINDS = dict(wall='wall', lintel='beam', crib='beam', deck='roof', earth='roof', hearth='floor')
DEFAULT_SUBSTANCE = 'softwood'
ENTRY = 1., 1.94
FORMS = {PRODUCT: form(PRODUCT, 'Stone hall with a corbelled timber crown over a hearth.',
                       (6., 5.2, 7.), VARIANTS, KINDS, size=SIZE, lines={'crown': PROFILES})}


class Darbazi(Composer):
    module = sys.modules[__name__]
    SIZE = (4.2, 9.)

    def substance(self, role, kind):
        if role in ('wall', 'hearth'):
            return 'basalt' if self.variant == VARIANTS[1] else 'limestone'
        return 'earth-fill' if role == 'earth' else super().substance(role, kind)

    def layout(self):
        w, h, d = (number(v, key, *SIZE[key]) for key, v in zip(SIZE, (self.w, self.h, self.d)))
        throat = .32 if verse(self.request)['crown'] == PROFILES[0] else .49
        eave = 2.49*self.vary('wall-head', .055)
        x, z = w/2-.12, d/2-.12
        # Independent vertical and horizontal bounds keep the corbels shallow
        # and add courses rather than scaling them up on large halls.
        courses = max(ceil((max(x,z)-throat-.27)/.225)+1, ceil((h-eave-.30)/.24))
        return w, h, d, throat, eave, x, z, courses

    def compose(self):
        w, h, d, throat, eave, x, z, n = self.layout()
        dark = self.variant == VARIANTS[1]
        self.PALETTE = dict(wall=(102,106,103,255) if dark else (160,144,117,255),
                            lintel=(88,59,40,255), crib=(105,70,43,255), deck=(119,84,53,255),
                            hearth=(83,77,69,255))
        voids = Voids(0)
        voids.rect(0, ENTRY[0], 0, ENTRY[1]+.16, 'entry')
        self.shell('wall', -x,x,-z,z,0,eave,.44, {'front': voids.specs})
        self.member('lintel', -.73,.73,ENTRY[1],ENTRY[1]+.16,-z,-z+.44)
        self.member('hearth', -.53,.53,0,.10,-.63,.63)

        final = throat+.27
        dy = (h-eave-.30)/n
        for i in range(n):
            t = i/(n-1)
            a, b = x+(final-x)*t, z+(final-z)*t
            lo, hi = eave+i*dy, eave+(i+1)*dy
            for side in (-1, 1):
                if i % 2 == 0:
                    l,r = sorted((side*(b-.27),side*b))
                    self.member('crib',-a,a,lo,hi,l,r,course=i,axis='x',side=side)
                else:
                    l,r = sorted((side*(a-.27),side*a))
                    self.member('crib',l,r,lo,hi,-b,b,course=i,axis='z',side=side)

        def contour(i):
            t = i/n
            return w/2+(throat-w/2)*t, d/2+(throat-d/2)*t, eave+.30+(h-eave-.30)*t

        # Four meeting trapezoids per band, broken into narrow deck boards.
        # No triangles fan across the opening; the final edge is the oculus.
        for i in range(n):
            low, high = contour(i), contour(i+1)
            for axis in (0, 1):
                for side in (-1, 1):
                    for j, (left, right) in enumerate(_bond(0, 1, ceil(2*low[1-axis]/.67), bool(i%2))):
                        corners = []
                        for along, cross, y in (low, high):
                            a, b = (along,cross) if axis == 0 else (cross,along)
                            for f in (left, right):
                                u, v = (2*f-1)*a, side*b
                                corners.append((u,y,v) if axis == 0 else (v,y,u))
                        for role, top, bottom in (('earth',0,.14),('deck',.14,.36)):
                            tone = self.pick(f'roof-{i}-{axis}-{side}-{j}', (0,-5,5,-9,9))
                            self.PALETTE['earth'] = tuple(c+tone for c in ((106,105,77) if dark else (151,119,83)))+(255,)
                            self.mesh(role, hull([(u,y-offset,v) for u,y,v in corners for offset in (top,bottom)]),
                                      band=i, face=(axis,side))
        return self.document(dict(crown=verse(self.request)['crown'], crown_clear_width=2*throat,
                                  crib_courses=n, entry_width=ENTRY[0], entry_height=ENTRY[1]))


def build_document(request):
    return Darbazi(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    _, _, _, throat, eave, _, z, n = Darbazi(document.request).layout()
    groups = defaultdict(list)
    for p in document.placements:
        if p.role == 'crib':
            groups[p.parameters.get('course')].append(p)

    def edge(p, axis, sign):
        return p.position[axis]+sign*p.dimensions[axis]/2

    def bearing(p, q):
        return (abs(edge(p,1,-1)-edge(q,1,1)) < 1e-7 and
                all(min(edge(p,k,1),edge(q,k,1))-max(edge(p,k,-1),edge(q,k,-1)) > .04 for k in (0,2)))

    crib = groups.keys() == set(range(n)) and all(
        len(groups[i]) == 2 and {p.parameters.get('side') for p in groups[i]} == {-1,1}
        and all(p.parameters.get('axis') == ('z' if i%2 else 'x') and
                (all(bearing(p,q) for q in groups[i-1]) if i else abs(edge(p,1,-1)-eave)<1e-7)
                for p in groups[i]) for i in range(n))
    yield ('crossed_crib_bearings', crib, 'Each crossed pair bears on both members below.',
           'A corbel pair is incomplete or has insufficient bearing.', [])
    roof = [p for p in document.placements if p.role in ('earth','deck','crib')]
    blocked = [p.id for p in roof if all(abs(p.position[k])-p.dimensions[k]/2 < throat-1e-7 for k in (0,2))]
    yield ('open_crown', bool(roof) and not blocked, 'The oculus is open above the hearth.',
           'Roof members intrude into the oculus or the roof is missing.', blocked)
    blocked = [p.id for p in document.placements if p.role in ('wall','lintel') and
               edge(p,2,-1) < -z+.44-1e-7 and abs(p.position[0])-p.dimensions[0]/2 < ENTRY[0]/2-1e-7
               and edge(p,1,-1) < ENTRY[1]-1e-7]
    yield ('clear_entry', not blocked, 'The entrance stays clear below its lintel.',
           'The stonework or lintel blocks the entry.', blocked)
