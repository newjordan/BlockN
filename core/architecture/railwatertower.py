"""Steam-era railroad water tank on a braced timber trestle."""
from collections import Counter
from math import ceil, cos, hypot, sin, tau
import sys

from .historic import hull
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('railwatertower', '1.0.0', 'Railroad Timber Water Tower Architect')
PRODUCT = STYLE = 'railroad-timber-water-tower'
VARIANTS = ('redwood-and-black-iron', 'grey-pine-and-oxide-iron')
BRACING = ('cross-braced', 'alternating-diagonal')
KINDS = dict(pad='foundation', post='beam', sill='beam', brace='beam', deck='floor',
             stave='wall', hoop='trim', roof='roof', rib='beam', spout='trim')
DEFAULT_SUBSTANCE = 'softwood'
SUBSTANCES = dict(pad='cast-concrete', hoop='wrought-iron', spout='wrought-iron', roof='wrought-iron')
FORMS = {PRODUCT: form(PRODUCT, 'Hoop-bound stave tank with a conical cap and a pivoted delivery spout.',
                       (7., 11., 7.), VARIANTS, KINDS, lines={'trestle-bracing': BRACING},
                       size=dict(width=(5.5, 9.), height=(8., 16.), depth=(5.5, 9.)),
                       ratios={'depth/width': (.85, 1.18)})}
random_controls = controls_for(sys.modules[__name__])
PAD, FOOT = .82, .32


def layout(h):
    deck = .59*h
    return deck, ceil((deck-FOOT)/2.65)


class RailWaterTower(Poem):
    module = sys.modules[__name__]
    SIZE = (5.5, 16.)

    def compose(self):
        grey = self.variant == VARIANTS[1]
        wood = (128, 124, 111) if grey else (146, 70, 48)
        iron = (105, 64, 45, 255) if grey else (44, 48, 49, 255)
        frame = (82, 73, 60, 255) if grey else (89, 54, 39, 255)
        self.PALETTE = dict.fromkeys(('post', 'sill', 'brace', 'deck', 'rib'), frame)
        self.PALETTE.update(pad=(147, 142, 126, 255), hoop=iron, spout=iron,
                            roof=(111, 122, 119, 255) if grey else (69, 84, 83, 255))
        x, z = (self.w-PAD)/2, (self.d-PAD)/2
        deck, tiers = layout(self.h)
        corners = [(-x, -z), (x, -z), (x, z), (-x, z)]
        levels = [FOOT+(deck-FOOT)*i/tiers for i in range(tiers+1)]
        cross = self.line('trestle-bracing') == BRACING[0]

        def timber(role, p, q, gauge, **params):
            # Members lie in a vertical plane; construct a rectangular local section.
            dx, dy, dz = (b-a for a,b in zip(p,q))
            span = hypot(dx,dz)
            length = hypot(span,dy)
            u = (-dz/span, 0., dx/span)
            v = (-dx/span*dy/length, span/length, -dz/span*dy/length)
            self.mesh(role, hull([tuple(c[i]+gauge/2*(s*u[i]+t*v[i]) for i in range(3))
                                  for c in (p,q) for s in (-1,1) for t in (-1,1)]), **params)

        for px,pz in corners:
            self.member('pad', px-PAD/2, px+PAD/2, 0, FOOT, pz-PAD/2, pz+PAD/2)
            for y0,y1 in zip(levels,levels[1:]):
                self.member('post', px-.18,px+.18,y0,y1,pz-.18,pz+.18)
        for face, ((px,pz),(qx,qz)) in enumerate(zip(corners,corners[1:]+corners[:1])):
            for tier,(y0,y1) in enumerate(zip(levels,levels[1:])):
                timber('sill', (px,y1-.13,pz), (qx,y1-.13,qz), .26)
                # Opposite faces and successive tiers alternate the single diagonal.
                directions = (0,1) if cross else ((face+tier)%2,)
                dx,dz = qx-px,qz-pz
                for direction in directions:
                    offset = (.105 if direction else -.105) if cross else 0.
                    scale = offset/hypot(dx,dz)
                    a = px-dz*scale,pz+dx*scale
                    b = qx-dz*scale,qz+dx*scale
                    (ax,az),(bx,bz) = (b,a) if direction else (a,b)
                    timber('brace', (ax,y0+.14,az), (bx,y1-.14,bz), .19,
                           face=face, tier=tier, direction=direction)
        for j in range(1, ceil(2*z/.65)):
            zz = -z+2*z*j/ceil(2*z/.65)
            timber('sill', (-x,deck-.13,zz), (x,deck-.13,zz), .24)
        self.slab('deck', -x-.18,x+.18,-z-.18,z+.18,deck,deck+.13,module=.65)

        bottom = deck+.13
        rise = self.h*.12*self.vary('cap-rise', .13)
        eave = self.h-rise
        radius = min(x,z)*.95
        count = 4*ceil(tau*radius/.95)
        hoops = ceil((eave-bottom)/.71)

        def sector(role, i, profile, **params):
            self.mesh(role, hull([(r*cos(tau*j/count),y,r*sin(tau*j/count))
                                  for y,r in profile for j in (i,i+1)]), **params)

        for i in range(count):
            tint = self.pick(f'stave:{i}', (-12,-5,0,4,9))
            self.PALETTE['stave'] = (*(c+tint for c in wood),255)
            sector('stave', i, [(y,r) for y in (bottom,eave) for r in (radius-.075,radius)], stave=i)
            for band in range(hoops+1):
                y = bottom+.10+(eave-bottom-.22)*band/hoops
                sector('hoop', i, [(a,r) for a in (y-.036,y+.036) for r in (radius-.013,radius+.038)], band=band)
            sector('roof', i, [(eave,radius+.19),(eave-.07,radius+.19),
                               (self.h,0.),(self.h-.07,0.)])
            if i%4 == 0:
                t = tau*i/count
                timber('rib', (radius*cos(t),eave-.12,radius*sin(t)), (0.,self.h-.16,0.), .12)
        timber('spout', (0.,bottom+.27,-radius+.04), (0.,bottom+.27,-radius-.23), .25)
        timber('spout', (0.,bottom+.27,-radius-.23), (0.,bottom-1.06,-radius-.40), .21)
        return self.document(dict(trestle_tiers=tiers, staves=count, hoops=hoops+1))


def build_document(request):
    return RailWaterTower(request).compose()


def rule_checks(document, _form):
    tower = RailWaterTower(document.request)
    _, tiers = layout(tower.h)
    cross = tower.line('trestle-bracing') == BRACING[0]
    expected = Counter((face,tier,direction) for face in range(4) for tier in range(tiers)
                       for direction in ((0,1) if cross else ((face+tier)%2,)))
    braces = [p for p in document.placements if p.role == 'brace']
    actual = Counter(tuple(p.parameters.get(k) for k in ('face','tier','direction')) for p in braces)
    yield ('complete_bracing', actual == expected, 'Each trestle face and tier is braced.',
           'Trestle bracing is incomplete or duplicated.', [])
