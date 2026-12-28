"""Central Javanese joglo pendopo: four main posts carry a steep central roof."""
from math import ceil
import sys

from .historic import Composer, hull, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('joglo', '1.0.0', 'Javanese Joglo Pendopo Architect')
PRODUCT = STYLE = 'javanese-joglo-pendopo'
SIZE = dict(width=(7., 12.), height=(5.5, 8.), depth=(8., 15.))
VARIANTS = ('dark-timber-and-terracotta', 'honey-timber-and-smoked-tile')
PROFILES = ('three-tier', 'five-tier')
KINDS = dict(plinth='foundation', paving='floor', foot='foundation', post='column',
             plate='beam', tier='beam', hip='beam', rafter='beam', tile='roof', ridge='roof')
FORMS = {PRODUCT: form(PRODUCT, 'Open Central Javanese reception pavilion with four principal posts and a two-pitch hipped roof.',
                       (9., 6.6, 11.), VARIANTS, KINDS, size=SIZE,
                       lines={'beam-stack': PROFILES})}


def corners(x, y, z):
    return [(-x,y,-z), (x,y,-z), (x,y,z), (-x,y,z)]


class Joglo(Composer):
    module = sys.modules[__name__]
    SIZE = (5.5, 15.)
    TIMBER_KINDS = frozenset({'beam', 'column'})

    def substance(self, role, kind):
        if role in ('plinth', 'foot', 'paving'):
            return 'basalt'
        if kind == 'roof':
            return 'clay-roof-tile'
        return 'hardwood'

    def ring(self, role, x, z, bottom, top, section, **params):
        for s in (-1, 1):
            self.member(role, -x, x, bottom, top, s*z-section/2, s*z+section/2, **params)
            self.member(role, s*x-section/2, s*x+section/2, bottom, top,
                        -z+section/2, z-section/2, **params)

    def compose(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        dark = self.variant == VARIANTS[0]
        self.PALETTE = dict.fromkeys(KINDS, (89, 54, 32, 255) if dark else (155, 109, 63, 255))
        self.PALETTE.update(plinth=(97, 91, 83, 255), paving=(141, 133, 119, 255),
                            foot=(91, 89, 85, 255), tile=(157, 72, 45, 255) if dark else (71, 66, 63, 255),
                            ridge=(119, 55, 36, 255) if dark else (59, 53, 50, 255))
        x, z = self.w/2, self.d/2
        inner_x = min(2.32, x*.51)*self.vary('core-span', .045)
        inner_z = min(3.02, z*.57)*self.vary('core-length', .045)
        rise = min((self.h-3.18)*.72, 1.14*inner_x)
        top = self.h-.085
        shoulder = top-rise
        eave = shoulder-.24*max(x-inner_x, z-inner_z)
        # Principal posts stand under the stepped beam stack, not at the eaves.
        tiers = 3 if verse(self.request)['beam-stack'] == PROFILES[0] else 5
        tier_base = shoulder-.19-tiers*.095
        cx, cz = inner_x-.32, inner_z-.32
        inset = .67/min(x-inner_x, z-inner_z)
        px, pz = x-inset*(x-inner_x), z-inset*(z-inner_z)
        edge_y = eave+inset*(shoulder-eave)
        perimeter_top = edge_y-.16
        self.ashlar('plinth', (0,.15,0), (self.w-.66,.30,self.d-.66))
        nx, nz = ceil((self.w-.66)/.55), ceil((self.d-.66)/.55)
        for i in range(nx):
            for j in range(nz):
                a,b = [-x+.33+(self.w-.66)*k/nx for k in (i,i+1)]
                c,d = [-z+.33+(self.d-.66)*k/nz for k in (j,j+1)]
                self.member('paving', a+.006,b-.006,.30,.36,c+.006,d-.006)

        def post(u, v, end, principal=False):
            r = .17 if principal else .115
            f = r+.085
            self.member('foot', u-f,u+f,.36,.58,v-f,v+f, principal=principal)
            self.member('post', u-r,u+r,.58,end,v-r,v+r, principal=principal)

        for u in (-cx,cx):
            for v in (-cz,cz):
                post(u,v,tier_base,True)
        for i in range(tiers):
            over = .32*i/(tiers-1)
            y = tier_base+i*.095
            self.ring('tier',cx+over,cz+over,y,y+.095,.23,tier=i)
        for u in (-px,px):
            n = ceil(2*pz/2.9)
            for i in range(n+1):
                post(u,-pz+2*pz*i/n,perimeter_top-.18)
        for v in (-pz,pz):
            n = ceil(2*px/2.9)
            for i in range(1,n):
                post(-px+2*px*i/n,v,perimeter_top-.18)
        self.ring('plate',px,pz,perimeter_top-.18,perimeter_top,.18)

        # Both hipped tiers use straight rafters and fitted tile courses. The
        # crown has a short ridge, so its end hips are steeper than its sides.
        lower, shoulder_ring = corners(x,eave,z), corners(inner_x,shoulder,inner_z)
        ridge = inner_z*.29
        a,b = (0,top,-ridge),(0,top,ridge)
        peaks = [a,a,b,b]
        for i in range(4):
            j = (i+1)%4
            for tier, face in [('skirt',[lower[i],lower[j],shoulder_ring[j],shoulder_ring[i]]),
                               ('crown',[shoulder_ring[i],shoulder_ring[j],peaks[j]] +
                                ([peaks[i]] if peaks[i] != peaks[j] else []))]:
                self.roof_plane('tile', face, thickness=.045, course=.32, piece=.35,
                                rafter='rafter', spacing=.54, section=(.085,.16), zone=tier, side=i)
            for start,end in ((lower[i],shoulder_ring[i]), (shoulder_ring[i],peaks[i])):
                self.mesh('hip', hull([(max(-x,min(x,u+du)), y-drop, v)
                                       for u,y,v in (start,end) for du in (-.065,.065)
                                       for drop in (.07,.23)]), corner=i)
        self.member('plate', -.085,.085,top-.25,top-.10,-ridge,ridge, zone='ridge')
        n = ceil(2*ridge/.33)
        for i in range(n):
            self.mesh('ridge', hull([(u,y,v) for v in (-ridge+2*ridge*i/n,-ridge+2*ridge*(i+1)/n)
                                    for u,y in ((-.14,top-.14*rise/inner_x),
                                                (.14,top-.14*rise/inner_x),(0,self.h))]))
        return self.document(dict(principal_post_centres=[2*cx,2*cz], beam_tiers=tiers,
                                  crown_rise=rise, skirt_eave=eave, shoulder_height=shoulder,
                                  clear_central_height=tier_base-.36))


def build_document(request):
    return Joglo(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {'basalt', 'hardwood', 'clay-roof-tile'}


def rule_checks(document, form):
    expected = {p.id: p for p in build_document(document.request).placements}
    actual = {p.id: p for p in document.placements}
    bad = sorted(k for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k))
    yield ('joglo_fitted_frame', not bad and len(actual) == len(document.placements),
           'The principal frame, perimeter posts, and two roof pitches are intact.',
           'A pavilion member is missing, displaced, duplicated or changed.', bad)
