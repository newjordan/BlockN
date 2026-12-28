"""Adriatic timber fishing stage with a suspended, open-mesh lift net."""
from math import ceil
import sys

import trimesh

from .historic import Composer, _bond, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('trabucco', '1.0.0', 'Adriatic Trabucco Architect')
PRODUCT = STYLE = 'adriatic-trabucco-fishing-stage'
SIZE = dict(width=(5., 10.), height=(5., 8.), depth=(9., 14.))
VARIANTS = ('silver-pine-hemp', 'tarred-pine-light-hemp')
PROFILES = ('shallow-net', 'deep-net')
KINDS = dict(pile='column', cap='beam', joist='beam', brace='beam', board='floor',
             mast='column', boom='beam', stay='detail', lift='detail', twine='detail')
DEFAULT_SUBSTANCE = 'softwood'
SUBSTANCES = dict.fromkeys(('stay', 'lift', 'twine'), 'hemp-rope')
FORMS = {PRODUCT: form(PRODUCT, 'Braced Adriatic fishing platform with stayed booms and a hanging lift net.',
                       (8., 6.5, 12.), VARIANTS, KINDS, lines={'rig': PROFILES}, size=SIZE)}


class Trabucco(Composer):
    module = sys.modules[__name__]
    SIZE = (5., 14.)
    TIMBER_KINDS = frozenset({'column', 'beam', 'floor'})

    def compose(self):
        w, h, d = (number(v, key, *SIZE[key]) for key, v in zip(SIZE, (self.w, self.h, self.d)))
        back, front = -d/2, -d/2 + d*.38
        deck = h*.46
        bays = ceil((w-.36)/(2.15*self.vary('bent-spacing', .08)))
        spans = _bond(-w/2+.18, w/2-.18, bays, False)
        xs = [spans[0][0], *(b for _, b in spans)]
        aft, fore = back+.18, front-.18
        weathered = self.variant == VARIANTS[0]
        wood, plank, rope = (((118,107,91,255), (153,141,119,255), (179,150,100,255)) if weathered else
                             ((63,49,38,255), (114,80,55,255), (214,195,149,255)))
        self.PALETTE = dict.fromkeys(KINDS, wood)
        self.PALETTE.update(board=plank, **dict.fromkeys(SUBSTANCES, rope))

        for x in xs:
            for z in (aft, fore):
                self.member('pile', x-.13, x+.13, 0, deck-.39, z-.13, z+.13)
            self.member('cap', x-.12, x+.12, deck-.39, deck-.21, back+.05, front-.05)
            self.pole('brace', (x,.28,aft), (x,deck-.43,fore), .057)
        for i,(a,b) in enumerate(spans):
            lo = -w/2 if i == 0 else a
            hi = w/2 if i == bays-1 else b
            for z in (aft,(aft+fore)/2,fore):
                self.member('joist', a-.10,b+.10,deck-.21,deck-.05,z-.07,z+.07)
            for z in (aft,fore):
                self.pole('brace', (a,.28,z), (b,deck-.43,z), .052)
            for u,v in _bond(lo,hi,ceil((hi-lo)/.21),False):
                self.member('board',u,v if i == bays-1 and v == hi else v-.004,deck-.05,deck,back,front)

        half = w*.39
        near, far = front+.46, d/2-.014
        # The rear edge rises slightly toward the hauling station. The four
        # corners stay fixed while the center drops with the loaded-net profile.
        net_y = deck*.68
        sag = (.38 if verse(self.request)['rig'] == PROFILES[0] else .86)*self.vary('net-sag', .10)

        def net(u, v):
            return (half*u, net_y+.17*(1-v)-sag*(1-u*u)*4*v*(1-v), near+(far-near)*v)

        for sign, x in ((-1,xs[0]), (1,xs[-1])):
            head = (x,h-.12,fore)
            self.member('mast',x-.12,x+.12,deck-.39,h,fore-.12,fore+.12,side=sign)
            tip = (sign*half,h*.77,far-.12)
            self.pole('boom',(x,deck+.18,fore),tip,.085,side=sign)
            self.pole('stay',head,tip,.018,side=sign,attachment='boom')
            self.pole('stay',head,(x,deck-.17,aft),.018,side=sign,attachment='deck')
            self.pole('lift',tip,net(sign,1),.014,side=sign,corner='outer')
            self.pole('lift',head,net(sign,0),.014,side=sign,corner='inner')

        across, along = ceil(2*half/.52), ceil((far-near)/.52)
        for i in range(across+1):
            for j in range(along+1):
                u,v = -1+2*i/across,j/along
                if i < across:
                    self.pole('twine',net(u,v),net(-1+2*(i+1)/across,v),.014 if j in (0,along) else .008)
                if j < along:
                    self.pole('twine',net(u,v),net(u,(j+1)/along),.014 if i in (0,across) else .008)
        return self.document(dict(bays=bays, net_cells=[across,along], net_sag=sag))

    def pole(self, role, a, b, radius, **params):
        self.mesh(role, trimesh.creation.cylinder(radius, sections=6, segment=(a,b)), **params)


def build_document(request):
    return Trabucco(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    # Compare physical rigging and mesh geometry, not just their part counts.
    roles = frozenset({'mast','boom','stay','lift','twine'})

    def signature(p):
        return (p.role,p.position,p.dimensions,p.parameters.get('vertices'),p.parameters.get('faces'))

    expected = {p.id: signature(p) for p in Trabucco(document.request).compose().placements if p.role in roles}
    actual = {p.id: signature(p) for p in document.placements if p.role in roles}
    bad = sorted(pid for pid in expected.keys() | actual.keys() if expected.get(pid) != actual.get(pid))
    yield ('lift_net_rig', not bad, 'Stayed booms and four lift lines hold an open net.',
           'A rig or net member is missing or displaced.', bad)
