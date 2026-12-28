"""Roman bath heating system shown as a longitudinal architectural cutaway."""
import math
import sys
from collections import Counter

from .historic import Composer, _bond, number
from .schema import ArchitectInfo
from .sonnet import form, roll

ARCHITECT = ArchitectInfo('hypocaust', '1.0.0', 'Roman Hypocaust Bath Architect')
PRODUCT = STYLE = 'roman-hypocaust-bath'
SIZE = {'width': (5, 9), 'height': (4, 7), 'depth': (7, 16)}
VARIANTS = ('red-brick-and-marble', 'buff-brick-and-limestone')
KINDS = dict(base='floor', pila='wall', cap='floor', slab='floor', finish='floor',
             wall='wall', flue='wall', lintel='beam')
DEFAULT_SUBSTANCE = 'fired-clay-brick'
SUBSTANCES = dict(base='limestone', finish='marble', flue='terracotta', lintel='limestone')
FORMS = {PRODUCT: form(PRODUCT, 'Cutaway Roman heated bath with pilae and open wall flues.',
                      (6.4, 4.8, 10.2), VARIANTS, KINDS, lines={}, size=SIZE)}


class Bath(Composer):
    module = sys.modules[__name__]
    SIZE = (4, 16)

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        pitch = .78*self.vary('pila-spacing', .08)
        nx, nz = (2*math.ceil(span/(2*pitch)) for span in (self.w, self.d))
        return nx, nz, .83*self.vary('underfloor-height', .09)

    def substance(self, role, kind):
        if role == 'finish' and self.variant == VARIANTS[1]:
            return 'limestone'
        return super().substance(role, kind)

    def compose(self):
        nx, nz, spring = self.layout()
        x, z = self.w/2, self.d/2
        self.PALETTE = dict(wall=(174,137,96,255) if self.variant == VARIANTS[1] else (151,76,55,255),
                            floor=(193,177,150,255), beam=(176,162,140,255))
        gx = [-x+self.w*i/nx for i in range(nx+1)]
        gz = [-z+self.d*i/nz for i in range(nz+1)]
        for i, (a,b) in enumerate(zip(gx,gx[1:])):
            for j, (c,d) in enumerate(zip(gz,gz[1:])):
                self.member('base',a,b,0,.15,c,d)
                if i < nx//2:  # Exposed half shows the pilae in section.
                    continue
                q = (c+d)/2
                panels = ((a,b,c,d),) if i < nx-1 else (
                    (a,x-.455,c,d), (x-.29,x,c,d),
                    (x-.455,x-.29,c,q-.095), (x-.455,x-.29,q+.095,d),
                )
                for l,r,f,g in panels:
                    self.member('slab',l,r,spring,spring+.14,f,g)
                    self.member('finish',l,r,spring+.14,spring+.18,f,g)
        for i, at in enumerate(gx):
            for j, along in enumerate(gz):
                if j == 0 and i == nx//2:  # Furnace throat on the centerline.
                    continue
                a,b = max(-x,at-.14),min(x,at+.14)
                c,d = max(-z,along-.14),min(z,along+.14)
                for lo,hi in _bond(.15,spring-.09,math.ceil((spring-.24)/.07),False):
                    self.member('pila',a,b,lo,hi,c,d)
                self.member('cap',max(-x,at-.21),min(x,at+.21),spring-.09,spring,
                            max(-z,along-.21),min(z,along+.21),column=i,row=j)
        # The surviving side wall carries hollow ceramic box-flue risers.
        for row,(lo,hi) in enumerate(_bond(spring+.18,self.h,math.ceil((self.h-spring-.18)/.14),False)):
            for a,b in _bond(-z,z,math.ceil(self.d/.42),row%2):
                self.member('wall',x-.29,x,lo,hi,a,b)
        for j,(c,d) in enumerate(zip(gz,gz[1:])):
            q = (c+d)/2
            for lo,hi in _bond(spring+.18,self.h,math.ceil((self.h-spring-.18)/.31),False):
                for a,b in ((q-.13,q-.095),(q+.095,q+.13)):
                    self.member('flue',x-.49,x-.29,lo,hi,a,b,lane=j)
                self.member('flue',x-.49,x-.455,lo,hi,q-.095,q+.095,lane=j)
        self.member('lintel',-.52,.52,spring-.09,spring,-z,-z+.25)
        return self.document({'pila_grid': [nx+1,nz+1], 'flue_lanes': nz, 'cutaway': True})


def substances_for(form):
    return {DEFAULT_SUBSTANCE, *SUBSTANCES.values()}


def build_document(request):
    return Bath(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    bath = Bath(document.request)
    nx,nz,spring = bath.layout()
    caps = [p for p in document.placements if p.role == 'cap']
    expected = Counter((i,j) for i in range(nx+1) for j in range(nz+1) if (i,j) != (nx//2,0))
    actual = Counter()
    x,z = bath.w/2,bath.d/2
    for p in caps:
        i,j = (p.parameters.get(key) for key in ('column','row'))
        if (i,j) not in expected:
            continue
        a,b = -x+bath.w*i/nx,-z+bath.d*j/nz
        position = ((max(-x,a-.21)+min(x,a+.21))/2, spring-.045,
                    (max(-z,b-.21)+min(z,b+.21))/2)
        if all(abs(u-v) < 1e-6 for u,v in zip(position,p.position)):
            actual[i,j] += 1
    yield ('pila_grid',actual == expected,'All pila caps are in their bearing positions.',
           'A pila cap is missing, repeated, or displaced.',[p.id for p in caps])
    probes = [(0,.38,-z+.13,.36,.20,.12)]
    probes += [(x-.37,(.4+bath.h)/2,-z+(j+.5)*bath.d/nz,.07,(bath.h-.4)/2,.085)
               for j in range(nz)]
    blocked = [p.id for p in document.placements if any(
        all(abs(v-c) < h+w/2-1e-6 for v,c,h,w in zip(p.position,q[:3],q[3:],p.dimensions))
        for q in probes)]
    yield ('heat_passages',not blocked,'The furnace throat and flue cores remain open.',
           'A furnace throat or flue core is blocked.',blocked)
