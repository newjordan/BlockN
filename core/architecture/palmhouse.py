"""Victorian curvilinear glasshouse: repeated iron ribs and small glazing lights."""
from collections import Counter
from math import ceil, cos, pi, sin
import sys

from .historic import Composer, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('palmhouse', '1.0.0', 'Victorian Palm House Architect')
PRODUCT = STYLE = 'victorian-curvilinear-palm-house'
SIZE = dict(width=(6, 14), height=(5, 10), depth=(7, 28))
VARIANTS = ('garden-green-and-red-brick', 'ivory-and-buff-brick')
PROFILES = ('high-barrel', 'low-barrel')
KINDS = dict(plinth='wall', post='column', rib='beam', glazing_bar='beam',
             side_light='window', roof_light='window', end_light='window', lintel='beam')
DEFAULT_SUBSTANCE = 'wrought-iron'
SUBSTANCES = dict(plinth='fired-clay-brick', post='cast-iron', side_light='window-glass',
                  roof_light='window-glass', end_light='window-glass')
FORMS = {PRODUCT: form(PRODUCT, 'Curved iron-and-glass hall on a low brick plinth.',
                       (10, 7, 15), VARIANTS, KINDS, size=SIZE,
                       lines={'barrel': PROFILES}, clear_entry=(1.5, 2.25))}
SILL, ENTRY, HEAD = .48, .75, 2.25


class PalmHouse(Composer):
    module = sys.modules[__name__]
    SIZE = (5, 28)

    def layout(self):
        w, h, d = (number(v, key, *SIZE[key]) for key, v in zip(SIZE, (self.w, self.h, self.d)))
        high = verse(self.request)['barrel'] == PROFILES[0]
        spring = h-min(h-2.75, w*(.36 if high else .23)*self.vary('vault-rise', .09))
        bays = ceil((d-.16)/(1.8*self.vary('iron-bay', .10)))
        frames = [(-d/2+.08)+(d-.16)*i/bays for i in range(bays+1)]
        half = w/2-.07
        rings = ceil(pi*max(half,h-spring)/1.5)
        arc = [(half*sin(k*pi/(2*rings)), spring+(h-spring)*cos(k*pi/(2*rings)))
               for k in range(-rings,rings+1)]
        return spring, frames, arc

    def compose(self):
        spring, frames, arc = self.layout()
        green = self.variant == VARIANTS[0]
        iron = (43,77,63,255) if green else (224,216,186,255)
        self.PALETTE = dict.fromkeys(KINDS, iron)
        self.PALETTE.update(plinth=(147,79,60,255) if green else (178,147,108,255),
                            side_light=(165,205,198,125), roof_light=(179,214,208,125),
                            end_light=(165,205,198,125))
        half = arc[-1][0]

        def profile(role, points, thickness, z, **tags):
            self.mesh(role, oriented_profile(points, thickness, 'x', 0, z), **tags)

        def rectangular_lights(role, a, b, bottom, top, cross, axis, **tags):
            rows = ceil((top-bottom)/.95)
            for i in range(rows):
                lo, hi = (bottom+(top-bottom)*j/rows for j in (i,i+1))
                c,d = cross-.014,cross+.014
                bounds = (a,b,lo,hi,c,d) if axis == 'x' else (c,d,lo,hi,a,b)
                self.member(role,*bounds,**tags)
                if i:
                    c,d = cross-.027,cross+.027
                    bar = (a,b,lo-.018,lo+.018,c,d) if axis == 'x' else (c,d,lo-.018,lo+.018,a,b)
                    self.member('glazing_bar',*bar)

        for i,z in enumerate(frames):
            for x in (-half,half):
                self.member('post', x-.07,x+.07,SILL,spring,z-.07,z+.07,frame=i)
            for j,((a,y),(b,t)) in enumerate(zip(arc,arc[1:])):
                profile('rib', [(a,y-.13),(b,t-.13),(b,t),(a,y)],.11,z,frame=i,panel=j)
        for i,(a,b) in enumerate(zip(frames,frames[1:])):
            m = (a+b)/2
            for x in (-half,half):
                self.ashlar('plinth',(x,SILL/2,m),(.14,SILL,b-a),axis='z')
                self.member('glazing_bar',x-.025,x+.025,SILL,spring,m-.022,m+.022)
                for j,(p,q) in enumerate(((a,m),(m,b))):
                    rectangular_lights('side_light',p,q,SILL,spring,x,'z',bay=i,light=j)
            for j,((x,y),(u,v)) in enumerate(zip(arc,arc[1:])):
                profile('glazing_bar', [(x,y-.035),(u,v-.035),(u,v),(x,y)], .045,m)
                for k,(p,q) in enumerate(((a,m),(m,b))):
                    profile('roof_light',[(x,y-.028),(u,v-.028),(u,v),(x,y)],q-p-.024,(p+q)/2,
                            bay=i,panel=j,light=k)
            for x,y in arc:
                self.member('glazing_bar',x-.022,x+.022,y-.08,y,a,b)

        for end,z in enumerate((frames[0],frames[-1])):
            spans = ((-half,-ENTRY),(ENTRY,half)) if end == 0 else ((-half,half),)
            for a,b in spans:
                self.ashlar('plinth',((a+b)/2,SILL/2,z),(b-a,SILL,.16),axis='x')
                count = ceil((b-a)/.72)
                for i in range(count):
                    p,q = (a+(b-a)*j/count for j in (i,i+1))
                    rectangular_lights('end_light',p,q,SILL,spring,z,'x')
                    if i:
                        self.member('glazing_bar',p-.024,p+.024,SILL,spring,z-.025,z+.025)
            self.member('glazing_bar',-half,half,spring-.024,spring,z-.035,z+.035)
            for (a,y),(b,t) in zip(arc,arc[1:]):
                # Intersect horizontal glazing courses with this linear roof segment.
                top = max(y,t)
                rows = ceil((top-spring)/.95)
                for i in range(rows):
                    lo,hi = spring+.95*i,min(top,spring+.95*(i+1))
                    if y < lo:
                        p,q = a+(b-a)*(lo-y)/(t-y),b
                    elif t < lo:
                        p,q = a,a+(b-a)*(lo-y)/(t-y)
                    else:
                        p,q = a,b
                    def roof(x):
                        return y+(t-y)*(x-a)/(b-a)
                    xs = [p,q]
                    if min(roof(p),roof(q))+1e-8 < hi < max(roof(p),roof(q))-1e-8:
                        xs.insert(1,a+(b-a)*(hi-y)/(t-y))
                    pts = [(p,lo),(q,lo)] + [(x,min(hi,roof(x))) for x in reversed(xs) if roof(x)>lo+1e-8]
                    profile('end_light',pts,.028,z)
                    if i:
                        self.member('glazing_bar',p,q,lo-.018,lo+.018,z-.025,z+.025)
                if y > spring+1e-8:
                    self.member('glazing_bar',a-.024,a+.024,spring,y,z-.025,z+.025)
            if end == 0:
                for a,b in ((-ENTRY-.07,-ENTRY),(ENTRY,ENTRY+.07)):
                    self.member('post',a,b,0,spring,z-.04,z+.04)
                self.member('lintel',-ENTRY-.07,ENTRY+.07,HEAD,HEAD+.09,z-.045,z+.045)
                rectangular_lights('end_light',-ENTRY,ENTRY,HEAD+.09,spring,z,'x')
        return self.document(dict(barrel=verse(self.request)['barrel'], bays=len(frames)-1,
                                  spring_height=spring, entry_width=2*ENTRY))


def build_document(request):
    return PalmHouse(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {DEFAULT_SUBSTANCE, *SUBSTANCES.values()}


def rule_checks(document, form):
    _, frames, arc = PalmHouse(document.request).layout()
    placements = document.placements
    for role, keys, expected in (
            ('rib', ('frame','panel'), ((i,j) for i in range(len(frames)) for j in range(len(arc)-1))),
            ('roof_light', ('bay','panel','light'),
             ((i,j,k) for i in range(len(frames)-1) for j in range(len(arc)-1) for k in range(2)))):
        observed = Counter(tuple(p.parameters.get(key) for key in keys) for p in placements if p.role == role)
        yield (f'palmhouse_{role}_grid', observed == Counter(expected),
               f'Every {role} grid position has one member.', f'The {role} grid is incomplete or duplicated.', [])
    blocked = [p.id for p in placements if all(c+s/2 > a+1e-6 and c-s/2 < b-1e-6
               for c,s,a,b in zip(p.position,p.dimensions,(-ENTRY,0,frames[0]-.04),
                                                          (ENTRY,HEAD,frames[0]+.04)))]
    yield ('palmhouse_entry', not blocked, 'The central entry is clear.', 'The central entry is blocked.', blocked)
