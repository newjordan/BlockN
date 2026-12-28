"""Boyko-inspired Carpathian tripartite log church with stepped tent roofs."""
from collections import Counter
from math import ceil
import sys

from .historic import Composer, _bond, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('boyko', '1.0.0', 'Boyko Tripartite Church Architect')
PRODUCT = STYLE = 'boyko-tripartite-church'
SIZE = dict(width=(6., 11.), height=(8., 15.), depth=(12., 23.))
PROFILES = ('three-nave-tiers', 'four-nave-tiers')
VARIANTS = ('silver-fir-and-slate-grey', 'tarred-fir-and-umber')
KINDS = dict(sill='foundation', log='wall', frame='beam', glass='window',
             collar='wall', shingle='roof', rafter='beam')
DEFAULT_SUBSTANCE = 'softwood'
SUBSTANCES = dict(sill='granite', glass='window-glass')
FORMS = {PRODUCT: form(PRODUCT, 'Three axial log chambers under independently stepped shingle tents.',
                       (8., 11., 16.), VARIANTS, KINDS, size=SIZE, lines={'tents': PROFILES})}
PORTAL, HEAD = .59, 2.15


class Boyko(Composer):
    module = sys.modules[__name__]
    SIZE = (6., 23.)

    def layout(self):
        w, h, d = (number(v, key, *SIZE[key]) for key, v in zip(SIZE, (self.w, self.h, self.d)))
        end = d/2
        seam = d*.19*self.vary('nave-length', .12)
        count = 3 + (verse(self.request)['tents'] == PROFILES[1])
        return [('vestibule', -.36*w, -end, -seam, 2.85, h*.70, 2),
                ('nave', -.5*w, -seam, seam, 3.6, h, count),
                ('sanctuary', -.33*w, seam, end, 2.85, h*.63, 2)]

    def compose(self):
        dark = self.variant == VARIANTS[1]
        self.PALETTE = dict(log=(87, 62, 44, 255) if dark else (154, 137, 114, 255),
                            shingle=(100, 70, 49, 255) if dark else (96, 106, 111, 255),
                            sill=(144, 140, 128, 255), frame=(131, 88, 54, 255),
                            glass=(116, 157, 164, 205))
        self.PALETTE.update(collar=self.PALETTE['log'], rafter=self.PALETTE['frame'])
        for name, edge, start, stop, eave, peak, tiers in self.layout():
            wall = -edge
            z0, z1 = start, stop
            tags = dict(chamber=name)
            for sign in (-1, 1):
                cross = sign*(wall-.10)
                a, b = cross-.10, cross+.10
                for u, v in _bond(z0, z1, ceil((z1-z0)/1.4), False):
                    self.member('sill', a, b, 0, .24, u, v, **tags)
                count = ceil((z1-z0)/(2.65*self.vary('window-spacing', .09)))
                stations = [(u+v)/2 for u,v in _bond(z0, z1, count, False)]
                for low, high in ((.24, 1.18), (1.18, 1.98), (1.98, eave)):
                    cuts = [z0, *(v for s in stations for v in (s-.23, s+.23)), z1] if low == 1.18 else [z0, z1]
                    for u,v in zip(cuts[::2], cuts[1::2]):
                        for y,t in _bond(low, high, ceil((high-low)/.21), False):
                            self.member('log', a,b,y+.003,t,u,v, **tags)
                for s in stations:
                    self.member('glass', cross-.015,cross+.015,1.18,1.98,s-.23,s+.23, **tags)
                    for u,v in ((s-.29,s-.23), (s+.23,s+.29)):
                        self.member('frame', a,b,1.14,2.02,u,v, **tags)
            # One wall per partition; the nave owns both shared walls.
            ends = (z0+.10,) if name == 'vestibule' else ((z1-.10,) if name == 'sanctuary' else (z0+.10,z1-.10))
            for z in ends:
                opened = name != 'sanctuary'
                spans = [(-wall, -PORTAL), (PORTAL, wall)] if opened else [(-wall,wall)]
                for a,b in spans:
                    for u, v in _bond(a, b, ceil((b-a)/1.4), False):
                        self.member('sill',u,v,0,.24,z-.10,z+.10, **tags)
                for lo,hi in ((.24,HEAD),(HEAD,eave)):
                    for a,b in spans if hi == HEAD else [(-wall,wall)]:
                        for y,t in _bond(lo,hi,ceil((hi-lo)/.21),False):
                            self.member('log',a,b,y+.003,t,z-.10,z+.10, **tags)
                if opened:
                    trim = .10 if name == 'vestibule' else .14
                    for a,b in ((-PORTAL-.10,-PORTAL),(PORTAL,PORTAL+.10)):
                        self.member('frame',a,b,0,HEAD,z-trim,z+trim, **tags)
                    self.member('frame',-PORTAL,PORTAL,HEAD,HEAD+.14,z-trim,z+trim, portal=True, **tags)
            center = (start+stop)/2
            x = -edge
            half = (stop-start)/2
            lift = (peak-eave)/tiers
            for i in range(tiers):
                y = eave+i*lift
                final = i == tiers-1
                top = peak if final else y+lift*.76
                outer = [(-x,y,center-half),(x,y,center-half),(x,y,center+half),(-x,y,center+half)]
                inner = [(u*.51,top,center+(z-center)*.51) for u,_,z in outer]
                for j in range(4):
                    k = (j+1)%4
                    self.roof_plane('shingle', [outer[j],outer[k],*([(0,peak,center)] if final else [inner[k],inner[j]])],
                                    thickness=.026, course=.33, piece=.29, rafter='rafter',
                                    spacing=.76, section=(.075,.12), tier=i, face=j, **tags)
                if not final:
                    # A recessed log drum stands on the head of each skirt.
                    ix, iz = x*.51, half*.51
                    for a,b,c,d in ((-ix,ix,-iz,-iz+.08),(-ix,ix,iz-.08,iz),
                                      (-ix,-ix+.08,-iz+.08,iz-.08),(ix-.08,ix,-iz+.08,iz-.08)):
                        for u,v in _bond(top,y+lift,2,False):
                            self.member('collar',a,b,u,v,center+c,center+d,tier=i, **tags)
                    x *= .59
                    half *= .59
        return self.document({'chambers': 3, 'clear_portal': [2*PORTAL, HEAD]})


def build_document(request):
    return Boyko(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    expected = {(name,i,j) for name,_,_,_,_,_,tiers in Boyko(document.request).layout()
                for i in range(tiers) for j in range(4)}
    found = {(p.parameters['chamber'],p.parameters['tier'],p.parameters['face'])
             for p in document.placements if p.role == 'shingle'}
    yield ('complete_tents', expected == found, 'Each chamber has every prescribed tier and slope.',
           'A chamber is missing a tent slope or has an unexpected tier.', [])
    portals = [p for p in document.placements if p.parameters.get('portal')]
    complete = Counter(p.parameters['chamber'] for p in portals) == {'vestibule': 1, 'nave': 2}
    blocked = [p.id for p in document.placements if p.role != 'rafter'
               and any(abs(p.position[2]-q.position[2]) < p.dimensions[2]/2+.10-1e-7 for q in portals)
               and abs(p.position[0])-p.dimensions[0]/2 < PORTAL-1e-7
               and p.position[1]-p.dimensions[1]/2 < HEAD-1e-7]
    yield ('clear_axial_portals', complete and not blocked, 'Three portals connect the axial chambers.',
           'An axial portal is missing or obstructed.', blocked)
