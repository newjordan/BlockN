"""Musgum-inspired earthen shell: a hollow profile with relief ribs and a crown vent."""
from functools import cached_property
from math import asin, ceil, cos, pi, sin, sqrt, tau
import sys

import numpy as np

from .historic import Composer, number, sector_mesh
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('musgum', '1.0.0', 'Musgum Earthen Shell Architect')
PRODUCT = STYLE = 'musgum-ribbed-shell-house'
SIZE = dict(width=(4., 7.), height=(5., 9.), depth=(4., 7.))
PROFILES = ('spaced-ribs', 'close-ribs')
VARIANTS = ('golden-earth', 'red-earth')
KINDS = dict(foot='wall', shell='wall', rib='wall', vent_lip='roof')
DEFAULT_SUBSTANCE = 'earth-fill'
FORMS = {PRODUCT: form(PRODUCT, 'Musgum-inspired earthen dwelling with a ribbed shell and open crown.',
                       (6., 7.5, 6.), VARIANTS, KINDS, size=SIZE,
                       ratios={'depth/width': (1, 1)}, lines={'rib-spacing': PROFILES})}
FOOT = .22
SPRING = 1.58
HEAD = 2.06
DOOR = pi/4
LIP = .13
VENT = .21


class ShellHouse(Composer):
    module = sys.modules[__name__]
    SIZE = (4., 9.)

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        self.ratio(self.d/self.w, 'depth/width', 1, 1)
        spacing = (.88 if verse(self.request)['rib-spacing'] == PROFILES[0] else .58)
        count = 4*ceil(tau*(self.w/2-.14)/(4*spacing))
        ribs = [(i+.5)*tau/count for i in range(count)]
        top = self.h-LIP
        edges = [0., FOOT]
        for a,b in ((FOOT,SPRING),(SPRING,HEAD),(HEAD,top)):
            n = ceil((b-a)/.24)
            edges.extend(a+(b-a)*i/n for i in range(1,n))
            edges.append(b)
        return edges, ribs, 4*ceil(tau*self.w/2/(4*.62))

    @cached_property
    def exponent(self):
        return .63*self.vary('shell-profile', .13)

    def radius(self, y):
        t = max(0., (y-FOOT)/(self.h-LIP-FOOT))
        outer = .36+(self.w/2-.50)*max(0.,1-t*t)**self.exponent
        thickness = .34-.19*t
        return outer, outer-thickness

    def door_angle(self, y):
        # Preserve a human-scale chord despite changes in shell radius.
        u = min(1., max(0., (y-SPRING)/(HEAD-SPRING)))
        half = .48*sqrt(1-u*u)
        return asin(half/self.radius(y)[1])

    @staticmethod
    def sector(a, b, y0, y1, r0, r1, top_angles=None):
        mesh = sector_mesh(0,0,r0[1],r0[0],a,b,y0,y1,r1[1],r1[0])
        if top_angles is not None:
            # Retarget just the upper section so the portal follows its curved head.
            lo,hi = top_angles
            for i, theta in enumerate(np.linspace(lo,hi,3)):
                for k, r in enumerate(r1):
                    mesh.vertices[6+2*i+k] = (r*cos(theta), y1, r*sin(theta))
        return mesh

    def envelope(self):
        edges, _, count = self.layout()
        quarter = count//4
        for row,(y0,y1) in enumerate(zip(edges,edges[1:])):
            r0,r1 = self.radius(y0),self.radius(y1)
            role = 'foot' if row == 0 else 'shell'
            if row == 0:
                r0 = (self.w/2, r0[1])
            # Subdivide the portal quadrant on each side of the opening. Across
            # the remainder of the shell, every course shares its angular grid.
            for i in range(quarter,count):
                yield role, row, i, self.sector(i*tau/count,(i+1)*tau/count,y0,y1,r0,r1)
            for side in range(2):
                a0,a1 = self.door_angle(y0),self.door_angle(y1)
                ends = ((0.,DOOR-a0,0.,DOOR-a1) if side == 0 else
                        (DOOR+a0,pi/2,DOOR+a1,pi/2))
                lo,hi,lt,ht = ends
                n = ceil(quarter/2)
                for j in range(n):
                    f,g = j/n,(j+1)/n
                    yield role, row, count+side*n+j, self.sector(
                        lo+(hi-lo)*f,lo+(hi-lo)*g,y0,y1,r0,r1,
                        (lt+(ht-lt)*f,lt+(ht-lt)*g))

    def details(self):
        edges,ribs,_ = self.layout()
        half = .061/(self.w/2-.14)
        portal = self.door_angle(SPRING)+half
        for row,(y0,y1) in enumerate(zip(edges[1:-1],edges[2:]),1):
            # Scalloped relief left by successive lifts, keyed into the shell.
            ym = (y0+y1)/2
            for index,angle in enumerate(ribs):
                near_door = abs(angle-DOOR) < portal
                if near_door and y0 < HEAD:
                    continue
                for part,(a,b) in enumerate(((y0,ym),(ym,y1))):
                    r,s = self.radius(a)[0],self.radius(b)[0]
                    pr,ps = ((.061,.132) if part == 0 else (.132,.061))
                    if near_door and y0 == HEAD and part == 0:
                        pr = 0.
                    yield ('rib',row,2*index+part,self.sector(angle-half,angle+half,a,b,
                                                            (r+pr,r-.025),(s+ps,s-.025)))
        for i in range(12):
            yield ('vent_lip',0,i,self.sector(i*tau/12,(i+1)*tau/12,self.h-LIP,self.h,
                                              (.39,VENT),(.34,VENT)))

    def compose(self):
        earth = (172,115,74) if self.variant == VARIANTS[0] else (146,81,59)
        colors = dict(foot=-15,shell=0,rib=12,vent_lip=6)
        for pieces in (self.envelope(), self.details()):
            for role,row,index,mesh in pieces:
                tone = colors[role]+(row*7 % 5)-2
                self.PALETTE[role] = tuple(c+tone for c in earth)+(255,)
                self.mesh(role,mesh,lift=row,segment=index,construction='hand-laid earthen lifts')
        edges,ribs,_ = self.layout()
        return self.document(dict(lifts=len(edges)-1, ribs=len(ribs), crown_clear_diameter=2*VENT))


def build_document(request):
    return ShellHouse(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    house = ShellHouse(document.request)
    # Compare the portal's cut pieces, relief strips and vent collar against
    # their geometric seats. The lower shell outside the door needs no probes.
    _,_,count = house.layout()
    expected = {(role,row,i): mesh.bounds for role,row,i,mesh in house.envelope()
                if i >= count and mesh.bounds[0,1] < HEAD}
    expected.update({(role,row,i): mesh.bounds for role,row,i,mesh in house.details()})
    bad,seen = [],set()
    for p in document.placements:
        row,i = (p.parameters.get(k) for k in ('lift','segment'))
        key = p.role,row,i
        if key not in expected:
            if p.role in ('rib','vent_lip'):
                bad.append(p.id)
            continue
        center,half = np.asarray(p.position),np.asarray(p.dimensions)/2
        if key in seen or not np.allclose([center-half,center+half],expected[key],atol=1e-6,rtol=0):
            bad.append(p.id)
        seen.add(key)
    yield ('fitted_profile', seen == expected.keys() and not bad,
           'Portal cuts, relief ribs and crown collar sit on their intended lifts.',
           'A portal, rib or crown piece is missing or displaced.', bad)
    blocked = []
    for p in document.placements:
        x,y,z = p.position
        dx,dy,dz = (v/2 for v in p.dimensions)
        if y+dy > house.h-LIP+.001 and abs(x) < dx+.09 and abs(z) < dz+.09:
            blocked.append(p.id)
    yield ('open_crown', not blocked, 'The crown vent remains open.', 'The crown vent is blocked.', blocked)
