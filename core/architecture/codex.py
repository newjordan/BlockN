"""Codex — the abbey's hillside library, parchment market and deep stores."""
from math import pi, sin, cos
import numpy as np
from .galilee import WEST, barrel
from .historic import sector_mesh
from .horologium import site as clock
from .stone_routes import blocked


def site(c):
    x,z = clock(c)
    return x+36,z-10


def library(c):
    x,z = site(c)
    gold = 'pier_capital'

    def bed(part,u,v,y,w,d,h,role='transept'):
        c.ashlar(role,(x+u,c.b+y+h/2,z+v),(w,h,d),codex=part)

    def light(u,v,y,w,h,angle=pi/2,glass=True):
        c.window('clerestory_frame',x+u,c.b+y,z+v,w,h,.5,angle,glazed=glass)

    bed('link',-19.5,0,-c.b,7,3,c.b,'floor')
    bed('court',0,0,-c.b,32,6,c.b,'floor')
    bed('market',0,21,-c.b,12,36,c.b,'floor')
    barrel(c,x,z+3-WEST,36,c.b+3.6,6,4,True)
    barrel(c,x,z+3-WEST,36,c.b+21,6,7)
    light(0,3,0,12,7.6,0,False)
    light(0,3,8,12,13,0)
    bed('back',0,39,0,12,.5,7.6)
    for i in range(3):
        v = 3+12*i
        bed('terrace',0,v+6,7.6,12,12,.4+i,'floor')
        if i:
            for j in range(5):
                bed('riser',0,v-1.8+.4*j,7+i,11.6,.4,.2*(j+1),'approach_step')
    for s in (-1,1):
        # Diverging stairs share a threshold but end fourteen metres apart vertically.
        for u,n,base in [(8.5,45,0),(13.5,25,-5)]:
            for j in range(n):
                v = 3.2+.4*(j-5 if not base else n-1-j)
                h = (j+1)*.2
                bed('down' if base else 'up',s*u,v,base-.4,4,.4,h+.4,'approach_step')
                for a in (-1,1):
                    bed('cheek',s*u+1.85*a,v,base+h,.3,.4,.96,'sill')
        bed('landing',8.5*s,21,0,5,4,9,'floor')
        bed('guard',10.8*s,21,9,.4,4,1)
        bed('guard',8.5*s,22.8,9,5,.4,1)
        bed('archive',13.5*s,25,-5.4,4,24,.4,'floor')
        barrel(c,x+13.5*s,z+13-WEST,24,c.b-2,2,1.6,True)
        bed('cap',13.5*s,25,-.4,4,24,.4,'chapter_slate')
        bed('seal',13.5*s,37,-5,4,.5,5)
        for a in (-1,1):
            bed('revetment',13.5*s+2.25*a,20,-5.4,.5,34,5.4)
            for v in range(14,37,2):
                for y in (-5,-4,-3):
                    bed('coffer',13.5*s+1.6*a,v,y,.8,1.8,.74,'cloister_spur')
                    bed('lid',13.5*s+1.6*a,v,y+.74,.86,1.84,.26,gold)
        bed('bank',8.5*s,31,0,5,16,7)
        for v in range(3,40,4):
            bed('pier',6*s,v,0,.9,.9,21)
            c.spire(x+6*s,c.b+21,z+v,1,6,'pinnacle')
            if v==39:
                break
            y = 8+(v-3)//12
            light(6*s,v+2,0,4,3.6,glass=v>=25)
            bed('haunch',6*s,v+2,3.6,.65,4,y-3.6)
            light(6*s,v+2,y,4,21-y,glass=v!=19)
            bed('stall',3.5*s,v+2,0,3,1.1,.92,'cloister_spur')
            for k in range(6):
                bed('vellum',s*(2.4+.44*k),v+2,.92,.34,.8,.32,gold)
            if v in (11,19,23):
                continue
            # Folios secured to a continuous bar by sagging individual leads.
            for a in (-1,1):
                bed('standard',3.5*s+1.55*a,v+2,y,.18,1,1.65)
            bed('desk',3.5*s,v+2,y+.9,3.1,1,.16,'cloister_spur')
            bed('bar',3.5*s,v+2.4,y+1.52,3.1,.09,.09,gold)
            for j in range(6):
                u = s*(2.25+.5*j)
                bed('folio',u,v+2,y+1.06,.42,.62,.13,'ridge')
                bed('page',u,v+2,y+1.19,.36,.55,.04,gold)
                c.rib(gold,[(x+u,c.b+y+h,z+v+t) for h,t in
                            [(1.2,2.28),(1.14,2.38),(1.24,2.46),(1.56,2.4)]],.026,codex='chain')

    # Nine facets close the reading exedra; each pitch follows its own wall normal.
    step = pi/9
    r = 6*cos(step/2)
    bed('hub',0,39,0,.4,.4,10)
    for j in range(9):
        a = (j-4)*step
        light(r*sin(a),39+r*cos(a),10,12*sin(step/2),11,a)
        for k in range(20):
            for band in range(3):
                m = sector_mesh(x,z+39,max(.15,2*band),2*band+2,pi/2-a-step/2,pi/2-a+step/2,
                                c.b+k*.5,c.b+(k+1)*.5,segments=1)
                c.mesh('transept',m,codex='drum')
        for k in range(12):
            m = sector_mesh(x,z+39,max(.08,5.5-.5*k),6-.5*k,pi/2-a-step/2,
                            pi/2-a+step/2,c.b+21,c.b+21.35,segments=1)
            p = m.vertices
            p[:,1] += 9.6*(1-((p[:,0]-x)*sin(a)+(p[:,2]-z-39)*cos(a))/r)
            c.mesh('nave_roof',m,codex=('pitch',j,k))
        b = a-step/2
        u,v = 6*sin(b),39+6*cos(b)
        bed('respond',u,v,10,.58,.58,11)
        c.rib('vault_rib',[(x+u*(1-t),c.b+21+9.6*t,z+v-(v-39)*t)
                           for t in np.linspace(0,1,13)],.2,codex=('fan',j))
    c.spire(x,c.b+30.5,z+39,1.3,5,'pinnacle')
    bed('lectern',0,42,10,1,1,1.1)
    bed('atlas',0,42,11.1,2,1.25,.18,gold)


def routes():
    for u in np.arange(-22.9,14,.2):
        yield u,0,0
    for v in np.arange(.1,38,.2):
        yield 0,v,0
    for s in (-1,1):
        for j in range(45):
            yield s*8.5,1.2+.4*j,.2*(j+1)
        for j in range(25):
            yield s*13.5,3.2+.4*j,-.2*j
        for u in (8.5,13.5):
            for v in np.arange(.1,1 if u==8.5 else 3,.2):
                yield s*u,v,0
        for v in np.arange(13.1,36,.2):
            yield s*13.5,v,-5
        for v in np.arange(19.1,21,.2):
            yield s*8.5,v,9
        for u in np.arange(.1,8.6,.2):
            yield s*u,21,9
    for v in np.arange(4.1,41.5,.2):
        yield 0,v,8+sum(min(5,max(0,int((v-start)/.4)+1))*.2 if v>start else 0 for start in (13,25))
    for a in np.linspace(-pi/2,pi/2,80):
        yield 4.6*sin(a),39+4.6*cos(a),10


def faults(c,tri,samples=None):
    x,z = site(c)
    local = tri[tri[:,:,0].max(1)>x-23]-[x,c.b-6,z]
    for u,v,y,h in blocked(local,((u,v,y+6) for u,v,y in (routes() if samples is None else samples))):
        yield u,v,y-6,h
