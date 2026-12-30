"""La Grande Épure: quarry incline to the north triforium tracing school."""
from math import pi, sin, cos
import numpy as np
from core.architectural_geometry import extrude_profile
from .galilee import WEST, barrel
from .high_walk import DECK
from .song_school import crossing
from .stone_routes import blocked

Z = 5.7024


def steps():
    for i in range(50):
        yield i, 36.3+.6*i, DECK-.2*(i+1)


def extend(c):
    crossing(c)

    def bed(tag,u,t,y,w,d,h,role='transept'):
        c.ashlar(role,(-u,y+h/2,Z+t),(w,h,d),epure=tag)

    bed('court',28,0,0,12,24,.45,'floor')
    barrel(c,-28,Z-12-WEST,24,4,6,6,flat=True)
    bed('plaster',28,0,10,12,24,.45,'floor')
    barrel(c,-28,Z-12-WEST,24,24,6,8)
    for u in (22,34):
        for t in range(-12,13,4):
            if t==0:
                continue
            bed('buttress',u,t,.45,1.25,1,23.55)
            c.spire(-u,24,Z+t,1.6,6,'pinnacle')
            if t==-4:
                c.window('nave_arcade',-u,.45,Z,8,3.55,.78,pi/2,glazed=False)
                c.window('nave_arcade',-u,DECK,Z,8,7.55,.75,pi/2,glazed=False)
                c.rose_wall(-u,18,Z,8,6,pi/2)
            elif t<12:
                c.window('nave_arcade',-u,.45,Z+t+2,4,3.55,.78,pi/2,glazed=False)
                c.window('aisle_window',-u,DECK,Z+t+2,4,7.55,.75,pi/2)
                c.window('clerestory_frame',-u,18,Z+t+2,4,6,.64,pi/2,lights=3)
    for s in (-1,1):
        t = s*12
        c.window('west_portal',-28,.45,Z+t,12,9.55,.7,glazed=False)
        c.rose_wall(-28,DECK,Z+t,12,13.55)
        bed('gable',28,t,24,12,.65,3.3)
        # Two elevated study galleries looking across the full-height void.
        bed('school',28,10*s,17.5,12,4,.5,'floor')
        for u in (22,26,30,34):
            bed('shaft',u,8*s,DECK,.66,.7,7.05)
            if u<34:
                c.window('nave_arcade',-u-2,DECK,Z+s*8,4,7.05,.6,glazed=False)
                c.arch('rose_tracery',-u-2,18,Z+s*8,4,6,.4,.28,cusped=True)
                for j in range(2 if u==30 else 4):
                    c.arch('rose_tracery',-u-j-.5,18,Z+s*8,1,1.4,.3,.13,cusped=True)
        bed('rail',27,8*s,19.4,10,.34,.2,'pier_capital')
        for i in range(40):
            bed(('gallery',s,i),23.11+.22*i,s*6.8,DECK,.22,1.65,(i+1)*7.55/40,'floor')
        bed('head',32.6,7*s,DECK,1.6,2,7.55,'floor')
    # Flush sixfoil of dark slate wedges, just proud of the plaster.
    for k in range(7):
        a = k*pi/3
        r = 1 if k<6 else 3.1
        x,t = (2*cos(a),2*sin(a)) if k<6 else (0,0)
        for i in range(48):
            p,q = i*pi/24,(i+1)*pi/24
            poly = [(d*cos(b),d*sin(b)) for d,b in ((r,p),(r+.09,p),(r+.09,q),(r,q))]
            m = extrude_profile(poly,.08)
            m.apply_transform([[1,0,0,-28+x],[0,0,-1,DECK-.0392],[0,1,0,Z+t],[0,0,0,1]])
            c.mesh('ridge',m,foil=(k,i))
    bed('lip',35,0,0,2,8,DECK,'floor')
    bed('dock',69,0,0,6,10,.45,'floor')
    for i,u,y in steps():
        bed(('stair',i),u,2,0,.6,3,y,'floor')
        # Sloped bed and twin continuous rails share exact end sections.
        for t,d,h,b,role in [(-2,3,.2,0,'transept'),(-2.9,.18,.18,.2,'ridge'),(-1.1,.18,.18,.2,'ridge')]:
            c.plate(role,[(-.3,0),(.3,.2),(.3,h+.2),(-.3,h)],d,-u,y+b,Z+t,track=(t,i))
        bed('crib',u,-2,0,.6,3,y)
    for j in range(5):
        u = 39+6*j
        y = DECK-2*j
        for s in (-1,1):
            for k in range(3):
                top = y+2*k
                bed(('bench',s,j,k),u,s*(5+3*k),0,6,3,top)
                for n in range(3):
                    bed('rough',u-2+n,s*(5+3*k),top,.95,1.6,.72,'sill')
    # Loaded bogie; axle centres offset along the normal to the 1:3 plane.
    for u in (49,51):
        y = DECK-(u-36)/3+.38+.48*(10**.5)/3
        c.rib('ridge',[(-u,y,Z-3.2),(-u,y,Z-.8)],.14)
        for t in (-2.9,-1.1):
            for i in range(16):
                a,b = i*pi/8,(i+1)*pi/8
                poly = [(r*cos(v),r*sin(v)) for r,v in ((.31,a),(.48,a),(.48,b),(.31,b))]
                c.plate('vault_boss',poly,.29,-u,y,Z+t,bogie=(u,t,i))
                if i%2==0:
                    c.rib('pier_capital',[(-u,y,Z+t),(-u+.36*cos(a),y+.36*sin(a),Z+t)],.06)
        bed('saddle',u,-2,y,.4,1.3,7.4-y,'ridge')
    bed('wagon',50,-2,7.4,3,2.4,.28,'ridge')
    bed('load',50,-2,7.68,2.7,1.8,1.3,'pier_capital')


def route():
    for u in np.arange(5,21,.25):
        yield -u,Z,DECK
    for u in np.arange(21,28,.25):
        yield -u,Z,DECK
    for t in np.arange(0,2.1,.25):
        yield -28,Z+t,DECK
    for u in np.arange(28,36,.25):
        yield -u,Z+2,DECK
    for _,u,y in steps():
        yield -u,Z+2,y
    for s in (-1,1):
        for i in range(40):
            yield -23.11-.22*i,Z+s*6.8,DECK+(i+1)*7.55/40
        for t in np.arange(6.8,10,.2):
            yield -32.65,Z+s*t,18
        for u in np.arange(23,32.65,.25):
            yield -u,Z+s*10,18
    for u in np.arange(66.2,72,.25):
        yield -u,Z+2,.45


def faults(tri):
    yield from blocked(tri,route())
