"""The Compass: cathedral carving sheds and a full-scale tracing floor."""
from math import pi
import numpy as np
from core.architectural_geometry import extrude_profile
from .cathedral import pointed_arc

X, Z = -32, -32
DECK = 6.93


def shell(c, u, start, spring, radius, rise, n):
    # Segment the keystone across the cusp, not down its centreline.
    outer = pointed_arc(radius, rise, n)
    for j in range(start, 24):
        t = .56 if j % 4 == 0 else .38
        inner = pointed_arc(radius-t, rise-t, n)
        for i in range(2*n-1):
            a, b = i+int(i>=n), i+1+int(i>=n-1)
            m = extrude_profile(np.vstack((outer[a:b+1], inner[a:b+1][::-1])), 1)
            m.apply_translation([X+u, spring, Z+j+.5])
            c.mesh('vault_rib' if t>.5 else 'vault_web', m, lodge_ring=(u,spring,j), voussoir=i)
        if spring < DECK:
            for s in (-1,1):
                half = outer[:n+1]*[s,1]
                c.plate('wall_spandrel', np.vstack((half,[-s*radius,rise])),1,X+u,spring,Z+j+.5)


def lodge(c):
    def lay(part,u,v,y,w,d,h,role='transept'):
        c.ashlar(role,(X+u,y+h/2,Z+v),(w,h,d),lodge=part)

    lay('bed',0,12,0,18,25,.45,'foundation')
    edge = -1.2*c.outer-.05*c.w-X
    lay('yard',(edge-9)/2,-7.25,0,edge+9,13.5,.45,'foundation')
    lay('link',(edge+9)/2,2,0,edge-9,5,.45,'foundation')
    for s in (-1,1):
        u = 4.5*s
        shell(c,u,0,3.45,2.5,3.1,9)
        lay('flags',u,12,6.55,5,24,.38,'floor')
        for j in range(6):
            v = 2+4*j
            for x in (2*s,7*s):
                c.window('nave_arcade',X+x,.45,Z+v,4,3,.76,pi/2,glazed=False)
            if s<0 or j>0:  # leave the yard delivery arch free
                for k in (-1,1):
                    lay('foot',5.85*s,v+.68*k,.45,.84,.32,.67)
                lay('bank',5.85*s,v,1.12,1,2.1,.2,'pier_capital')
                lay('blank',5.85*s,v,1.32,.65,1.2,.32)
            if s == 1 and j == 5:
                c.window('nave_arcade',X+7,DECK,Z+v,4,12-DECK,.76,pi/2,glazed=False)
                continue
            lay('sill',7*s,v,DECK,.76,4,1,'sill')
            c.window('clerestory_frame',X+7*s,DECK+1,Z+v,4,4.07,.76,pi/2,lights=3)
        lay('cornice',7.19*s,12,3.45,.38,24,DECK-3.45)
        for j in range(7):
            for k in range(4):
                d = 1.6-k*.36
                lay('spur',s*(7.38+d/2),4*j,.45+3*k,d,.94,3,'cloister_spur')
            c.profiled_prism('pinnacle',X+s*7.64,12.45,Z+4*j,.52,.72,3.5)
        # First four metres deliberately have neither central barrel nor paving.
        lay('reveal',2.19*s,2,3.45,.38,4,3.10)
        lay('curb',2.1*s,2,DECK,.2,4,.9,'sill')
        lay('hoist',2.3*s,2,DECK,.52,.64,3.3,'cloister_pier')
        lay('impost',2.3*s,2,10.23,.84,.84,.3,'pier_capital')
    shell(c,0,4,3.45,2,3.1,9)
    lay('spine',0,14,6.55,4,20,.38,'floor')
    c.arch('nave_arcade',X,10.53,Z+2,5.2,4.5,.64,.6)
    for s in (-1,1):
        c.rib('vault_rib',[(X,14.33,Z+2+s*.21),(X,12.9,Z+2+s*.21)],.09)
    c.rib('pier_shaft',[(X,12.9,Z+1.65),(X,12.9,Z+2.35)],.13)
    c.rib('rose_tracery',[(X+.46*np.cos(a),12.9+.46*np.sin(a),Z+2)
                           for a in np.arange(20)*pi/10],.1,closed=True)
    # Open gable doors to the tracing room and through cart lane below.
    for v in (-.25,24.25):
        for u,w in [(-4.5,5),(0,4),(4.5,5)]:
            if not (v<0 and u==-4.5):
                c.window('nave_arcade',X+u,.45,Z+v,w,5,.5,glazed=False)
                lay('head',u,v,5.45,w,.5,1.48)
            c.window('clerestory_frame',X+u,DECK,Z+v,w,12-DECK,.5,
                     lights=3,glazed=not (v<0 and u==-4.5))
        c.plate('facade_gable',[(-7,0),(7,0),(7,3.5),(0,12.5),(-7,3.5)],.5,X,12,Z+v)
    for i in range(36):
        h = .18*(i+1)
        v = -12.65+.3*i
        lay(('step',i),-4.5,v,.45,2.8,.3,h,'approach_step')
        for s in (-1,1):
            lay('cheek',-4.5+s*1.32,v,.45+h,.16,.3,.88,'sill')
    lay('landing',-4.5,-1,.45,5,2,6.48)
    shell(c,0,0,12,7,8,20)
    for s in (-1,1):
        lay('eave',7.19*s,12,12,.38,24,3)
        c.plate('nave_roof',[(0,12.9),(7.7*s,3),(7.7*s,2.6),(0,12.5)],25.6,X,12,Z+12)
    from .lewis import works
    works(c)
    # Two concentric archivolt patterns laid out horizontally on the lodge floor.
    for r in (3,3.55):
        for i,(a,b) in enumerate(zip(*[pointed_arc(r,r*1.4,10)[k:] for k in (0,1)])):
            c.rib('window_tracery',[(X+x,DECK+.055,Z+12+z) for x,z in (a,b)],.055,template=i)


def faults(boxes):
    lo,hi = np.asarray(boxes).transpose(1,0,2)-[X,0,Z]
    def walk(x,v,y=.45):
        if ((lo<[x+.44,y+2.05,v+.13]) & (hi>[x-.44,y+.001,v-.13])).all(1).any():
            yield 'blocked',x,v
        if not ((abs(hi[:,1]-y)<1e-5) & (lo[:,0]<=x+1e-5) & (hi[:,0]>=x-1e-5)
                & (lo[:,2]<=v+1e-5) & (hi[:,2]>=v-1e-5)).any():
            yield 'missing',x,v
    for x in np.arange(4,17.9,.25):
        yield from walk(x,2)
    for x in (0,4,-4):
        for v in np.arange(.25 if x<0 else -13.5,24.5,.25):
            yield from walk(x,v)
    for x in np.arange(-4,4.1,.25):
        yield from walk(x,10)
        yield from walk(x,8,DECK)
        yield from walk(x,-13.4)
    for i in range(36):
        yield from walk(-4.5,-12.65+.3*i,.45+.18*(i+1))
    for v in np.arange(-1.9,23.5,.25):
        yield from walk(-4.5,v,DECK)
    for v in np.arange(4.25,11,.25):
        yield from walk(0,v,DECK)
    if ((lo<[1.45,12.25,3.45]) & (hi>[-1.45,.451,.55])).all(1).any():
        yield 'hoist blocked'
