"""Parousia — the gate of the rising, the judge and the fallen."""
from math import pi, sin, cos
import numpy as np
from .cathedral import _profile_mesh
from .royal_portal import king
from .stone_lace import levels, needle
from .stone_routes import blocked


def lattice(c,x,z):
    needle(c,x,z)
    base,apex,beds = levels(c)
    # Opposite spirals exchange arrises at each belt, meeting at facet centres.
    for i in range(8):
        def node(j,t):
            h = beds[j]
            a = (i+.5+t)*pi/4
            r = c.w*.081*(1-.94*h/(apex-base))
            return np.array([x+r*cos(a),base+h,z+r*sin(a)])
        for j in range(len(beds)-1):
            centre = sum(node(k,t) for k in (j,j+1) for t in (0,1))/4
            for t in (0,1):
                c.rib('spire_rib',[node(j,t),centre,node(j+1,1-t)],.077-.008*j,
                      braid=(x,i,j,t))


def doorway(c,x,z):
    spring = 5 if x else 6
    # Nested arch orders, each one stepped out toward the square.
    for k in range(3):
        r = 2.32+.32*k
        face = z-.36*k
        for s in (-1,1):
            u = x+s*(r+.16)
            c.ashlar('west_portal',(u,(spring+.45)/2,face),(.32,spring-.45,.4))
            c.molded_shaft('pier_shaft',u,.45,face-.22,spring-.45,.135)
        for i in range(23):
            a,b = i*pi/23,(i+1)*pi/23
            poly = [(d*cos(t),d*sin(t)) for d,t in ((r,a),(r+.32,a),(r+.32,b),(r,b))]
            c.mesh('west_portal',_profile_mesh(poly,.4,x=x,y=spring,z=face),order_key=(x,k,i))
            if not k:
                c.plate('portal_gable',[(r*cos(a),0),(r*cos(a),r*sin(a)),
                                        (r*cos(b),r*sin(b)),(r*cos(b),0)],.36,x,spring,z)
    c.stack_member('west_portal',x,.45,z,.4,.5,spring-.85)
    c.ashlar('west_portal',(x,spring-.2,z),(4.64,.4,.5))
    king(c,x,spring,z-.29,.75,100+x)
    c.rib('rose_tracery',[(x+.67*cos(a),spring+1.06+sin(a),z-.27)
                          for a in np.arange(32)*pi/16],.065,True)
    for s in (-1,1):
        for j in range(3):
            u = x+s*(.99+j*.49)
            size = .46-.075*j
            # Invert the damned on the last tympanum.
            def relief(poly):
                c.plate('facade_gallery',[(size*v,size*(3-h if x>0 else h)) for v,h in poly],
                        .21,u,spring,z-.25)
            relief([(-.44,0),(.44,0),(.26,1.95),(-.26,1.95)])
            relief([(.36*cos(a),2.26+.36*sin(a)) for a in np.arange(8)*pi/4])
            for side in (-1,1):
                relief([(side*v,h) for v,h in ((.2,1),(.68,2.12),(.56,2.24),(.17,1.65))])
        c.rib('ridge',[(x+s*3.52,spring+.1,z),(x,spring+5.66,z)],.19)
        for i in range(1,9):
            u,y = x+s*3.52*(1-i/10),spring+.1+.556*i
            c.rib('finial',[(u,y,z),(u+s*.32,y+.25,z),(u+s*.29,y+.48,z)],.1)
    c.spire(x,spring+5.55,z,.6,1.6,'pinnacle')


def screen(c):
    z = c.front
    c.ashlar('foundation',(0,.225,z-7.28),(24,.45,9.44))
    for i in range(3):
        c.ashlar('approach_step',(0,.075*(3-i),z-12.2-i*.4),(24,.15*(3-i),.4))
    for x in (-7,0,7):
        doorway(c,x,z-9)
    for x in (-10.5,-3.5,3.5,10.5):
        c.ashlar('tower_shaft',(x,4.725,z-9.35),(.62,8.55,1.9))
        c.spire(x,9,z-9.35,1.08,4.6,'pinnacle')
        for j in range(2):
            c.window('nave_arcade',x,.45,z-7+4*j,4,6,.54,pi/2,glazed=False)
    # The transverse stair folds over the organ tribune. The lower lane
    # stays clear along the west wall for the original pair of stairs.
    for flight in range(2):
        sign = 1-2*flight
        h = 4.83+3.6*flight
        v = z+4.5-1.5*flight
        for i in range(20):
            u = sign*(-2.66+i*.28)
            c.add('approach_step',(u,h+.18*i-.09,v),(.28,.54,1.4),ascent=(flight,i))
        for side in (-1,1):
            for rise in (-.32,.91):
                c.rib('sill', [(-sign*2.8,h+rise,v+side*.62),
                               (sign*2.8,h+3.6+rise,v+side*.62)],.115)
            for i in range(10):
                c.stack_member('pier_shaft',sign*(-2.66+i*.56),h+.36*i,v+side*.62,.12,.12,1)
    for s,h,v in [(1,8.43,3.75),(-1,12.03,2.25)]:
        c.ashlar('floor',(s*3.48,h-.21,z+v),(1.36,.42,2.9),turn=s)
        for d in (-1,1):
            c.stack_member('pier_shaft',s*3.33,4.83,z+v+d*1.18,.39,.39,h-5.25)
    c.arch('nave_arcade',0,4.83,z+1.5,6.46,6.78,1.1,.4)
    for i in range(7):
        x = (i-3)*.8
        c.ashlar('floor',(x,11.82,z+1.5),(.8,.42,1.4),bridge=i)
        for s in (-1,1):
            c.arch('facade_gallery',x,12.03,z+1.5+s*.65,.8,1.1,.14,.1,cusped=True)


def route(z):
    for x in (-7,0,7):
        for s in (-1,1):
            for v in np.arange(-11.9,-3.6,.23):
                yield x+s*1.2,z+v,.45
    for u in np.arange(-8.2,8.21,.2):
        yield u,z-3.6,.45
    for v in np.arange(-3.6,9,.19):
        yield -1.3,z+v,.45
    for u in np.arange(-4.05,-1.3,.14):
        yield u,z+8.9,.45
    for i in range(24):
        yield -4.05,z+8.18-.28*i,.45+.1825*(i+1)
    for u in np.arange(-4.05,-2.53,.1):
        yield u,z+.64,4.83
    for v in np.arange(.64,2.41,.1):
        yield -2.55,z+v,4.83
    for u in np.arange(-3.06,-2.54,.1):
        yield u,z+2.4,4.83
    for v in np.arange(2.4,4.51,.1):
        yield -3.06,z+v,4.83
    for j in range(2):
        s = 1-2*j
        for i in range(20):
            yield s*(-2.66+i*.28),z+4.5-1.5*j,4.83+3.6*j+.18*(i+1)
        for v in np.arange(0,1.55,.1):
            yield s*3.48,z+4.5-1.5*j-v,8.43+3.6*j
    for x in np.arange(-3.48,2.8,.12):
        yield x,z+1.5,12.03


def faults(tri,z):
    yield from blocked(tri[tri[:,:,2].min(1)<z+10],route(z))
