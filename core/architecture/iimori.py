"""Iimori-inspired three-vow pilgrimage tower. Concept, metres, Y up.
Three independent continuous ascents converge at the lantern sanctuary.
"""
from math import cos, sin, pi
from .kigumi import block
from .tana import panel, K
from .woolhall import cut_stock
from .stave import _round_stock

RISE = .48
TOP = 1.2+70*RISE


def splice():
    """Radial stepped lap with two blind rectangular shear keys across the bed."""
    zs = [-15.35,-13,-12.6,-12.36,-11.64,-11.4,-11,-8.65]
    for role,outer in [('heel',True),('toe',False)]:
        def keep(i,j,k):
            if k in (0,6):
                return (k==0)==outer
            if i==1 and j in (1,2) and k in (2,4):
                return False
            return (j<2)==outer
        yield role,cut_stock([-.22,-.14,.14,.22],[-.7,-.49,-.35,-.21,0],zs,keep)
    for z in (-12.48,-11.52):
        yield 'key',block(-.14,.14,-.49,-.21,z-.12,z+.12)


def height(i):
    return 1.2+RISE*min(70,max(0,i-1))


def ramp(i):
    y = height(i)
    rise = height(i+1)-y
    for role,m in splice():
        yield role,m.apply_translation([0,y+rise/2-.16,0])
    # Short flat bearing table straddling each radial lap.
    for a,b,h,d in [(-1,-.2,y,rise/2),(-.2,.2,y+rise/2,0),(.2,1,y+rise/2,rise/2)]:
        def strip(r,s,base,t):
            m = panel(r,s,a,b,h+base,t)
            x,v,z = m.vertices.T
            v[:] += d*(x/(-K*z)-a)/(b-a)
            return m
        for j in range(10):
            r = 9.5+j*.5
            yield 'board',strip(r,r+.5,-.16,.16)
        for r in (9.65,14.35):
            if (r<12 and i==71) or (r>12 and i==0):
                continue
            for level in (.5,1.04):
                yield 'rail',strip(r-.07,r+.07,level,.1)
            yield 'baluster',block(-.05,.05,h,h+1.04,-r-.05,-r+.05).apply_translation([a*K*r,0,0])


def roof(r0,r1,y,rise,n):
    for j in range(n):
        a,b = [r0+(r1-r0)*k/n for k in (j,j+1)]
        h,end = [y+rise*(1-k/n)**2 for k in (j,j+1)]
        def course(u,v,base,t):
            return panel(a,b,u,v,h+base,t,(h-end)/(b-a))
        for k in range(12):
            yield 'kawara',course(k/6-1,(k+1)/6-1,.24,.12)
        for k in range(4):
            yield 'taruki',course(k/2-.8,k/2-.7,0,.24)
        yield 'cap',course(-.035,.035,.36,.08)
    yield 'fascia',panel(r1-.12,r1,-1,1,y-.22,.22)


def bay(i):
    yield 'ishi',panel(.35,18,-1,1,-.6,.6)
    for r in (9,15):
        foot = 0
        for j in range(9):
            step = i%8+8*j
            y = (height(step)+height(step+1))/2
            yield 'post',block(-.28,.28,foot,y-.86,-r-.3,-r+.3)
            foot = y-.16
            if r==9:
                yield from ramp(step)
        if r==15 or i%8!=7:
            yield 'post',block(-.28,.28,foot,39,-r-.3,-r+.3)
        else:
            yield 'threshold',panel(8.5,9.5,-1,1,TOP-.16,.16)
        if r==15:
            for level in (11,21,31,39):
                for k in range(4):
                    yield 'hijiki',block(-.21,.21,level-.84+.21*k,level-.63+.21*k,-16-.53*k,-15.3)
                yield 'ring',panel(16.95,17.3,-1,1,level,.32)
                if level<39:
                    yield from roof(15.49,17,level+.32,.44,4)
                    yield from roof(17,19,level-.13,.45,5)
    if i%8==0:
        for j in range(8):
            yield 'tread',panel(14.5+.47*j,14.97+.47*j,.21,.98,0,1.2-.15*j)
    else:
        for j in range(4):
            y = 10*j
            yield 'plaster',panel(15.35,15.49,-1,1,y,2)
            yield 'sill',panel(15.32,15.53,-1,1,y+2,.2)
            for k in range(11):
                yield 'renji',panel(15.37,15.47,k/5.5-.96,k/5.5-.91,y+2.2,7.8 if j<3 else 6.8)
    # Lantern sanctuary floor on a separate circular colonnade.
    yield 'post',block(-.24,.24,0,TOP-.65,-8.34,-7.86)
    yield 'beam',block(-.17,.17,TOP-.65,TOP-.16,-8.5,-.5)
    yield 'board',panel(.5,8.5,-1,1,TOP-.16,.16)
    if i%8!=7:
        yield 'rail',panel(8.22,8.39,-1,1,TOP+1,.13)
        yield 'baluster',block(-.07,.07,TOP,TOP+1,-8.38,-8.24)
    yield 'tie',block(-.22,.22,39,39.32,-16.95,-.5)
    for r in (3,7,11,15):
        h = 39.32+7*((17-r)/16.5)**2
        yield "strut",block(-.12,.12,39.32,h-.08,-r-.12,-r+.12)
        yield "ring",panel(r-.12,r+.12,-1,1,h-.08,.08)
    yield from roof(.5,17,39.32,7,24)
    yield from roof(17,20,38.87,.45,6)


def members():
    for i in range(24):
        a = i*pi/12
        for role,m in bay(i):
            x,z = m.vertices[:,[0,2]].T
            m.vertices[:,0] = x*cos(a)-z*sin(a)
            m.vertices[:,2] = x*sin(a)+z*cos(a)
            yield role,m
    yield 'mast',_round_stock((0,0,0),(0,53,0),.5)
    for j in range(9):
        y = 47+j*.58
        yield 'gold',_round_stock((0,y,0),(0,y+.24,0),1.7-.13*j)
