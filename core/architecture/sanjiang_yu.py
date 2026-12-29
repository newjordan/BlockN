"""Yu — imagined Dong wind-and-rain crossing, five singing towers. Metres, Y up."""
from math import pi
import numpy as np
from .dong import drum, frame
from .huanghe import turn
from .garan import place
from .woolhall import cut_stock, block
from .kigumi import solid, _U, _V, _W
from .yumedono import sector, SPLAY

LANES = (-3.8,-1.9,0,1.9,3.8)
PIERS = range(-60,61,30)


def nest(length, draft=.05):
    """Five outriggers comb into two transverse ties. Square tapered oak locks."""
    if length < 4 or not 0 <= draft <= .1:
        raise ValueError('nest dimensions')
    seats = (1-length,length-1)
    def grid(end, centers):
        return [-end,*(c+d for c in centers for d in (-.32,-.1,.1,.32)),end]
    def taper(m, centers):
        x,y,z = m.vertices.T
        for axis,stations in zip((x,z),centers):
            for c in stations:
                bore = np.isclose(abs(axis-c),.1)
                axis[bore] += np.sign(axis[bore]-c)*draft*(y[bore]-.36)
        return m
    for z in LANES:
        arm = cut_stock(grid(length,seats),[0,.36,.72],[-.32,-.1,.1,.32],
                        lambda i,j,k: (not j or i%4==0) and not (i%4==2 and k==1))
        yield 'arm',taper(arm, (seats,[0])).apply_translation([0,0,z])
    for x in seats:
        tie = cut_stock([-.32,-.1,.1,.32],[0,.36,.72],grid(4.6,LANES),
                        lambda i,j,k: (j or k%4==0) and not (k%4==2 and i==1))
        yield 'comb',taper(tie,([0],LANES)).apply_translation([x,0,0])
        for z in LANES:
            yield 'lock',taper(block(-.1,.1,0,.72,-.1,.1),([0],[0])).apply_translation([x,0,z])


def eave(y,level,last):
    outer = 8.2-.37*level
    inner = .18 if last else 3.12
    yield 'ring',sector(4.43,4.72,y+.56,y+.89)
    stops = [outer,(outer+4.72)/2,4.72,4.43,(4.43+inner)/2,inner]
    for a,b in zip(stops,stops[1:]):
        r = a+(b-a)*_W
        for i in range(16):
            for role,width,base,h in [('kawara',1,0,.14),('rib',.23,-.19,.19)]:
                u = (i+.5+width*(_U-.5))/8-1
                lift = .21*np.maximum(4.43-r,0)**2 + 1.28*u**6*(np.maximum(r-4.72,0)/(outer-4.72))**2
                yield role,solid(np.column_stack((r*SPLAY*u,y+1.08+lift+base+h*_V,-r)))
    if not last:
        for i in range(14):
            yield 'screen',sector(2.99,3.12,y+1.44,y+2.7,i/7-1,(i+.45)/7-1)
        for h in (1.25,2.5):
            yield 'band',sector(2.92,3.19,y+h,y+h+.2)


def pier(tiers):
    for i in range(12):
        w = 5-.1*i
        for j in range(8):
            yield 'ishi',block(-w,w,.45*i,.45*(i+1),(j-4)*1.3,(j-3)*1.3)
    for i in range(6):
        yield from turn(nest(4+2*i),0,5.4+.72*i)
    yield from turn(drum(),0,10.22)
    foot = 10.22
    for level in range(tiers):
        y = 17.46+2.7*level
        yield from frame(foot,y)
        foot = y+.56
        for k in range(8):
            yield from turn(eave(y,level,level==tiers-1),k*pi/4)
    for x in (-1.9,1.9):
        yield 'cap',block(x-.24,x+.24,foot,foot+.3,-2,2)
    yield 'cap',block(-2,2,foot+.3,foot+.6,-.25,.25)
    yield 'spire',block(-.18,.18,foot+.6,foot+7,-.18,.18)
    for j in range(7):
        d = .94-.11*j
        yield 'gold',block(-d,d,foot+4.25+.36*j,foot+4.46+.36*j,-d,d)


def gallery():
    for z in LANES:
        yield 'span',block(-3,3,9.72,10.08,z-.32,z+.32)
    for s in (-1,1):
        z = 3.8*s
        for x in range(-12,13,3):
            yield 'post',block(x-.18,x+.18,10.22,14,z-.18,z+.18)
            for d in (-1,1):
                m = block(x-.09,x+.09,12.8,14,z-.09,z+.09)
                m.vertices[:,0] += d*(.27+_V)
                yield 'brace',m
        yield 'plate',block(-13.5,13.5,14,14.3,z-.2,z+.2)
        for i in range(84):
            for j in range(6):
                m = block(-12.6+.3*i,-12.3+.3*i,14.3,14.44,j*.85,(j+1)*.85)
                if s<0:
                    m.apply_translation([0,0,-(2*j+1)*.85])
                m.vertices[:,1] += (3.6-abs(m.vertices[:,2]))*.47
                yield 'kawara',m
    for x in range(-12,13,3):
        yield 'tie',block(x-.14,x+.14,14,14.3,-3.6,3.6)
        yield 'king',block(x-.1,x+.1,14.3,15.945,-.1,.1)


def members():
    for x in PIERS:
        yield from place(pier(9-abs(x)//15),x,0)
        if x<60:
            yield from place(gallery(),x+15,0)
        for z in LANES:
            yield 'span',block(x-12,x+12,9.72,10.08,z-.32,z+.32)
    for i in range(480):
        x = -72+i*.3
        yield 'deck',block(x,x+.3,10.08,10.22,-4.5,4.5)
        for s in (-1,1):
            z = 4.31*s
            yield 'rail',block(x,x+.08,10.22,11.42,z-.07,z+.07)
            if i%10==0:
                yield 'hand',block(x,x+3,11.42,11.56,z-.11,z+.11)
