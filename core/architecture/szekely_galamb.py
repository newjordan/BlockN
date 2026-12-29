"""Galamb: speculative Székely pilgrimage green and ascending dovecotes, Y up."""
from math import pi, sin, cos
from core.architectural_geometry import extrude_profile
from .garan import slope
from .kigumi import block
from .woolhall import cut_stock


STATIONS = (-12,-6,6,12)


def bent(p=.1):
    """Two open slots per oak head; a single transverse drift crosses all five webs."""
    if not .06 <= p <= .15:
        raise ValueError('drift half-width')
    zs = [-.6,-.4,-.14,.14,.4,.6]
    ys = [9,9.7-p,9.7+p,10.4]
    xs = [-15]+[x+d for x in STATIONS for d in (-.6,-p,p,.6)]+[15]
    yield 'lintel',cut_stock(xs,ys,zs,lambda i,j,k:i%4==0 or
                            (k%2==1 and (i%4,j)!=(2,1)))
    for x in STATIONS:
        yield 'fork',cut_stock([x-.6,x-p,x+p,x+.6],[.4]+ys,zs,
                               lambda i,j,k:j==0 or (k%2==0 and (i,j)!=(1,2)))
        yield 'drift',block(x-p,x+p,9.7-p,9.7+p,-.74,.74)


def relief(x,y,r,z):
    """Raised lozenges nested between two scalloped rings."""
    for n,a,b in ((16,.04,.67),(32,.69,.98)):
        for i in range(n):
            t = 2*pi*i/n
            profile = [(x+r*d*cos(t+u),y+r*d*sin(t+u)) for d,u in
                       [(a,0),((a+b)/2,-3/n),(b,0),((a+b)/2,3/n)]]
            yield ('ochre' if i%2 else 'madder'),extrude_profile(profile,.09).apply_translation([0,0,z+.045])


def gate():
    for s in (-1,1):
        for role,m in bent():
            yield role,m.apply_translation([0,0,2*s])
        for x in STATIONS:
            yield 'ishi',block(x-.86,x+.86,0,.4,2*s-.86,2*s+.86)
        # Planked tympana above the pedestrian openings.
        for i in range(16):
            x = 9*s-2.4+.3*i
            yield 'board',block(x,x+.3,4,9,2.1,2.45)
        yield 'sill',block(9*s-2.4,9*s+2.4,3.5,4,2,2.55)
        yield from relief(9*s,6.5,2.34,2.45)
        for x in (6*s,12*s):
            for i in range(8):
                yield from relief(x,1+i*1.05,.54,2.6)
        # Quarter-circle soffit cut back from the central opening.
        arc = [(s*(1.4+4*cos(i*pi/40)),5+4*sin(i*pi/40)) for i in range(21)]
        yield 'brace',extrude_profile(arc+[(5.4*s,9)],.88).apply_translation([0,0,2])
    for i in range(100):
        x = -15+.3*i
        yield 'deck',block(x,x+.3,10.4,10.65,-3,3)
        yield 'board',block(x,x+.3,10.65,14.65,-.1,.1)
    for s in (-1,1):
        def bay(role,x,w,y,h,a,b):
            return role,block(x,x+w,y,y+h,*sorted((s*a,s*b)))
        for j in range(4):
            y = 10.65+j
            yield bay('shelf',-15,30,y,.1,.1,2.85)
            for i in range(40):
                x = -15+.75*i
                yield bay('divider',x,.08,y+.1,.9,.1,2.3)
                yield bay('pine',x,.75,y+.1,.27,2.3,2.45)
                yield bay('pine',x,.75,y+.74,.26,2.3,2.45)
                for d in (0,.55):
                    yield bay('ochre',x+d,.2,y+.37,.37,2.3,2.45)
            yield bay('divider',14.92,.08,y+.1,.9,.1,2.3)
        yield bay("plate",-15,30,14.65,.05,0,2.45)
        for i in range(31):
            x = i-15
            yield slope('rafter',x-.11,x+.11,*sorted((0,s*4)),lambda x,z:17.15-abs(z),.24)
        for i in range(100):
            x = -.16*100+.32*i
            for j in range(20):
                yield slope('kawara',x,x+.32,*sorted((s*.2*j,s*.2*(j+1))),
                            lambda x,z:17.39-abs(z),.12)
    yield 'ridge',block(-16,16,17.51,17.85,-.2,.2)
    for x in (-15,15):
        yield 'gable',extrude_profile([(-2.45,14.7),(0,17.15),(2.45,14.7)],.16).apply_transform(
            [[0,0,1,x],[0,1,0,0],[-1,0,0,0],[0,0,0,1]])


def members():
    for level in range(6):
        y,z = 4*level,40-16*level
        yield 'green',block(-24,24,-1,y,z-4,z+6)
        for role,m in gate():
            yield role,m.apply_translation([0,y,z])
        if level<5:
            for j in range(20):
                a = z-4-.3*j
                yield 'tread',block(-5,5,-1,y+.2*(j+1),a-.3,a)
            for s in (-1,1):
                yield 'green',block(*sorted((5*s,24*s)),-1,y+4,z-10,z-4)
        for s in (-1,1):
            for j in range(8):
                x = s*(15.8+j)
                h = y+.38*j
                yield 'ishi',block(x-.5,x+.5,y-.1,h+.22,z-4,z+5)
                for k in range(9):
                    yield 'seat',block(x-.32,x+.32,h+.22,h+.4,z-4+k,z-3+k)
