"""Kerimäki-inspired Finnish timber cross church. Dimensions in metres, Y up."""
from math import pi, sin, cos
import numpy as np
from .garan import slope
from .huanghe import turn
from .kigumi import block
from .woolhall import cut_stock
from .yumedono import sector, SPLAY


def heel():
    """Triple tongue foot: two standing horns caught inside a three-finger rib."""
    xs = [-.5,-.3,-.1,.1,.3,.5]
    ys = [24,24.4,24.68,24.9,25.2,25.6]
    zs = [-10.5,-10.12,-9.88,-9.5]
    for name,base in [('shoe',True),('fork',False)]:
        yield name,cut_stock(xs,ys,zs,lambda i,j,k:
            (j==0 or (j<4 and i%2==1))==base and not (j==2 and k==1))
    yield 'bolt',cut_stock([-.8,-.5,.8],[24.6,24.68,24.9,24.98],zs[1:3],
                           lambda i,j,k: not i or j==1)


def cupola():
    yield 'ring',sector(9.5,10.5,23.4,24)
    yield from heel()
    yield 'copper',sector(10.5,10.64,24,25.6)
    for i in range(18):
        a,b = i*pi/36,(i+1)*pi/36
        r,s = 2+8*cos(a),2+8*cos(b)
        y,h = 25.6+9*sin(a),25.6+9*sin(b)
        # Consecutive end planes rotate from horizontal to plumb at the crown.
        for j in range(-8,9):
            m = block(0,1,0,1,0,1)
            u,t,v = m.vertices.copy().T
            d = u-.5 if not j else .5+.14*u
            radius = (1-t)*(r+d*cos(a))+t*(s+d*cos(b))
            x = v-.5 if not j else radius*SPLAY*((j-(j>0)+v)/8)
            m.vertices = np.column_stack((x,(1-t)*(y+d*sin(a))+t*(h+d*sin(b)),-radius))
            yield 'copper' if j else 'rib',m
    yield 'ring',sector(1.6,2,34,35.3)
    yield 'glass',sector(1.65,1.8,35.3,38)
    yield 'white',block(-.14,.14,35.3,38,-2,-1.8)
    cap = sector(.1,2.4,38,38.25)
    cap.vertices[:,1] += (2.4+cap.vertices[:,2])*1.15
    yield 'copper',cap


def wall(end):
    for level in range(3):
        y = 1+level*4.7
        for i in range(-2,3):
            x = i*4
            door = end and not level and not i
            for side in (-1,1):
                for k in range(4):
                    l = x+side*(1.125+k*.25)
                    yield 'ochre',block(l-.125,l+.125,y,y+4.7,-30,-29.78)
                l = x+side
                yield 'white',block(l-.09,l+.09,y,y+4.7,-30.16,-30)
            yield 'ochre',block(x-1,x+1,y+4,y+4.7,-30,-29.78)
            if door:
                continue
            yield 'ochre',block(x-1,x+1,y,y+.6,-30,-29.78)
            yield 'glass',block(x-1,x+1,y+.6,y+4,-29.94,-29.86)
            for k in range(6):
                h = y+.6+.66*k
                yield 'white',block(x-1,x+1,h,h+.08,-30.08,-29.94)
            for k in (-1,0,1):
                l = x+k*.51
                yield 'white',block(l-.035,l+.035,y+.6,y+4,-30.12,-30.08)
        yield 'white',block(-10,10,y+4.4,y+4.7,-30.22,-30)


def arm():
    yield 'base',block(-10,10,0,1,-30,-10)
    yield from wall(True)
    for side in (-1,1):
        for role,m in turn(wall(False),side*pi/2):
            yield role,m.apply_translation([-20*side,0,-20])
        for j in range(40):
            x = (j+.5)*.25
            yield 'ochre',block(side*x-.125,side*x+.125,15.1,21.1-.6*x,-30,-29.78)
        for i in range(42):
            x = side*(i+.5)/4
            for j in range(24):
                z = -31+j*.875
                yield slope('slate' if (i+j)%3 else 'blue',x-.125,x+.125,z,z+.875,
                            lambda x,z:21.3-.6*abs(x),.12)
        for j in range(21):
            z = -30+j
            yield slope('rafter',min(0,10.5*side),max(0,10.5*side),z-.09,z+.09,
                        lambda x,z:21-.6*abs(x),.3)
        for x in (6,9.5):
            l = side*x
            for z in range(-29,-9,4):
                yield 'white',block(l-.22,l+.22,1,20.6-.6*x,z-.22,z+.22)
            yield 'plate',block(l-.22,l+.22,20.6-.6*x,21-.6*x,-30,-10)
        for level in (0,1,2):
            y = 1+level*4.7
            if level:
                for j in range(18):
                    l = side*(5.25+j*.25)
                    yield 'gallery',block(l-.125,l+.125,y-.2,y,-21.5 if 5<=j<16 else -29.78,-10)
                for z in range(-21,-9,2):
                    yield 'joist',block(side*7.5-2.3,side*7.5+2.3,y-.5,y-.2,z-.14,z+.14)
                l = side*5.25
                for j in range(95):
                    z = -29+j*.2
                    yield 'white',block(l-.04,l+.04,y,y+1,z-.04,z+.04)
                yield 'rail',block(l-.1,l+.1,y+1,y+1.14,-29.78,-10)
            l = side*(7.65 if level else 3.5)
            w = 1.24 if level else 2.1
            for j in range(9):
                z = -20+j
                yield 'pew',block(l-w,l+w,y+.42,y+.54,z,z+.44)
                yield 'back',block(l-w,l+w,y,y+.95,z-.1,z)
        yield 'landing',block(side*7.75-1.375,side*7.75+1.375,10.2,10.4,-29.78,-29)
        for j in range(2):
            for offset in (-.54,.54):
                x = side*(7+j*1.4)+offset
                yield slope('stringer',x-.08,x+.08,-29,-21.5,
                            lambda x,z: .48+4.7*(j+((z+29)/7.5 if not j else (-21.5-z)/7.5)),.37)
            for k in range(25):
                z = -29+(24-k if j else k)*.3
                h = 1+4.7*(j+(k+1)/25)
                yield 'tread',block(side*(7+j*1.4)-.65,side*(7+j*1.4)+.65,h-.15,h,z,z+.3)
    for j in range(5):
        yield 'step',block(-3,3,0,.2*(j+1),-33+j*.6,-32.4+j*.6)


def members():
    yield 'base',block(-10,10,0,1,-10,10)
    for i in range(4):
        yield from turn(arm(),i*pi/2)
        yield from turn(crossing(),i*pi/2)
    for i in range(8):
        yield from turn(cupola(),i*pi/4)
    yield 'gold',block(-.16,.16,40.4,44,-.16,.16)
    yield 'gold',block(-1,1,42.6,42.9,-.17,.17)


def crossing():
    yield 'white',block(9,10,1,21.6,-10,-9)
    yield 'tie',block(-10,10,21.6,22.2,-10,-9)
    for j in range(40):
        x = -10+j*.5
        yield 'ochre',block(x,x+.5,15.1+6-.6*abs(x+.25),21.6,-10,-9.8)
        yield 'glass',block(x,x+.5,22.2,23.4,-10,-9.8)
        yield 'white',block(x,x+.06,22.2,23.4,-10.08,-10)
    yield 'tie',block(-10,10,23.4,24,-10,-9)
    # Triangular flashing between square corners and the octagonal drum.
    for side in (-1,1):
        m = block(side*7.1-2.9,side*7.1+2.9,24,24.14,-10,-4)
        m.vertices[:,2] = np.minimum(m.vertices[:,2],abs(m.vertices[:,0])-14.13)
        yield 'copper',m
