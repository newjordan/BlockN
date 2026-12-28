"""Yueyang-inspired lake tower. Three flying skirts and a swelling helmet."""
from math import pi
import numpy as np
from trimesh.transformations import rotation_matrix
from .kigumi import block
from .woolhall import cut_stock


def fan(a, i):
    """Flared fan blade seated in a channel, locked by a vertical square key.

    Local x measures arc stations on the square bearing ring, z points inward.
    Warp the entire cutting grid together so the bore follows the splay.
    """
    xs = [-.13,-.05,.05,.13]
    zs = [-.32,-.08,.08,.32]
    seat = cut_stock([-.24,*xs,.24], [0,.24,.54], zs,
                     lambda j,k,l: j in (0,4) or k==0 and (j,l)!=(2,1))
    blade = cut_stock(xs,[.24,.54],[-4,-3,-2,-1,*zs],
                      lambda j,k,l: (j,l)!=(1,5))
    pin = block(-.05,.05,0,.54,-.08,.08)
    u = (i+.5)/(2*a)-1
    for role,m in [('saddle',seat),('fan',blade),('key',pin)]:
        x,y,z = m.vertices.T
        x[:] = (u+x/a)*(a-z)
        y += 5+(1.8*u**6+.35)*np.maximum(0,(-z-.32)/3.68)**2
        z -= a
        yield role,m


def roof(a):
    top = a==8
    inner = .6 if top else a-2
    for i in range(4*a):
        yield from fan(a,i)
        # One rib and two glazed pans per station; double thickness at hips.
        for j in range(-8,16):
            for q in (-1,0,1):
                if q==-1 and j<0:
                    continue
                rib = q==-1
                lo,hi = (.24,.76) if rib else (.5*q,.5*q+.5)
                hip = i==0 and q==0 or i==4*a-1 and q==1
                m = block(i+lo,i+hi,.24 if rib else .54,.54 if rib else (.88 if hip else .69),j,j+1)
                x,y,z = m.vertices.T
                t = np.maximum(z,0)/16
                r = a-.32+.54*np.maximum(-z,0)-(a-.32-inner)*t
                u = x/(2*a)-1
                x[:] = u*r
                sweep = (1.8*u**6+.35)*(np.minimum(z,0)/8)**2
                dome = 7.1*(1-(1-t)**2)**1.7 if top else 2.46*t**1.45
                y += 5+sweep+dome
                z[:] = -r
                yield ('rib' if rib else 'ridge' if hip else 'kawara'),m


def gallery(a):
    for x in range(-a,a,4):
        yield 'post',block(x-.28,x+.28,0,3.65,-a-.28,-a+.28)
        for n in range(3):
            y = 3.65+.35*n
            w = .55+.49*n
            yield 'dou',block(x-.32,x+.32,y,y+.15,-a-.32,-a+.32)
            yield 'gong',block(x-w,x+w,y+.15,y+.35,-a-.22,-a+.22)
            for s in (-1,1):
                c = x+s*(w-.14)
                yield 'dou',block(c-.14,c+.14,y+.35,y+.5,-a-.19,-a+.19)
        if x+4<=-2 or x>=2:
            yield 'rail',block(x+.28,x+3.72,1,1.14,-a-.09,-a+.09)
            for j in range(9):
                c = x+.48+.38*j
                yield 'rail',block(c-.05,c+.05,0,1,-a-.05,-a+.05)
    yield 'tie',block(-a,a,4.85,5,-a-.32,-a+.32)
    b = a-4
    for x in range(-b,b,2):
        yield 'shinbashira',block(x-.21,x+.21,0,7,-b-.21,-b+.21)
        if x not in (-2,0):
            yield 'plaster',block(x+.21,x+1.79,0,4.5,-b,-b+.1)
            for j in range(7):
                c = x+.34+.22*j
                yield 'renji',block(c-.04,c+.04,1,4,-b-.1,-b)
            for j in range(5):
                yield 'nuki',block(x+.21,x+1.79,1+.72*j,1.1+.72*j,-b-.17,-b-.1)
    yield 'nuki',block(-b,b,7,7.35,-b-.23,-b+.23)
    yield from roof(a)


def members():
    yield 'lake',block(-38,38,-.4,0,-36,36)
    for j in range(4):
        w = 19-j
        yield 'ishi',block(-w,w,j,j+1-.25*(j==3),-w,w)
        for i in range(5):
            z = -w-1+.2*i
            yield 'tread',block(-3,3,j,j+.2*(i+1),z,z+.2)
    for level,a in enumerate((12,10,8)):
        y = 4+8*level
        for k in range(4):
            turn = rotation_matrix(k*pi/2,[0,1,0])
            for role,m in gallery(a):
                yield role,m.apply_transform(turn).apply_translation([0,y,0])
        for i in range(-2*a,2*a):
            if level and (i in range(-4,0) if level==1 else i in range(0,4)):
                for s in (-1,1):
                    yield 'board',block(i/2,(i+1)/2,y-.25,y,*sorted([s*4,s*a]))
            else:
                yield 'board',block(i/2,(i+1)/2,y-.25,y,-a,a)
        for x in range(4-a,a-3,2):
            if abs(x)>2 or level==2:
                yield 'tie',block(x-.18,x+.18,y+7.35,y+7.75,4-a,a-4)
        if level<2:
            for i in range(32):
                z = i/4-4 if not level else 3.75-i/4
                yield 'tread',block(-2+2*level,2*level,y+i/4,y+(i+1)/4,z,z+.25)
    yield 'shinbashira',block(-.45,.45,27.75,32.7,-.45,.45)
    for j,w in enumerate((.67,.98,.8,.54,.39,.22,.1)):
        yield 'gold',block(-w,w,32.7+.4*j,33.1+.4*j,-w,w)
