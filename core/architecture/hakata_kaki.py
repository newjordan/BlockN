"""Hakata Kaki: seven stationary, palace-scale mountain floats. Metres, Y up."""
import numpy as np
from .akita import rod
from .kigumi import block, sori, tokyo
from .woolhall import cut_stock


BAYS = range(-6,7,2)


def chassis():
    # Each long pole retains seven integral tongues, slotted across the grain.
    zs = [-11,*[z+d for z in BAYS for d in (-.2,-.12,.12,.2)],11]
    pole = cut_stock([-.4,-.2,.2,.4],[1,1.8,2.6,2.84,3],zs,
                     lambda i,j,k:not j or i==1 and k%4 and (j,k%4)!=(2,2))
    for x in (-3,3):
        yield 'pole',pole.copy().apply_translation([x,0,0])
    for z in BAYS:
        yield 'head',cut_stock([-6,-3.2,-2.8,2.8,3.2,6],[1.8,2.6],
                              [z-.4,z-.2,z+.2,z+.4],lambda i,j,k:not(i%2 and k==1))
        for x in (-3,3):
            for upper in (False,True):
                m = cut_stock([-.85,-.2,.2,.85],[2.6,2.84],[-.12,.12],lambda *p:True)
                v = m.vertices
                seam = v[:,1]==(2.6 if upper else 2.84)
                v[seam,1] = 2.72+.11*v[seam,0]
                yield 'sunkey' if upper else 'firekey',m.apply_translation([x,0,z])
            # Closed diagonal hemp band: inner soffit bears on tongue crown,
            # bottom return under pole. Alternate hand at successive crossings.
            band = cut_stock([-.56,-.45,.45,.56],[.9,1,3,3.1],[-.05,.05],
                             lambda i,j,k:(i,j)!=(1,1))
            u,_,w = band.vertices.T.copy()
            band.vertices[:,0] = x+u-w
            band.vertices[:,2] = z+u+w
            if z%4:
                band.apply_scale([1,1,-1]).apply_translation([0,0,2*z])
            yield 'hemp',band


def gallery(r,y,silk):
    for a in np.linspace(-r,r,7):
        if a<r:
            yield 'pillar',block(a-.17,a+.17,y,y+4.5,r-.17,r+.17)
            yield from tokyo(a,y+4.5,r,1)
        yield 'picket',block(a-.07,a+.07,y,y+1.1,r+.89,r+1.03)
    for h in (.35,1.1):
        yield 'rail',block(-r-1,r+1,y+h,y+h+.12,r+.87,r+1.05)
    yield 'keta',block(-r,r,y+5.14,y+5.54,r-.23,r+.23)
    for j in range(12):
        a = -r+(j+.5)*r/6
        d = r/12-.018
        h = y+3.56-.42*np.cos(a*np.pi*3/r)
        yield silk,block(a-d,a+d,h,y+5.14,r+.24,r+.31)
        yield 'gold',block(a-d,a+d,h,h+.09,r+.31,r+.34)
        if j%2:
            continue
        yield "hook",block(a-.05,a+.05,y+4.86,y+4.96,r+.31,r+.69)
        yield 'cord',rod((a,y+3,r+.62),(a,y+4.86,r+.62),.028)
        yield 'lamp',rod((a,y+2.22,r+.62),(a,y+3,r+.62),.28)
        for b in (2.14,3):
            yield 'cap',rod((a,y+b,r+.62),(a,y+b+.08,r+.62),.21)


def mountain(n,silk):
    yield from chassis()
    for x in (-3,3):
        for z in (-5,5):
            yield 'stand',block(x-.6,x+.6,0,1,z-.35,z+.35)
    for x in (-5,-1.75,0,1.75,5):
        yield 'joist',block(x-.32,x+.32,2.6,3.2,-7,7)
    for i in range(n):
        y,r = 3.4+6*i,5-.5*i
        for j in range(-28,28):
            a = (r+2)/28
            yield 'board',block(-r-2,r+2,y-.2,y,j*a,(j+1)*a)
        for x in (-2,2):
            for z in (-2,2):
                yield 'mast',block(x-.26,x+.26,y,y+5.54,z-.26,z+.26)
            yield 'tie',block(x-.26,x+.26,y+5.54,y+5.8,-r-1.5,r+1.5)
        for t in range(4):
            for role,m in gallery(r,y,silk):
                for _ in range(t):
                    m.vertices[:,[0,2]] = m.vertices[:,[2,0]]*[1,-1]
                yield role,m
        top = i==n-1
        yield from sori(r+2.4,r+2.4,r+2.24 if top else 2.1,6 if top else 1.26,y+4.38,9 if top else 5)
    yield 'spire',block(-.16,.16,y+5.8,y+12,-.16,.16)
    # A hammered crescent, flaring from a thick root into narrow horns.
    for j in range(-24,24):
        m = block(0,1,0,1,-.18,.18)
        a,b,_ = m.vertices.T.copy()
        theta = (j+a)*.096
        radius = 2.45+b*(.98-.037*abs(j+a))
        m.vertices[:,0] = radius*np.sin(theta)
        m.vertices[:,1] = y+14.2-radius*np.cos(theta)
        m.invert()
        yield 'gold',m


def members():
    yield 'court',block(-53,53,-.5,0,-40,40)
    for i,(x,z,n) in enumerate([(0,0,6),(-24,1,5),(24,1,5),(-39,-24,4),(39,-24,4),(-16,26,3),(16,26,3)]):
        for role,m in mountain(n,('red','jade','indigo')[i%3]):
            yield role,m.apply_translation([x,0,z])
