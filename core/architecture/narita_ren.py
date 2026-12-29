"""Narita Ren: speculative mountainside taiko stair. Metres, Y up."""
from math import pi, sin, cos
import numpy as np
import trimesh
from .garan import place
from .kigumi import sori, mitesaki
from .mino import sleeve
from .woolhall import block, cut_stock
from .tahoto import tower

LEVELS = range(6)


def lock(draw=.012):
    """Twin prongs; installed square oak peg bows into both offset bores."""
    X = [-1.2,-.42,-.37,-.21,-.16,.16,.21,.37,.42,1.2]
    Y = [7,7.42,7.62,8]
    Z = [-.6,-.29,.29,.6]
    def bend(m):
        x,y,z = m.vertices.T
        y[(abs(z)<.3)&(y>7.4)&(y<7.7)] -= draw
        return m
    def prong(i,k):
        return i in (1,2,3,5,6,7) and k==1
    yield 'lintel',bend(cut_stock(X,Y,Z,lambda i,j,k:not prong(i,k) and not(i in (2,6) and j==1)))
    yield 'fork',bend(cut_stock([-.52,*X[1:-1],.52],[6,*Y],[-.52,-.29,.29,.52],
                               lambda i,j,k:j==0 or prong(i,k) and not (j==2 and i in (2,6))))
    for i in (2,6):
        yield 'peg',bend(cut_stock(X[i:i+2],Y[1:3],[-.85,*Z,.85],lambda *p:True))


def drum(x):
    # Staves bulge at the waist, with iron hoops at both hide edges.
    for i in range(48):
        m = block(0,1,0,1,-1.5,1.5)
        u,v,z = m.vertices.T.copy()
        a = (i+u)*pi/24
        for side in (-1,1):
            depth = (z+1.5)/2
            r = 1.98+.19*v-.19*depth/1.5
            stave = m.copy()
            stave.vertices[:] = np.column_stack((x+r*np.sin(a),4+r*np.cos(a),depth*side))
            if side<0:
                stave.invert()
            yield 'stave' if i%2 else 'cedar',stave
            t = (i+.5)*pi/24
            yield 'stud',block(-.05,.05,-.05,.05,-.04,.04).apply_translation(
                [x+1.88*sin(t),4+1.88*cos(t),side*1.64])
    for side in (-1,1):
        yield 'hide',trimesh.creation.cylinder(1.98,.1,sections=48).apply_translation([x,4,side*1.55])
        yield 'hoop',trimesh.creation.annulus(1.98,2.05,.1,sections=48).apply_translation([x,4,side*1.55])
    for s in (-1,1):
        a = x+1.32*s
        yield 'sling',block(a-.1,a+.1,5.55,6.8,-.15,.15)
        yield 'yoke',block(a-.16,a+.16,6.8,7,-2,2)
        yield 'ear',block(a-.2,a+.2,0,.84,-2.2,-1.68)
        yield 'eye',sleeve(.4,.11,.26,False,True).apply_translation([a,1.1,-1.94])
    yield 'pin',sleeve(3.2,.025,.11).apply_translation([x,1.1,-1.94])


def pavilion():
    for s in (-1,1):
        z = s*2
        for x in (-6,0,6):
            yield 'ishi',block(x-.7,x+.7,0,.4,z-.7,z+.7)
            yield 'pillar',block(x-.52,x+.52,.4,6,z-.52,z+.52)
            yield from place(lock(),x,z)
            yield from mitesaki(x,8,z,s)
        for x in (-3,3):
            yield 'tie',block(x-1.8,x+1.8,7,8,z-.6,z+.6)
        yield 'plate',block(-7,7,9.8,10.2,s*3.8-.24,s*3.8+.24)
        yield from drum(3*s)
    yield from sori(8,5.2,4.9,3,10,9)
    yield 'ridge',block(-3.2,3.2,13,13.45,-.31,.31)


def pivots():
    i = 0
    for n in LEVELS:
        for base in (-11,11):
            for x in (-3,3):
                for d in (-.56,.56):
                    yield i,np.array([base+x+d,4*n+1.1,14*n-1.94]),[-1,0,0]
                    i += 1


def stroke(time,i):
    phase = pi*(time-i//8/6)+i%2*pi/2
    return .95*np.minimum(1,np.minimum(time,8-time)*3)*np.sin(phase)**2


def moving():
    for i,p,_ in pivots():
        yield 'hub',sleeve(.64,.12,.22,False,True).apply_translation(p)
        yield 'bachi',block(-.11,.11,.22,2.7,-.11,.11).apply_translation(p)
        yield 'mallet',block(-.2,.2,2.7,3.1,-.23,.34).apply_translation(p)


def raised(parts,h):
    for role,m in parts:
        yield role,m.apply_translation([0,h,0])


def members():
    for n in LEVELS:
        z,h = 14*n,4*n
        yield 'bank',block(-20,20,-1,h,z-5,z+9)
        for x in (-11,11):
            yield from raised(place(pavilion(),x,z),h)
        for j in range(20):
            a = z+1+j*.4
            yield 'ascent',block(-3,3,h,h+.2*(j+1),a,a+.4)
            for s in (-1,1):
                x = 2.9*s
                y = h+.2*(j+1)
                yield 'rail',block(x-.07,x+.07,y,y+1,a+.12,a+.28)
                yield 'red',block(x-.1,x+.1,y+1,y+1.15,a,a+.4)
    yield 'bank',block(-20,20,-1,24,79,109)
    yield from raised(place(tower(),0,94),24)
    yield from moving()
