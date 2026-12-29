"""Nam River lantern flotilla. Imagined Jinju festival architecture, metres Y up."""
import numpy as np
from .chichibu import spin, roundwood
from .kaifeng_deng import roof
from .nara_tokae import facet
from .kigumi import block, solid, _U, _V, _W
from .woolhall import cut_stock


def davit():
    """Double through tongues, common square pin drawn 9 mm towards the shoulder."""
    x = [-.6,-.41,-.34,-.18,-.11,.11,.18,.34,.41,.6]
    y = [7.6,7.94,8.1,8.44]
    z = [11.4,11.92,12.08,12.6]
    def draw(m):
        v = m.vertices
        v[:,2] += .009*np.isin(abs(v[:,0]),[.18,.34])*np.isin(v[:,2],z[1:3])
        return m
    def tine(i):
        return i in (1,2,3,5,6,7)
    yield 'pile',draw(cut_stock(x,[-.7,*y,9.5],z,lambda i,j,k:
        not (1<=j<=3 and tine(i) or j==2 and k==1)))
    yield 'boom',draw(cut_stock(x,y,[11.12,*z,17.6],lambda i,j,k:
        k==4 or tine(i) and not (j==1 and k==2)))
    yield 'peg',draw(cut_stock([-.84,*x,.84],y[1:3],z[1:3],lambda *p:True))


def boat():
    # Strakes follow a rising keel and flare outward at each successive course.
    for j in range(-10,10):
        u = (j+_U)/10
        h = 1.25+1.42*u**4
        w = .87-.76*u**4
        yield 'keel',solid(np.column_stack((4.5*u,h+.18*_V,17+w*(2*_W-1))))
        for s in (-1,1):
            for k in range(5):
                d = (k+_V)*.17
                yield 'gold' if k==4 else 'hull',solid(np.column_stack((
                    4.5*u,h+.18+d,17+s*(w+.35*d-.05)+.1*(_W-.5))))
    for i in range(-3,4):
        x = .72*i
        yield 'stem',block(x-.05,x+.05,1.43+1.42*(x/4.5)**4,2.56,16.95,17.05)
        for j in range(3-abs(i)//2):
            a = 2.56+j*.98
            yield 'silk' if (i+j)%2 else 'amber',roundwood(.33,.86,x,a,17)
            yield 'cap',roundwood(.35,.12,x,a+.86,17)
    for s in (-1,1):
        x = 2.7*s
        yield 'yoke',block(x-.1,x+.1,2.464032,2.69,15.9,18.1)
        yield 'rope',block(x-.05,x+.05,2.69,7.6,16.95,17.05)


def gallery(r,top):
    yield 'deck',facet(.01,r+1,-.5,.5)
    yield 'rail',facet(r+.73,r+.91,1.25,.16)
    for i in range(-10,11):
        x = i*.039*r
        yield 'picket',block(x-.06,x+.06,0,1.25,r+.75,r+.89)
    for s in (-1,1):
        x = s*.225*r
        yield 'mast',block(x-.39,x+.39,0,6.8,r-.39,r+.39)
        for j in range(3):
            a = 7.4+.7*j
            w = .65+.37*j
            yield 'dou',block(x-.34,x+.34,a,a+.2,r-.34,r+.34)
            yield 'gong',block(x-w,x+w,a+.2,a+.44,r-.24,r+.24)
            for b in (x-w+.2,x,x+w-.2):
                yield 'arm',block(b-.16,b+.16,a+.44,a+.7,r-.63,r+w+.65)
                if b!=x and j<2:
                    yield 'dou',block(b-.2,b+.2,a+.7,a+.9,r-.24,r+.24)
    yield 'tie',facet(r-.45,r+.45,6.8,.6)
    # Eight spoke pairs carry concentric ceiling frames back to the tie ring.
    for side in (-1,1):
        z = 1.25+(r-1.7)*_W
        yield 'spoke',solid(np.column_stack((side*.21*z+.22*(_U-.5),6.8+.6*_V,z)))
    yield 'hub',facet(.01,1.25,6.8,.6)
    for j in range(6):
        a = 1.25+j*(r-1.9)/6
        yield 'frame',facet(a,a+.19,7.4,.21)
    yield 'purlin',facet(r-.7,r+2,9.5,.36)
    profile = [(r+4,9.65,2.1),(r+3,9.63,1.1),(r+2,9.86,.46),(r,10.5,.16),
               (r-2,11.6,0)]
    if not top:
        yield "collar",facet(r-2.5,r-2,11.42,.18)
    if top:
        profile += [(4,14,0),(2,17,0),(.2,21,0)]
    yield from roof(profile)
    for a,h,k in profile[:-1]:
        yield 'gold',roundwood(.16,.49,a*np.tan(np.pi/8),h+k,a)


def pavilion(n):
    for i in range(8):
        rot = spin(np.pi*i/4)
        for x in (-2.7,2.7):
            for role,m in davit():
                yield role,m.apply_translation([x,0,0]).apply_transform(rot)
        for role,m in boat():
            yield role,m.apply_transform(rot)
        for j in range(n):
            for role,m in gallery(12-j*1.25,j==n-1):
                yield role,m.apply_translation([0,10+12.1*j,0]).apply_transform(rot)
    y = 31+12.1*(n-1)
    yield 'spire',roundwood(.25,4,0,y-.3,0)
    for j in range(6):
        yield 'gold',roundwood(1-.14*j,.26,0,y+.55*j,0)


def members():
    yield 'river',block(-112,112,-1,-.7,-55,52)
    for j in range(-2,3):
        for role,m in pavilion(4-abs(j)):
            yield role,m.apply_translation([43*j,0,-15*abs(j)])
