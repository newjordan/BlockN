"""Beom — an imagined Korean mountain lecture court, metres, Y vertical."""
import numpy as np
import trimesh
from .kigumi import block
from .garan import slope, place
from .woolhall import cut_stock
from .stave import _round_stock as disc


def gongpo(draft=.025):
    """Diagonal pine cross: opposing half housings, one top-driven square drift."""
    if not 0 < draft < .06:
        raise ValueError('drift draft')
    cheek = [-.28,-.09,.09,.28]
    long = [-1.94,*cheek,1.94]
    bed = [0,.34,.68]
    def setout(m):
        x,y,z = m.vertices.copy().T
        bore = np.isclose(abs(x),.09)&np.isclose(abs(z),.09)
        factor = np.where(bore,1+draft*y/(.68*.09),1)/np.sqrt(2)
        m.vertices[:,0] = (x-z)*factor
        m.vertices[:,2] = (x+z)*factor
        return m
    yield 'swallow',setout(cut_stock(long,bed,cheek,lambda i,j,k:
        i in (0,4) or (not j and (i,k)!=(2,1))))
    yield 'lotus',setout(cut_stock(cheek,bed,long,lambda i,j,k:
        k in (0,4) or (j and (i,k)!=(1,2))))
    yield 'drift',setout(cut_stock(cheek[1:3],[*bed,.86],cheek[1:3],lambda *_:True))


def roof(w,d,h,well=0):
    # Hip breaks lie on cell diagonals; the two surfaces share every course edge.
    def rise(x,z):
        r = np.maximum(abs(x)-w+d,abs(z))
        return h+.86+.052*(d-r)**2+.075*np.maximum(0,abs(x)-w+3)**2
    for i in range(-2*w,2*w):
        x = i*.5
        for j in range(-2*d,2*d):
            z = j*.5
            if max(abs(x+.25),abs(z+.25))<well:
                continue
            yield slope('kawara',x,x+.5,z,z+.5,rise,.15)
            if abs(z+.25)>=abs(x+.25)-w+d:
                yield slope('cap',x+.19,x+.31,z,z+.5,lambda a,b:rise(a,b)+.15,.08)
            else:
                yield slope('cap',x,x+.5,z+.19,z+.31,lambda a,b:rise(a,b)+.15,.08)
            if not i%2 and not j%2:
                yield slope('jade',x,x+1,z,z+1,lambda a,b:rise(a,b)-.25,.25)
    if not well:
        y = rise(0,0)+.14
        yield 'ridge',block(-w+d-.4,w-d+.4,y,y+.55,-.27,.27)
        for j in range(5):
            yield 'gold',disc([0,y+.55+j*.4,0],[0,y+.95+j*.4,0],.55-.09*j)


def frame(a,b,h,foot):
    stock = list(gongpo())
    for x in range(-a,a+1,4):
        for z in range(-b,b+1,4):
            if abs(x)!=a and abs(z)!=b:
                continue
            yield 'pad',block(x-.52,x+.52,foot,foot+.38,z-.52,z+.52)
            yield 'pine',disc([x,foot+.38,z],[x,h-1.12,z],.37)
            yield 'red',block(x-.49,x+.49,h-1.12,h-.68,z-.49,z+.49)
            for role,m in stock:
                yield role,m.copy().apply_translation([x,h-.68,z])
            for s in (-1,1):
                for t in (-1,1):
                    u,v = x+s*1.12,z+t*1.12
                    yield 'gold',block(u-.25,u+.25,h,h+.28,v-.25,v+.25)
            if abs(z)==b and x<a:
                yield 'jade',block(x,x+4,h-1.62,h-1.12,z-.19,z+.19)
            if abs(x)==a and z<b:
                yield 'jade',block(x-.19,x+.19,h-1.62,h-1.12,z,z+4)
    for z in (-b,b) if a==b else range(-b,b+1,4):
        for t in (-1,1):
            u = z+t*1.12
            yield 'red',block(-a-1.6,a+1.6,h+.28,h+.61,u-.25,u+.25)


def hall(a):
    yield from frame(a,6,8,0)
    yield from roof(a+3,9,8)
    for x in range(-a,a,4):
        for j in range(44):
            z = -6.6+j*.3
            yield 'board',block(x,x+4,0,.32,z,z+.3)
        for s in (-1,1):
            if s<0 and -4<=x<4:
                continue
            z = s*6
            for j in range(15):
                u = x+.6+j*.2
                yield 'lattice',block(u-.04,u+.04,.32,6.38,z-.06,z+.06)
            for j in range(14):
                y = .36+j*.45
                yield 'red',block(x+.28,x+3.72,y,y+.08,z-.1,z+.1)
        for j in range(6):
            z = -3.8+j*1.2
            yield 'desk',block(x+.2,x+3.8,.32,.83,z,z+.54)
    for x in range(-a,a+1,4):
        yield 'beam',block(x-.19,x+.19,8.61,9,-6.6,6.6)
        for z in (-4,0,4):
            yield 'king',block(x-.15,x+.15,9,8.61+.052*(9-abs(z))**2,z-.15,z+.15)


def belfry():
    for n,a in enumerate((8,6,4)):
        h = 10+n*7
        yield from frame(a,a,h,h-5.96 if n else 0)
        if n:
            for s in (-1,1):
                for t in (-1,1):
                    u = s*(a+2)+t*1.12
                    yield 'red',block(u-.25,u+.25,h-6.72,h-6.39,-a-.88,a+.88)
                yield 'tie',block(-a-2,a+2,h-6.39,h-5.96,s*a-.52,s*a+.52)
                yield 'tie',block(s*a-.52,s*a+.52,h-6.39,h-5.96,-a+.52,a-.52)
        yield from roof(a+4,a+4,h,a-1 if n<2 else 0)
    yield 'beam',block(-8.5,8.5,8.92,9.32,-.32,.32)
    yield 'gold',disc([0,7,0],[0,8.92,0],.24)
    profile = [(0,7.5),(1.45,7.3),(2,6.7),(2.42,2),(2.7,1.5),(2.43,1.5),
               (2.2,2),(1.78,6.6),(1.35,7),(0,7.2)]
    bell = trimesh.creation.revolve(profile,sections=64)
    if bell.volume<0:
        bell.invert()
    yield 'bronze',bell.apply_transform(trimesh.transformations.rotation_matrix(-np.pi/2,[1,0,0]))
    for j in range(36):
        t = j*np.pi/18
        for y in (5.5,6,6.5):
            p = np.array([np.cos(t),0,np.sin(t)])
            yield 'gold',disc(p*2+[0,y,0],p*2.24+[0,y,0],.105)


def members():
    for n,(lo,hi) in enumerate(((-22,18),(18,52),(52,86))):
        y = n*5
        yield 'ishi',block(-43,43,-2,y,lo,hi)
        if n:
            for i in range(25):
                yield 'approach',block(-5,5,y-5,y-4.8+.2*i,lo-10+.4*i,lo-9.6+.4*i)
        groups = [(belfry(),0,-6,0)] if not n else (
            [(hall(12),s*25,35,1 if s<0 else 3) for s in (-1,1)] if n==1 else [(hall(28),0,69,0)])
        for stock,x,z,r in groups:
            for role,m in place(stock,x,z,r):
                yield role,m.apply_translation([0,y,0])
