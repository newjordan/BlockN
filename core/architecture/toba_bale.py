"""Bale — speculative Batak Toba council flotilla. Y up, metres."""
import numpy as np
from .garan import place, slope
from .hida import timber
from .kigumi import block
from .woolhall import cut_stock


def fork(h=8, taper=.04):
    """Fork seat at datum. Opposed square drift keys taper through both jaws."""
    y = [-h,0,.34,.56,1]
    z = [-.6,-.42,-.2,.2,.42,.6]
    post = cut_stock([-.68,-.32,.32,.68],y,z,
                     lambda i,j,k: not ((i==1 and j) or (j==2 and k in (1,3))))
    saddle = cut_stock([-.32,.32],y[1:],z,lambda i,j,k: j!=1 or k not in (1,3))
    for role,m in [('fork',post),('saddle',saddle),('drift',block(-1,1,.34,.56,-.42,-.2)),
                   ('drift',block(-1,1,.34,.56,.2,.42))]:
        x,v,w = m.vertices.T
        mask = (v==.34)|(v==.56)
        v[mask] += taper*x[mask]*np.sign(w[mask])*np.sign(v[mask]-.45)
        yield role,m


def crest(z):
    # Level seats joined by inclined lengths of ridge stock.
    u = np.abs(z)
    i = np.floor(u/4)
    return 17+.38*(i*i+(2*i+1)*np.clip((u-4*i-.6)/2.8,0,1))


def roof(x,z):
    t = 1-np.abs(x)/10
    return 8.6+.004*z*z+t**1.42*(crest(z)-7.4-.004*z*z)


def house():
    for z in range(-16,17,4):
        h = crest(z)
        yield from place(((r,m.apply_translation([0,h,0])) for r,m in fork(h-9)),0,z)
        if z<16:
            yield slope('spine',-.32,.32,z+.6,z+3.4,lambda x,v:crest(v),1)
        yield 'tie',block(-9,9,8.4,9,z-.35,z+.35)
        for x in range(-8,9,4):
            yield 'pile',block(x-.33,x+.33,-3,3.1,z-.33,z+.33)
            if abs(x)==8:
                yield 'column',block(x-.3,x+.3,3.4,8.4,z-.3,z+.3)
        for s in (-1,1):
            yield 'brace',timber((7*s,9,z),(.62*s,h-1,z),.21)
    for i in range(-34,34):
        yield 'deck',block(-8.4,8.4,3.1,3.4,i/2,i/2+.5)
    for s in (-1,1):
        for i in range(20):
            a,b = sorted((s*i/2,s*(i+1)/2))
            for j in range(-40,40):
                role,m = slope(('palm','char','reed')[(i+j*j)%3],a,b,j/2,j/2+.5,roof,.32)
                x,y,z = m.vertices.T
                z += np.sign(z)*np.maximum(abs(z)-16,0)*(1-abs(x)/10)
                yield role,m
            for z in range(-16,17,2):
                yield slope('rib',a,b,z-.1,z+.1,lambda x,v:roof(x,v)-.2,.2)
        for j in range(-32,32):
            z = j/2
            for lo,hi in ((3.4,5),(7,8.5)) if j%8 in (2,3,4,5) else [(3.4,8.5)]:
                yield 'wall',block(8*s-.12,8*s+.12,lo,hi,z,z+.5)
            if j%2:
                yield 'ivory',timber((8.2*s,4,z),(8.2*s,4.7,z+.5),.065)
                yield 'red',timber((8.2*s,4.7,z+.5),(8.2*s,4,z+1),.1)
        for j in range(-16,16):
            x = j/2
            if s>0 or abs(x+.25)>1.5:
                yield 'wall',block(x,x+.5,3.4,8.4,16*s-.12,16*s+.12)
            # Rake the decorated gable out towards the high prow.
            for k in range(14):
                m = block(x,x+.5,k/14,(k+1)/14,-.09,.09)
                u,v,w = m.vertices.T
                w += s*(16+2*v*(1-abs(u)/10))
                v[:] = 8.4+v*(roof(u,18)-8.4)
                yield ('red','char','ivory','red','char','char','red')[(k+abs(2*j+1)//2)%7],m
        for j in range(12):
            b = (0,roof(0,20),24*s)
            t = j/12
            yield 'red' if j%2 else 'ivory',timber((0,b[1]+3*t,b[2]+3*t*s),
                                                   (0,b[1]+3*t+.25,b[2]+(3*t+.25)*s),.24)
        for j in range(-7,8):
            for i in (2,4,6):
                x,z = i*s,2*j
                yield 'mat',block(x-.78,x+.78,3.4,3.51,z-.8,z+.8)
                yield 'cushion',block(x-.44,x+.44,3.51,3.73,z-.39,z+.39)
    for i in range(16):
        yield 'step',block(-1.6,1.6,.2*i,.2*i+.2,-25+i/2,-24.5+i/2)
    for s in (-1,1):
        yield 'stringer',timber((s*1.25,-.18,-25),(s*1.25,3.02,-17),.14)


SITES = [(-60,10,1),(-32,21,1.2),(0,12,1.6),(32,21,1.2),(60,10,1)]


def members():
    yield 'lake',block(-85,85,-5,-1.6,-50,62)
    for x,z,k in SITES:
        yield from place(house(),x,z,scale=k)
        for i in range(-6,6):
            yield 'walk',block(x+i/2,x+i/2+.5,-.24,0,-30,z-25*k)
        for a in range(-29,int(z-25*k),4):
            for b in (-2,2):
                yield 'pile',block(x+b-.2,x+b+.2,-3,-.24,a-.2,a+.2)
    for i in range(-140,140):
        yield 'walk',block(i/2,i/2+.5,-.24,0,-36,-30)
        if not i%6:
            for z in (-35,-31):
                yield 'pile',block(i/2-.2,i/2+.2,-3,-.24,z-.2,z+.2)
