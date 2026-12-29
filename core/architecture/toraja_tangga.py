"""Tangga — speculative Toraja-inspired assembly stair and seven bamboo saddles."""
import numpy as np
from .garan import slope, place
from .woolhall import block, cut_stock


def height(z):
    # Flat bearing lands, pitched intervening chords.
    stations = np.arange(-16,17,4)
    return np.interp(z,np.repeat(stations,2)+np.tile([-.6,.6],9),
                     np.repeat(16+12*(abs(stations)/16)**3,2))


def fork(w=.09):
    """Two inlaid butterfly keys bridge the laminated bamboo spine and fork cheeks."""
    if not .06 <= w <= .13:
        raise ValueError('key waist')
    x = [-.6,-.5,-.3,-.1,.1,.3,.5,.6]
    y = [-1.6,-.8,-.28,0]
    z = [-.6,-w,w,.6]

    def flare(m):
        a,_,c = m.vertices.T
        mask = np.abs(c)<.2
        c[mask] *= 1+4*np.abs(np.abs(a[mask])-.3)
        return m

    def stock(i,j,k):
        return not (j==2 and k==1 and i in (1,2,4,5))

    yield 'fork',flare(cut_stock(x,y,z,lambda i,j,k: stock(i,j,k) and
                                (j==0 or i<2 or i>4)))
    yield 'spine',flare(cut_stock(x[2:6],y[1:],z,lambda i,j,k: stock(i+2,j+1,k)))
    for a in (1,4):
        yield 'butterfly',flare(cut_stock(x[a:a+3],y[2:],z[1:3],lambda *_: True))


def sail():
    # Stagger colour across the split bamboo courses; pair each tip on the same chord.
    def skin(x,z):
        return height(z)-.93*np.maximum(0,abs(x)-.6)
    for j in range(-32,32):
        a,b = j*.5,(j+1)*.5
        cuts = [a]+[t for t in (round(a/4)*4-.6,round(a/4)*4+.6) if a<t<b]+[b]
        for lo,hi in zip(cuts,cuts[1:]):
            for i in range(-30,30):
                role = ('red' if abs(i+.5)>28 else 'gold') if j in (-32,31) else (
                    'red' if abs(i+.5)>29 else ('reed','straw','reed','smoke')[(i+j//4)%4])
                yield slope(role,i*.3,(i+1)*.3,lo,hi,skin,.18)
            yield slope('crest',-.22,.22,lo,hi,lambda x,z: height(z)+.18,.45)


def hall():
    yield from sail()
    for j in range(-4,5):
        z = 4*j
        h = height(z)
        for role,m in fork():
            yield role,m.apply_translation([0,h,z])
        if j<4:
            yield slope('link',-.3,.3,z+.6,z+3.4,lambda x,z: height(z)-.8,.8)
        yield 'mast',block(-.42,.42,0,h-1.6,z-.42,z+.42)
        for s in (-1,1):
            a,b = sorted((.6*s,9*s))
            yield slope('rib',a,b,z-.18,z+.18,lambda x,z:h-.93*(abs(x)-.6)-.4,.4)
            x = 6*s
            yield 'pillar',block(x-.24,x+.24,0,h-.93*5.4-.4,z-.24,z+.24)
            yield 'tie',block(*sorted((s*.42,x-s*.24)),3.5,4,z-.2,z+.2)
            for y in (1,3,5.6,7):
                yield 'gold',block(x-.27,x+.27,y,y+.16,z-.27,z+.27)
            if j<4:
                yield 'rail',block(x-.13,x+.13,5.5,5.72,z+.24,z+3.76)
                for k in range(12):
                    t = z+.26+.29*k
                    yield 'red' if k%3 else 'ink',block(x-.1,x+.1,4.2,5.5,t,t+.16)
    for i in range(-40,40):
        for a,b in [(-5.76,-.42),(.42,5.76)]:
            yield 'board',block(a,b,4,4.2,i*.4,(i+1)*.4)
    # Stepped lozenge friezes beneath the projecting saddle tips.
    for s in (-1,1):
        for i in range(-24,24):
            for k in range(5):
                pitch = (height(14)-8-.93*max(0,.25*abs(i+.5)-.6))/5
                y = 8+k*pitch
                yield ('ink','gold','red','ink','ivory')[int(abs(abs(i+.5)%8-4)+k)%5],block(
                    i*.25,(i+1)*.25,y,y+pitch,14*s-.14,14*s+.14)
        if s>0:
            continue
        for j in range(20):
            yield 'tread',block(.42,4.42,0,.21*(j+1),*sorted((s*(22-.3*j),s*(21.7-.3*j))))


def members():
    yield 'earth',block(-48,48,-2,0,-56,103)
    for j in range(3):
        z = 36*j-36
        for s in (-1,1):
            yield 'ishi',block(*sorted((s*6,s*46)),0,6*(j+1),z-18,z+18)
            for role,m in place(hall(),28*s,z,3 if s>0 else 1):
                yield role,m.apply_translation([0,6*(j+1),0])
        for k in range(30):
            t = z-18+k*.4
            yield 'tread',block(-6,6,0,6*j+.2*(k+1),t,t+.4)
        yield 'ishi',block(-6,6,0,6*(j+1),z-6,z+18)
    yield 'ishi',block(-46,46,0,18,54,102)
    for role,m in place(hall(),0,78,scale=1.4):
        yield role,m.apply_translation([0,18,0])
