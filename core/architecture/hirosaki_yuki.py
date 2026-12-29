"""Tsugaru snow citadel, conjectural cruciform suspension precinct. Y up, metres."""
import numpy as np
from .kigumi import block, sori, tokyo, wedged_bent
from .oji_kitsune import lantern
from .woolhall import cut_stock


def soffit(x):
    # Straight facets between metre stations of the funicular polygon.
    a = np.floor(x)
    return 9.9+3*(a*a+(2*a+1)*(x-a))/169


def chord():
    """Three hinoki lengths. Reversed tables resist pullout; twin oak pins per seam."""
    xs = sorted(set(range(-13,14)) | {c+d for c in (-5,5) for d in (-.48,-.32,.32,.48)})
    ys = [0,.18,.36,.54]
    zs = [-.24,-.1,.1,.24]
    def owner(i,j,k):
        x = (xs[i]+xs[i+1])/2
        for n,c in enumerate((-5,5)):
            d = x-c
            if .32<abs(d)<.48 and k==1:
                return -1
            # Lower lip projects right, upper lip left; raised toe at either nose.
            if d<-1 or (-1<d<1 and j<(1 if d<0 else 2)):
                return n
        return 2
    for n,r in enumerate(('west','heart','east')):
        m = cut_stock(xs,ys,zs,lambda i,j,k: owner(i,j,k)==n)
        m.vertices[:,1] += soffit(m.vertices[:,0])
        yield r,m
    for c in (-5,5):
        for d in (-.4,.4):
            h = soffit(c+d)
            yield 'oak',block(c+d-.08,c+d+.08,h-.14,h+.68,-.1,.1)


def bridge():
    for s in (-1,1):
        z = s*2.4
        for r,m in chord():
            yield r,m.apply_translation([0,0,z])
        for i in range(-12,13,2):
            m = cut_stock([i-.12,i,i+.12],[7.68,10],[z-.12,z+.12],lambda *_: True)
            x,y,_ = m.vertices.T
            y[y>9] = soffit(x[y>9])
            yield 'drop',m
            yield from lantern(i,9,z-.49*s,.26)
            yield 'peg',block(i-.05,i+.05,8.87,9,min(z,z-.49*s)-.06,max(z,z-.49*s)+.06)
        for i in range(-12,12,2):
            yield "rail",block(i+.12,i+1.88,8.87,9,z-.1,z+.1)
        for i in (-13,13):
            yield 'anchor',block(i-.32,i+.32,8,12.9,z-.33,z+.33)
            yield 'lock',block(i-.32,i+.32,12.9,13.6,z-.33,z+.33).apply_translation([np.sign(i)*.32,0,0])
    for i in range(-12,13,2):
        yield 'bearer',block(i-.2,i+.2,7.32,7.68,-2.8,2.8)
    for z in (-1.5,0,1.5):
        yield 'stringer',block(-13,13,7.68,7.84,z-.13,z+.13)
    for i in range(-52,52):
        yield 'deck',block(i/4,(i+1)/4,7.84,8,-2.21,2.21)


def tower(levels):
    for i in range(10):
        # battered snow island
        a = 9+2*(1-i/10)**2
        for j in range(12):
            for s in (-1,1):
                l = a*(j/6-1)
                yield 'ishi',block(l,l+a/6,.75*i,.75*i+.75,s*(a-.4)-.4,s*(a-.4)+.4)
                l *= (a-.8)/a
                yield 'ishi',block(s*(a-.4)-.4,s*(a-.4)+.4,.75*i,.75*i+.75,l,l+(a-.8)/6)
    yield 'snow',block(-9,9,7.5,7.72,-9,9)
    for n in range(levels):
        y = 8+7*n
        a = 7-.65*n
        last = n==levels-1
        for i in range(48):
            x = (i-24)/3
            for lo,hi in ([(-8,-3.5),(3.5,8)] if n and (24<=i<29 if n%2 else 19<=i<24) else [(-8,8)]):
                if abs(x+1/6)<a+1:
                    yield 'board',block(x,x+1/3,y-.28,y,max(lo,-a-1),min(hi,a+1))
        for z in (-a,-1.8,1.8,a):
            yield from wedged_bent(a,z,y,y+6)
            if not last:
                spans = [(-a+.2,a-.2)] if abs(z)>3.5 else [(-a+.2,-5/3 if n%2 else 0),(0 if n%2 else 5/3,a-.2)]
                for l,h in spans:
                    yield "joist",block(l,h,y+6.36,y+6.72,z-.13,z+.13)
            for s in (-1,1):
                yield from tokyo(s*a,y+6,z,1 if z>=0 else -1)
        for s in (-1,1):
            yield 'keta',block(s*a-.2,s*a+.2,y+6.64,y+6.72,-a-.7,a+.7)
        for t in range(4):
            def wall():
                for s in (-1,1):
                    l,h = sorted((s*2.7,s*a))
                    yield 'plaster',block(l,h,y,y+2,-a-.3,-a-.2)
                    yield 'plaster',block(l,h,y+4,y+5.1,-a-.3,-a-.2)
                    yield 'paper',block(l,h,y+2,y+4,-a-.3,-a-.2)
                    for x in np.linspace(l,h,14):
                        yield 'renji',block(x-.04,x+.04,y+2,y+4,-a-.38,-a-.3)
                if n:
                    yield 'rail',block(-a,a,y+1,y+1.16,-a-.73,-a-.55)
                    for x in np.linspace(-a,a,25):
                        yield 'baluster',block(x-.06,x+.06,y,y+1,-a-.7,-a-.58)
            yield from turn(wall(),t)
        if not last:
            for i in range(28):
                x = -5/3 if n%2 else 0
                z = 3.25-i/4 if n%2 else -3.5+i/4
                yield 'tread',block(x,x+5/3,y+i/4,y+(i+1)/4,z,z+.25)
        else:
            yield 'mast',block(-.34,.34,y,y+13,-.34,.34)
            yield from lantern(0,y+13,0,.65)
        for role,m in sori(a+2,a+2,a+1.66 if last else 2.65,5.6 if last else 1.75,y+5.35,16 if last else 10):
            if role=='kawara' and np.max(abs(m.vertices[:,[0,2]]))<a+1.68:
                yield 'snow',m.copy().apply_translation([0,.16,0])
            yield role,m


def turn(stream,t,offset=0):
    for r,m in stream:
        m.vertices[:,0] += offset
        for _ in range(t):
            m.vertices[:,[0,2]] = m.vertices[:,[2,0]]*[-1,1]
        yield r,m


def members():
    yield 'ice',block(-55,55,-.6,0,-55,55)
    yield from tower(5)
    for t in range(4):
        yield from turn(bridge(),t,21)
        yield from turn(tower(3),t,42)
