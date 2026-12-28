"""Nagano-inspired pilgrimage hall. Interpretive kaidan circuit, metres, Y up."""
from core.architectural_geometry import extrude_profile
from .kigumi import block, mitesaki, sori, wedged_bent
from .koya import light


def landing():
    """Two triangular slabs; two vertical double-flare locks along the bias."""
    def slab(points):
        m = extrude_profile(points,.32)
        m.vertices[:] = m.vertices[:,[0,2,1]]*[1,1,-1]-[0,.16,0]
        return m
    for s in (-1,1):
        seam = [(-1,-1)]
        for c in (-.45,.45):
            for u,v in [(-.08,0),(-.16,.21),(.16,.21),(.08,0)]:
                seam.append((c+u+s*v,c+u-s*v))
        yield 'leaf',slab(seam+[(1,1),(s,-s)])
    for c in (-.45,.45):
        yield 'lock',slab([(c+u+v,c+u-v) for u,v in
                           [(-.08,0),(-.16,.21),(.16,.21),(.08,0),(.16,-.21),(-.16,-.21)]])


def passage():
    for s in (-1,1):
        for t in (-1,1):
            for role,m in landing():
                yield role,m.apply_translation([9*s,-3.6,9*t])
            yield 'pad',block(9*s-1,9*s+1,-4.2,-3.92,9*t-1,9*t+1)
        for i in range(20):
            x = s*(2+.3*i)
            y = -.18*(i+1)
            yield 'step',block(*sorted((x,x+.3*s)),y-.18,y,-10,-8)
        for z in (-9.83,-8.17):
            m = block(*sorted((2*s,8*s)),-.63,-.36,z-.1,z+.1)
            m.vertices[:,1] -= .6*(s*m.vertices[:,0]-2)
            yield 'stringer',m
    for turn in range(3):
        for i in range(64):
            a = -8+i*.25
            yield 'path',block(a,a+.25,-3.8,-3.6,8,10) if turn==1 else block(
                8 if turn else -10,10 if turn else -8,-3.8,-3.6,a,a+.25)
        for d in (8.2,9.8):
            if turn==1:
                yield 'sleeper',block(-8,8,-4.2,-3.8,d-.12,d+.12)
            else:
                x = d if turn else -d
                yield 'sleeper',block(x-.12,x+.12,-4.2,-3.8,-8,8)
    for i in range(16):
        y = -4.2+i*.25
        for d in (-10.1,-7.9,7.9,10.1):
            r = abs(d)-.1
            yield 'lining',block(d-.1,d+.1,y,y+.249,-r,r)
            yield 'lining',block(-r-.2,r+.2,y,y+.249,d-.1,d+.1)


def members():
    yield from passage()
    yield 'ishi',block(-18,18,-4.7,-4.2,-23,23)
    for i in range(184):
        z = -23+.25*i
        spans = [(-18,18)] if not -10<=z<-8 else [(-18,-10),(-2,2),(10,18)]
        for a,b in spans:
            yield 'board',block(a,b,-.2,0,z,z+.25)
    for i in range(21):
        yield 'approach',block(-7,7,-4.7,-4.2+.2*i,-31.4+i*.4,-31+i*.4)
    for z in range(-20,21,4):
        for a,b in ([(-18,18)] if abs(z)>10 else [(-18,-10.2),(-7.8,7.8),(10.2,18)]):
            yield 'joist',block(a,b,-.7,-.2,z-.17,z+.17)
        for x in (-16,-12,-4,4,12,16):
            yield 'pile',block(x-.29,x+.29,-4.2,-.7,z-.29,z+.29)
            h = 8 if abs(x)==16 or abs(z)==20 else 15
            yield 'post',block(x-.32,x+.32,0,h,z-.32,z+.32)
            yield from mitesaki(x,h,z,1 if z>=0 else -1)
        if abs(z)<20:
            yield from wedged_bent(1,z,0,15)
        for x in (-14,14):
            yield from light(x,9.8,z,True)
    for w,d,h in [(16,20,9.8),(12,16,16.8)]:
        for s in (-1,1):
            yield 'plate',block(w*s-.3,w*s+.3,h,h+.5,-d,d)
            yield 'tie',block(-w,w,h,h+.5,d*s-.25,d*s+.25)
            for i in range(-d,d):
                yield 'paper',block(w*s-.06,w*s+.06,h-9.8,h-2,i,i+1)
                for k in range(4):
                    a = i+.25*k
                    yield 'renji',block(w*s-.11,w*s+.11,h-9.8,h-2,a,a+.05)
            for x in range(-w,w):
                if s<0 and -6<=x<6 and w==16:
                    continue
                yield 'paper',block(x,x+1,h-9.8,h-2,d*s-.06,d*s+.06)
                for k in range(4):
                    a = x+.25*k
                    yield 'renji',block(a,a+.05,h-9.8,h-2,d*s-.11,d*s+.11)
    for i in range(6):
        a = 4-.24*i
        yield 'altar',block(-a,a,.3*i,.3*i+.3,4-a,4+a)
    for x in range(-12,13,4):
        yield 'carrier',block(x-.24,x+.24,16.8,17.3,-16,16)
        for z in range(-12,13,4):
            t = min(1,(16.5-abs(x))/16,(21-abs(z))/16)
            top = 17.5+10*(.48*t+.52*t*t)
            yield 'strut',block(x-.18,x+.18,17.3,top-.18,z-.18,z+.18)
    for a,b,run,rise,y in [(26,22,10,5,10.48),(21,16.5,16,10,17.5)]:
        for role,m in sori(a,b,run,rise,y,rows=20):
            m.vertices[:] = m.vertices[:,[2,1,0]]*[-1,1,1]
            yield role,m
    yield 'ridge',block(-.53,.53,27.5,28.3,-5.7,5.7)
