"""Imagined lake procession church on a pile wharf. Metres, Y up."""
import numpy as np
from .kigumi import block, solid, _U, _V, _W
from .woolhall import cut_stock, brace
from .chichibu import spin


def sling(height):
    """Local +X toward nave. Paired housed heels share one cross-driven key."""
    zs = [-.52,-.38,-.14,.14,.38,.52]
    yield 'pier',cut_stock([-.5,.5],[.4,height-6,height-5.2,height],zs,
                           lambda i,j,k: j!=1 or k not in (1,3))
    def taper(m):
        x,y,z = m.vertices.T
        y[y==.5] += .14*z[y==.5]
        return m.apply_translation([0,height-6,0])
    for a,b in [(-.38,-.14),(.14,.38)]:
        m = cut_stock([-1.1,-.75,-.5,.5,1.25],[0,.28,.5,.8,6],[a,b],
                      lambda i,j,k: i==3 or (j<3 and not (i==1 and j==1)))
        x,y,_ = m.vertices.T
        x[y==6] += 4.25
        yield 'sling',taper(m)
    yield 'key',taper(block(-.75,-.5,.28,.5,-.8,.8))


def vault(x,z,h,rise):
    # Five chines per side, ends swept up like the stems of a Zille.
    t = abs(x)/11
    return h+1.2+rise*(1-.42*t-.58*t*t)+4*(z/36)**4*(1-t)


def nave(h,rise,side):
    for z in range(-36,37,4):
        for s in (-1,1):
            for role,m in sling(h):
                yield role,m.apply_transform(spin(np.pi if s==1 else 0)).apply_translation([10*s,0,z])
            yield 'ishi',block(s*10-.7,s*10+.7,0,.4,z-.7,z+.7)
        yield 'tie',block(-11,11,h,h+.6,z-.45,z+.45)
        for j in range(-4,5):
            x = j*2.2
            top = vault(x,z,h,rise)-.6
            yield 'king',block(x-.19,x+.19,h+.6,top,z-.2,z+.2)
            if j:
                yield 'web',brace(x,h+.6,z,-np.sign(j)*2.2,vault(x-np.sign(j)*2.2,z,h,rise)-h-1.2)
        for j in range(-5,5):
            x = 2.2*(j+_U)
            yield 'rib',solid(np.column_stack((x,vault(x,z,h,rise)-.6+.6*_V,z-.22+.44*_W)))
    for j in range(-40,40):
        x = 11*(j+_U)/40
        for end in (-1,1):
            a = vault(x,36,h,rise)-.6
            b = 6 if abs(j+.5)<9 else 0
            y = b+(a-b)*_V
            yield 'fir' if j%3 else 'red',solid(np.column_stack((x,y,end*36.35+.2*_W)))
        for k in range(-72,72):
            z = (k+_W)/2
            # Interpolate between the same transverse stations as the ribs.
            u = 2.2*(j//8)
            v = 4*(k//8)
            def line(t):
                return vault(u,t,h,rise)+(x-u)/2.2*(vault(u+2.2,t,h,rise)-vault(u,t,h,rise))
            y = line(v)+(z-v)/4*(line(v+4)-line(v))
            role = 'gold' if j in (-1,0) or abs(k+.5)>70 else 'shake' if (j+k)%3 else 'slate'
            yield role,solid(np.column_stack((x,y+.16*_V,z)))
    if side:
        x = 10.65*side
        for j in range(-144,144):
            z = j/4
            a = 7+2*(1-abs((z+.125)%4-2)/2)
            for lo,hi,r in [(0,3,'fir'),(3,a,'amber' if j%4 else 'pier'),(a,h+1.2,'red')]:
                yield r,block(x-.12,x+.12,lo,hi,z,z+.25)
    for s in (-1,1):
        l,r = sorted((s*2,s*8))
        for j in range(-21,21):
            z = j*1.3
            yield 'pew',block(l,r,.46,.58,z,z+.52)
            yield 'back',block(l,r,.58,1.13,z,z+.1)
            for x in (l+.4,r-.4):
                yield 'leg',block(x-.11,x+.11,0,.46,z,z+.52)


def onion():
    for i in range(16):
        rot = spin(i*np.pi/8)
        profile = [(0,4),(22,4),(23,5),(25,3),(31,3),(33,5),(36,5.6),(39,4),(42,1),(49,.16)]
        for j,((a,r),(b,t)) in enumerate(zip(profile,profile[1:])):
            for k in range(6):
                if j==3 and k not in (0,5):
                    continue
                x = r+(t-r)*_V-.26*_U
                m = solid(np.column_stack((x,a+(b-a)*_V,x*np.tan(np.pi/16)*((k+_W)/3-1))))
                # Radius runs inward in the stock parameterization.
                m.invert()
                yield ('gold' if k==0 else 'copper' if j>=4 else 'fir' if k%2 else 'red'),m.apply_transform(rot)
    yield 'gold',block(-.16,.16,48.8,53,-.16,.16)
    yield 'gold',block(-1.5,1.5,51,51.32,-.16,.16)


def members():
    yield 'lake',block(-51,51,-3.5,-3,-62,51)
    for x in range(-36,37,4):
        for z in range(-48,41,4):
            yield 'pile',block(x-.32,x+.32,-3,-.72,z-.32,z+.32)
        yield 'joist',block(x-.27,x+.27,-.72,-.2,-49,41)
    for j in range(-196,164):
        for i in range(-4,4):
            yield 'board',block(i*9.25,(i+1)*9.25,-.2,0,j/4,j/4+.25)
    for s in (-1,0,1):
        for role,m in nave(12 if s else 19,12 if s else 19,s):
            yield role,m.apply_translation([22*s,0,0])
        if s:
            for role,m in onion():
                yield role,m.apply_translation([12*s,0,-42])
