"""Ólavsøka: imagined Faroese regatta galleries. Y up, metres, sea at -Z."""
import numpy as np
from .kigumi import block
from .woolhall import cut_stock, brace


def bent(taper=.1):
    """Twin tongues each end; downward driven wedges bear on the outer stile."""
    xs = [4,4.5,7,8,8.2,8.6]
    zs = [-.6,-.45,-.39,-.21,-.15,.15,.21,.39,.45,.6]

    def slope(m):
        v = m.vertices
        edge = np.isclose(abs(v[:,0]),8.2)
        v[edge,0] += np.sign(v[edge,0])*taper*(v[edge,1]-9.5)
        return m

    def tongue(k):
        return k in (1,2,3,5,6,7)

    def retain(i,j,k):
        n = abs(i-5)
        if n<=2:
            return n!=1 or j>0
        return j==1 and tongue(k) and not (n==4 and k in (2,6))

    yield 'thwart',slope(cut_stock([-x for x in xs[::-1]]+xs,[9,9.2,9.8,10],zs,retain))
    for s in (-1,1):
        knee = cut_stock(xs[:4],[0,6,8.5,9,9.2,9.8,10.4],zs,
                         lambda i,j,k: (i==2 and not (j==4 and tongue(k))) or
                         (i<2 and (j==2 or (i==0 and j==3))))
        for role,m in [('knee',knee),('strut',brace(6.89,6,0,-2.65,2.5))]:
            m.vertices[:,0] *= s
            if s<0:
                m.invert()
            yield role,m
        for z in (-.3,.3):
            yield 'wedge',slope(block(*sorted([8*s,8.2*s]),8.83,10.17,z-.09,z+.09))


def ship():
    def sheer(m):
        v = m.vertices
        t = (v[:,2]/21)**2
        v[:,0] *= 1-.95*t
        v[:,1] += 4*t*t
        return m

    for i in range(-21,21):
        yield 'keel',sheer(block(-.25,.25,.65,1,i,i+1))
        for s in (-1,1):
            for j in range(12):
                a = .18+3*(1-(1-j/12)**2)
                b = .18+3*(1-(1-(j+1)/12)**2)
                p = block(a,a+.14,1,1.22,i,i+1)
                p.vertices[:,0] += (p.vertices[:,1]-1)*(b-a)/.22
                p.vertices[:,0] *= s
                if s<0:
                    p.invert()
                p.vertices[:,1] += .2*j
                yield ('stripe' if j in (8,10) else 'clinker'),sheer(p)
        if not i%2:
            yield 'bench',sheer(block(-3.1,3.1,3,3.14,i,i+.42))
        if not i%4:
            yield 'cradle',block(-2,2,0,.65+4*(i/21)**4,i,i+.28)


def roof(run,peak,pitch,start=0):
    for s in (-1,1):
        def panel(a,b,h,d,z,w):
            m = block(*sorted([a*s,b*s]),peak+h,peak+h+d,z,z+w)
            m.vertices[:,1] -= pitch*abs(m.vertices[:,0])
            return m
        for z in range(-26,27):
            yield 'rib',panel(start,run,-.36,.36,z-.12,.24)
        for i in range(-54,54):
            yield 'sarking',panel(start,run,0,.1,i/2,.5)
            for j in range(start*2,run*2):
                yield ('moss','sod','grass')[(i*i+7*j+i*j)%3],panel(j/2,j/2+.498,.1,.28,i/2,.498)
        for end in (-1,1):
            z = 27*end-.12
            yield 'barge',panel(start,run,-.36,.8,z,.24)
            if not start:
                yield "horn",brace(0,peak,z+.12,-s*2,2*pitch)


def gallery():
    yield from ship()
    for z in range(-24,25,3):
        for role,m in bent():
            yield role,m.apply_translation([0,0,z])
        for s in (-1,1):
            x = 3*s
            yield "spur",block(3.5*s-.2,3.5*s+.2,10,12.4,z-.24,z+.24)
            yield "mast",block(x-.24,x+.24,10,17.96,z-.24,z+.24)
            yield 'scissor',brace(x,14,z,-x,3.96)
        yield "collar",block(-2.76,2.76,17.96,18.36,z-.2,z+.2)
        yield "king",block(-.22,.22,18.36,21.36,z-.22,z+.22)
    for s in (-1,1):
        for x,y in [(3.5,12.4),(7.5,10.4),(3,17.96)]:
            yield 'plate',block(x*s-.25,x*s+.25,y,y+.4,-27,27)
        for i in range(-96,96):
            z = i/4
            if i%12 not in (0,1,9,10,11):
                yield 'pale',block(7.4*s-.1,7.4*s+.1,0,5,z,z+.24)
                yield 'light',block(7.4*s-.07,7.4*s+.07,5,8,z,z+.24)
            yield 'rail',block(7.4*s-.12,7.4*s+.12,8,8.3,z,z+.25)
    yield from roof(9,14.91,.5,3)
    yield from roof(5,21.72,1)
    for i in range(-108,108):
        yield 'board',block(-10,10,-.32,0,i/4,i/4+.25)
    for z in range(-24,25,3):
        for x in (-7.5,0,7.5):
            yield 'pile',block(x-.5,x+.5,-3,-.32,z-.6,z+.6)


def members():
    yield 'sea',block(-64,64,-4,-3,-56,36)
    for i in range(-2,3):
        for role,m in gallery():
            yield role,m.apply_translation([22*i,0,-10*(2-abs(i))])
