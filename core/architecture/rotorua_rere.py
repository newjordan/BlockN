"""Rere: speculative Māori-inspired lake fleet vault, not a reconstruction.
Y up. Seven long waka beneath a common laminated canopy.
"""
from .woolhall import block, cut_stock
from .garan import slope


def scarf(rake=.08):
    """Stepped tōtara keelson. Two opposed oblique drifts lock the lap."""
    if not .03 <= rake <= .15:
        raise ValueError('drift rake')
    xs = [-30,-2,-1.15,-.85,-.45,.45,.85,1.15,2,30]
    ys = [0,.2,.32,.48,.64]
    zs = [-.32,.32]
    def shear(m):
        x,y,z = m.vertices.T
        for s in (-1,1):
            q = abs(x-s)<.16
            x[q] += s*rake*z[q]
        return m
    for n,role in enumerate(('aft','fore')):
        def keep(i,j,k):
            return (j < [4,2,2,2,1,2,2,2,0][i]) == (n==0) and not (i in (2,6) and j in (1,2))
        yield role,shear(cut_stock(xs,ys,zs,keep))
    for i in (2,6):
        yield 'drift',shear(cut_stock(xs[i:i+2],ys[1:4],[-.55,*zs,.55],lambda *p: True))


def waka():
    yield from scarf()
    for i in range(-30,30):
        # Develop strakes from the flat keel edge to a raised, narrowing sheer.
        for s in (-1,1):
            for j in range(7):
                m = block(i,i+1,j/7,(j+1)/7,0,.09)
                x,y,z = m.vertices.T
                z[:] = s*(.32+(1.15-.99*(x/30)**4)*y*(2-y))+z-(.09 if s<0 else 0)
                y[:] *= 1.45+2*(x/30)**6
                yield ('red' if j==6 else 'ivory' if j==5 else 'hull'),m
    for x in range(-26,27,2):
        w = .32+(1.15-.99*(x/30)**4)
        yield 'thwart',block(x-.19,x+.19,1.15,1.28,-w,w)
    for s in (-1,1):
        for i in range(13):
            x = s*(30.32+i*.16)
            y = i*.49
            yield 'prow',block(x-.32,x+.32,y,y+.49,-.55,.55)
            for t in (-1,1):
                yield ('ivory','red')[i%2],block(x-.19,x+.19,y+.06,y+.43,*sorted((t*.55,t*.63)))


def camber(x,z):
    return 31-.65*abs(z)-.03*z*z+4*(x/42)**4


def bent(x):
    for s in (-1,1):
        z = s*20
        yield 'pad',block(x-.8,x+.8,-2,0,z-.8,z+.8)
        post = block(x-.37,x+.37,0,1,*sorted((s*19.6,z)))
        u,y,v = post.vertices.T
        y[:] *= camber(x,z)+(20-abs(v))*(camber(x,19)-camber(x,20))
        yield 'post',post
        for j in range(20):
            for k in range(4):
                yield slope(('red','totara','totara','ivory')[k],x-.37,x+.37,
                            *sorted((s*j,s*(j+1))),lambda u,v: camber(x,v)+k*.24,.24)


def members():
    yield 'lake',block(-52,52,-2.4,-2,-29,29)
    for z in range(-18,19,6):
        for role,m in waka():
            yield role,m.apply_translation((0,0,z))
    for x in range(-42,43,3):
        yield from bent(x)
        for z in range(-18,19,6):
            yield 'pile',block(x-.28,x+.28,-2,-.4,z-.28,z+.28)
        yield 'sleeper',block(x-.32,x+.32,-.4,0,-19.5,19.5)
    for z in range(-15,16,6):
        for i in range(168):
            yield 'board',block(i*.5-42,i*.5-41.51,0,.15,z-1.25,z+1.25)
    for i in range(-14,14):
        a = i*3
        for j in range(-20,21):
            yield slope('rail',a,a+3,j-.1,j+.1,lambda u,v: camber(u,j)+.96,.22)
        for j in range(-40,40):
            for k in range(6):
                stripe = (abs(i*6+k-3*abs(j))%30)
                role = 'red' if stripe<3 else 'ivory' if stripe<5 else ('reed','flax')[(j+k)%2]
                yield slope(role,a+k*.5,a+k*.5+.5,j*.5,j*.5+.5,lambda u,v: camber(u,v)+1.18,.16)
    for s in (-1,1):
        for j in range(-20,20):
            yield slope('red',*sorted((42*s,42.7*s)),j,j+1,lambda u,v: camber(42,v)-.8,2.3)
            for k in range(5):
                yield slope('ivory',*sorted((42.7*s,42.8*s)),j+.2*k,j+.2*k+.13,
                            lambda u,v: camber(42,v)+.75-.5*abs(k-2),.34)
