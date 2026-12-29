"""Lake Tana inspired round sanctuary, interpretive highland carpentry. Y up."""
from math import pi, tan
from trimesh.transformations import rotation_matrix
from .woolhall import block, cut_stock

N = 48
T = tan(pi/N)


def pitch(m):
    x,y,z = m.vertices.T
    y += 24-.6*(x-6.4)
    return m


def crown(w=.09):
    """Full-depth vertical square drift through a falling juniper tongue and both lips."""
    if not .05 <= w <= .12:
        raise ValueError('drift size')
    xs = [5,5.7-w,5.7+w,6.4]
    zs = [-.14,-w,w,.14]
    ring = cut_stock(xs,[0,.35,1.05,1.4],[-1,*zs,1],
                     lambda i,j,k: k in (0,4) or (j!=1 and not (i==1 and k==2)))
    x,y,z = ring.vertices.T
    z[abs(z)==1] *= T*x[abs(z)==1]
    yield 'ring',pitch(ring)
    yield 'principal',pitch(cut_stock([4.8,*xs[1:],32],[.16,.35,1.05,1.4],[-.26,*zs,.26],
        lambda i,j,k: i==3 or (j==1 and 0<k<4 and not (i==1 and k==2))))
    yield 'drift',pitch(block(xs[1],xs[2],0,1.4,-w,w))


def arc(a,b,h,H,u=-1,v=1):
    m = block(a,b,h,H,u,v)
    x,y,z = m.vertices.T
    z *= x*T
    return m


def bay(i):
    yield from crown()
    for j in range(4):
        yield 'ishi',arc(.05,35-j,-2+j*.5,-1.5+j*.5)
    for radius in (5.7,12,20,29):
        head = 0 if radius<6 else .16
        yield 'base',block(radius-.32,radius+.32,0,.55,-.32,.32)
        post = block(radius-.24,radius+.24,.55,1,-.24,.24)
        x,y,z = post.vertices.T
        y[y==1] = 24-.6*(x[y==1]-6.4)+head-.6
        yield 'post',post
        yield 'gold',pitch(arc(radius-.32,radius+.32,head-.6,head))
        for h in (1,1.4,5,5.4):
            yield 'red',block(radius-.27,radius+.27,h,h+.18,-.27,.27)
    for j in range(16):
        a = 6.4+j*1.6
        yield 'batten',pitch(arc(a,a+.2,1.4,1.58))
    for j in range(64):
        a = 6.4+j*.4
        for k in range(5):
            role = ('straw','reed','honey')[(i*7+k*11+j//8)%3]
            m = arc(a,a+.4,1.58,2.22,-1+.4*k,-.6+.4*k)
            x,y,z = m.vertices.T
            y[(x>a)&(y>2)] += .11
            yield role,pitch(m)
    # Upper lantern rests directly on the polygon of mitred ring blocks.
    yield 'lantern',pitch(arc(5.25,6.15,1.4,2.4))
    jamb = arc(5.35,5.95,27.1,29)
    x,y,z = jamb.vertices.T
    y[y<29] = 26.4-.6*(x[y<29]-6.4)
    yield 'red',jamb
    lintel = arc(5,6.2,29,30)
    x,y,z = lintel.vertices.T
    y[y>29] = 35.5-x[y>29]
    yield 'lintel',lintel
    for j in range(14):
        m = arc(.2+j*.5,.7+j*.5,0,.58)
        m.vertices[:,1] += 35.5-m.vertices[:,0]
        yield ('gold' if j%5==0 else 'reed'),m
    for radius in (12,20):
        top = 24-.6*(radius-6.4)-.6
        if i%12 not in (0,1,11):
            yield 'blue',arc(radius-.12,radius+.12,0,top-2)
            for j in range(3):
                h = 1+j*3.4
                for role,d,w in [('red',.19,.86),('gold',.24,.64),('green',.28,.48)]:
                    yield role,arc(radius+d-.07,radius+d,h,h+2.8,-w,w)
                yield 'ivory',arc(radius+.28,radius+.34,h+.35,h+2.45,-.1,.1)
                yield 'ivory',arc(radius+.34,radius+.39,h+1.4,h+1.65,-.4,.4)
        for j in range(5):
            yield ('ivory' if j%2 else 'red'),arc(radius-.18,radius+.18,top-2+j*.4,top-1.6+j*.4)
    if i%12 not in (0,1,11):
        yield 'sill',arc(28.85,29.15,.3,.65)
        yield 'red',arc(28.85,29.15,2,2.3)
        for j in range(12):
            yield 'gold',arc(28.92,29.08,.65,2,-1+j/6,-.93+j/6)


def members():
    for i in range(N):
        turn = rotation_matrix(2*pi*i/N,[0,1,0])
        for role,m in bay(i):
            yield role,m.apply_transform(turn)
    yield 'gold',block(-.25,.25,33,39,-.25,.25)
    for h,w in ((35,.95),(37,1.6),(38.5,.75)):
        yield 'gold',block(-w,w,h,h+.32,-.24,.24)
