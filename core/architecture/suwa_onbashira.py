"""Suwa Onbashira — imagined log-raising precinct, metres Y up. Static rig."""
from .akita import rod
from .garan import slope
from .kigumi import block
from .woolhall import cut_stock


def heel(h, hand, taper=.065):
    """Two socket halves surround a shouldered tenon. Cut in plumb stock,
    plane the upper bore wall to the cotter, then rake the entire assembly.
    The shoulder and socket floor stay level at any rake.
    """
    xs = [-1,-.55,-.24,.24,.55,1]
    ys = [0,.35,.76,1.15,1.6]
    zs = [-1,-.55,0,.55,1]

    def shape(m):
        x,y,z = m.vertices.T
        y[y==1.15] += taper*z[y==1.15]
        x[:] += hand*(5-4*y/h)
        return m

    for k0 in (0,2):
        def keep(i,j,k):
            pocket = 1<=i<=3 and j>0 and k+k0 in (1,2)
            return not (pocket or i==j==2)
        yield 'socket',shape(cut_stock(xs,ys,zs[k0:k0+3],keep))
    leg = cut_stock([-.68,*xs[1:-1],.68],[*ys[1:],h],zs[1:-1],
                    lambda i,j,k: j==3 or (1<=i<=3 and not (i==2 and j==1)))
    yield 'shear',shape(leg)
    yield 'cotter',shape(block(-.24,.24,.76,1.15,-1.4,1.4))


def hoist(h):
    level = h*.42
    yield 'fir',rod((0,level,-19),(0,level,19),1.03)
    for z in (-14,0,14):
        for s in (-1,1):
            for r,m in heel(h,s):
                yield r,m.apply_translation((0,0,z))
            yield 'rope',rod((s*.21,h,z),(s*1.12,level,z),.085)
            yield 'rope',rod((s*1.12,level,z),(s*.77,level-.78,z),.085)
            yield 'rope',rod((s*.77,level-.78,z),(0,level-1.15,z),.085)
        yield 'red',block(-2.6,2.6,h,h+.85,z-.61,z+.61)
        for x in (-2.72,2.72):
            yield 'gold',block(x-.12,x+.12,h,h+.85,z-.61,z+.61)
    yield 'nuki',block(-.32,.32,h+.85,h+1.46,-16,16)


def gallery(tiers):
    for t in range(tiers):
        y = t*6
        for i in range(12):
            yield 'board',block(7+i*.45,7.45+i*.45,y,y+.22,-21,21)
        for z in range(-20,21,4):
            for x in (7.6,11.8):
                yield 'red',block(x-.29,x+.29,y+.22,y+5,z-.29,z+.29)
                for j in range(3):
                    w = .42+.26*j
                    yield 'jade',block(x-w,x+w,y+5+.2*j,y+5.2+.2*j,z-.32,z+.32)
            yield 'nuki',block(6.5,12.8,y+5.6,y+6,z-.33,z+.33)
        for i in range(10):
            z = -20+4*i
            for j in range(3):
                yield 'seat',block(9+j*.74,9.67+j*.74,y+.22,y+.68+j*.36,z+.38,z+3.62)
            for k in range(13):
                u = z+.4+k*.26
                yield 'red',block(7,7.1,y+.22,y+1.24,u,u+.085)
            yield 'gold',block(6.92,7.18,y+1.24,y+1.39,z,z+4)
    y = tiers*6
    for k in range(88):
        z = -22+k*.5
        yield slope('ridge',9.26,9.74,z,z+.5,lambda x,z:y+3.14+1.24*(z/22)**10,.56)
    def roof(x,z):
        return y+.42+2.6*(1-abs(x-9.5)/3.5)**2+1.24*(z/22)**10
    for j in range(14):
        x = 6+j*.5
        for k in range(88):
            z = -22+k*.5
            yield slope('kawara',x,x+.5,z,z+.5,roof,.16)
            if k%4==0:
                role,m = slope('taruki',x,x+.5,z,z+.21,roof,.22)
                yield role,m.apply_translation((0,-.22,0))
    for z in range(-20,21,4):
        for x in (7.6,9.5,11.8):
            yield 'red',block(x-.18,x+.18,y,roof(x,z)-.22,z-.18,z+.18)


def hall(n):
    h = 21+5*n
    yield 'ishi',block(-13,13,-1,0,-24,25)
    for i in range(28):
        yield 'board',block(-7+i*.5,-6.5+i*.5,0,.22,-21,21)
    for r,m in hoist(h):
        yield r,m.apply_translation((0,.22,0))
    for s in (-1,1):
        for role,m in gallery(2+n):
            if s<0:
                m.apply_scale([-1,1,1])
            yield role,m
        x = s*8
        yield 'shinbashira',rod((x,0,23),(x,h+5,23),1.16)
        for j in range(9):
            a = h+2+j*.3
            yield 'gold',rod((x,a,23),(x,a+.17,23),1.23)
    yield 'red',block(-11,11,h+5,h+6,22,24)
    for i in range(48):
        x = i*.5-12
        yield slope('ridge',x,x+.5,21.7,24.3,lambda x,z:h+6+2*(x/12)**4,.65)


def members():
    for i in range(-3,4):
        n = 3-abs(i)
        for role,m in hall(n):
            yield role,m.apply_translation((26*i,0,6*n))
