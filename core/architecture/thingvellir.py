"""Imagined Þingvellir assembly: five turf houses on a common þing field. Y up, m."""
from .kigumi import block
from .woolhall import cut_stock
from .garan import place


def bent():
    # Both ends of one collar neck down into pierced tongues. The outer
    # wall of each socket follows the driven tusk (one in five batter).
    xs = [-9.4,-8.74,-8.4,-7.6,7.6,8.4,8.74,9.4]
    m = cut_stock(xs,[7.5,7.7,8.3,8.5],[-.36,-.2,-.11,.11,.2,.36],
                  lambda i,j,k: i==3 or (j==1 and 1<=k<=3 and not (i in (1,5) and k==2)))
    x,y,z = m.vertices.T
    for s in (-1,1):
        edge = x==8.74*s
        x[edge] += s*.2*(y[edge]-8)
    yield 'collar',m
    for s in (-1,1):
        m = cut_stock(sorted([7.6*s,8.4*s]),[.5,3,6,7.7,8.3,10,11],[-.42,-.2,.2,.42],
                      lambda i,j,k: j!=3 or k!=1)
        x,y,z = m.vertices.T
        x[y==.5] += 1.5*s
        x[y==3] += .45*s
        y[y==11] = 19-abs(x[y==11])
        yield 'cruck',m
        m = block(*sorted([8.4*s,8.74*s]),7.1,8.9,-.11,.11)
        x,y,z = m.vertices.T
        edge = x*s>8.6
        x[edge] += s*.2*(y[edge]-8)
        yield 'tusk',m
        yield 'ishi',block(9.5*s-.76,9.5*s+.76,0,.5,-.72,.72)
        yield 'blade',pitch(s,0,10,19,20,-.42,.42)


def pitch(s,a,b,h,k,c,d):
    m = block(*sorted([s*a,s*b]),h,k,c,d)
    m.vertices[:,1] -= abs(m.vertices[:,0])
    return m


def house(n):
    end = 4*n
    for z in range(-end,end+1,4):
        yield from place(bent(),0,z)
    for s in (-1,1):
        for i in range(10):
            yield 'purlin',pitch(s,i,i+.4,20,20.4,-end-2,end+2)
            yield 'bark',pitch(s,i,i+1,20.4,20.56,-end-2,end+2)
        for j in range(-end-2,end+2):
            for i in range(20):
                role = ('moss','sod','grass')[(13*i+j*j+7*i*j)%3]
                yield role,pitch(s,i/2,i/2+.5,20.56,20.94+.04*((i+3*j)%4),j,j+1)
        for j in range(-end,end):
            for i in range(5):
                u = s*(2.6+i*.8)
                yield 'bench',block(u-.4,u+.4,0,.5+.32*i,j,j+1)
            for i in range(18):
                a = 10.1-i*.07
                yield 'peat',block(*sorted([s*a,s*(a+1.1)]),i*.5,i*.5+.5,j,j+1)
            for i in range(4):
                a = 8.94
                yield 'light',block(*sorted([s*a,s*(a+.06)]),9,11.4,j+i*.25,j+i*.25+.21)
        # End grain screen, open central doors and a diamond smoke vent.
        z = (end+.55)*s
        for i in range(-20,20):
            a = i*.5
            u = abs(a+.25)
            lo = 6 if u<2 else 0
            hi = 19-u-.25
            spans = [(lo,11+u),(16-u,hi)] if u<2.5 else [(lo,hi)]
            for h,k in spans:
                yield 'tar',block(a,a+.5,h,k,z-.13,z+.13)
            if u<2.5:
                yield 'gold',block(a+.19,a+.31,11+u,16-u,z-.07,z+.07)
            if u>2:
                yield 'paint',block(a,a+.5,5.6,6,*sorted([z+s*.13,z+s*.23]))
        for t in (-1,1):
            yield 'jamb',block(t*2.25-.25,t*2.25+.25,0,6,*sorted([z+s*.23,z+s*.59]))
            yield 'verge',pitch(t,0,10,19,21.1,*sorted([s*(end+2),s*(end+2.28)]))
            for j in range(9):
                yield 'gold',block(t*2.25-.18,t*2.25+.18,.3+j*.6,.55+j*.6,
                                   *sorted([z+s*.59,z+s*.67]))
        yield 'paint',block(-2.5,2.5,6,6.5,*sorted([z+s*.13,z+s*.59]))
    for j in range(-2*end,2*end):
        yield 'board',block(-2.2,2.2,0,.08,j*.5,j*.5+.5)


def members():
    yield 'field',block(-71,71,-1,0,-56,56)
    for x,r,n in [(0,1.7,7),(-35,1.2,8),(35,1.2,8),(-59,.8,9),(59,.8,9)]:
        for role,m in house(n):
            yield role,m.apply_scale(r).apply_translation([x,0,0])
