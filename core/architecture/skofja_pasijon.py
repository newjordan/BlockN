"""Škofja Loka: speculative Passion procession ring of giant double hayracks. Y up, m."""
from .garan import place, slope
from .kigumi import block
from .woolhall import brace, cut_stock


def bent(taper=.08):
    """Single vertical tusk draws both tongues against the outside post face."""
    xs = [-.36,-.21,-.09,.09,.21,.36]
    ys = [4.6,4.72,5,5.2,5.48,5.6]
    zs = [-4,-3.62,-3.4,-2.6,2.6,3.4,3.62,4]

    def dress(m):
        for p in m.vertices:
            if abs(p[2])==3.62:
                p[2] += (1 if p[2]>0 else -1)*taper*(p[1]-5.1)
        return m

    yield 'tie',dress(cut_stock(xs,ys,zs,lambda i,j,k: k==3 or
        (j%2 and 1<=i<=3 and not (i==2 and k in (1,5)))))
    for s in (-1,1):
        z = 3*s
        yield 'post',cut_stock([-.45,*xs,.45],[0,*ys,5.8],[z-.4,z+.4],
                               lambda i,j,k:not (2<=i<=4 and j in (2,4)))
        yield 'tusk',dress(cut_stock(xs[2:4],[4.34,*ys,5.86],sorted([3.4*s,3.62*s]),lambda *a:True))


def walk():
    for i in range(-5,6):
        x = i*3
        yield from place(bent(),x,0)
        for s in (-1,1):
            z = s*3
            yield 'ishi',block(x-.6,x+.6,-1,0,z-.6,z+.6)
            for d in (-1,1):
                if abs(i+d)<=5:
                    yield 'knee',brace(x,3,z,d*1.45,2.8)
    for s in (-1,1):
        z = 3*s
        yield 'sill',block(-16,16,5.8,6,z-.38,z+.38)
        for i in range(7):
            h = .3+.42*i
            yield 'rack',block(-16,16,h,h+.14,z+s*.47-.07,z+s*.47+.07)
        yield 'rail',block(-16,16,7.4,7.6,z-.12,z+.12)
        for i in range(-64,64):
            yield 'pale',block(i/4,i/4+.11,6.2,7.4,z-.08,z+.08)
    for i in range(-64,64):
        for h in (-.2,6):
            yield 'board',block(i/4,i/4+.25,h,h+.2,-4,4)


def tower(n):
    yield 'ishi',block(-8,8,-1,-.2,-8,8)
    for level in range(n):
        h = level*6
        for i in range(-32,32):
            yield 'board',block(i/4,i/4+.25,h-.2,h,-8,8)
        for side in range(4):
            def wall():
                for x in range(-6,6,3):
                    yield 'mast',block(x-.4,x+.4,h,h+5.4,5.6,6.4)
                    for d in (-1,1):
                        yield 'knee',brace(x,h+3.2,6,d*1.5,2.2)
                    if level<2 and abs(x+1.5)<3:
                        continue
                    for j in range(7):
                        y = h+.25+j*.4
                        yield 'rack',block(x,x+3,y,y+.14,6.4,6.55)
                    for d in (-1,1):
                        for t in range(2):
                            yield 'flower',brace(x+1.5-1.3*d*t,h+.2+1.3*t,6.7,d*1.3,1.3)
                yield "tiebeam",block(-6,6,h+5.4,h+5.8,5.6,6.4)
                if level>=2:
                    for j in range(-32,32):
                        yield 'pale',block(j/4,j/4+.12,h,h+1.3,7.6,7.72)
                    yield 'rail',block(-8,8,h+1.3,h+1.5,7.54,7.78)
            yield from place(wall(),0,0,side)
        for x in range(-5,6):
            yield 'joist',block(x-.16,x+.16,h+5.4,h+5.8,-5.6,5.6)
    h = n*6
    for s in (-1,1):
        def pitch(x,z):
            return h+9-1.5*s*z
        for x in range(-8,9):
            yield slope('rafter',x-.13,x+.13,*sorted([0,s*9]),pitch,.32)
        for j in range(36):
            for i in range(-36,36):
                yield slope('kawara',i/4,i/4+.25,*sorted([s*j/4,s*(j+1)/4]),
                            lambda x,z:pitch(x,z)+.32,.15)
        for i in range(-23,24):
            z = i/4
            yield 'gableboard',block(s*6-.1,s*6+.1,h-.2,h+9-1.5*abs(z),z-.11,z+.11)
        for i in range(1,6):
            for d in (-1,1):
                yield 'flower',brace(0,h+1,0,d*i,8-1.5*i).apply_transform(
                    [[0,0,-1,0],[0,1,0,0],[1,0,0,0],[0,0,0,1]]).apply_translation([s*6.28,0,0])
    yield 'ridge',block(-9,9,h+9.47,h+9.85,-.25,.25)


def members():
    for i in range(4):
        yield from place(place(tower((6,4,5,4)[i]),24,24),0,0,i)
        yield from place(place(walk(),0,24),0,0,i)
    for j in range(5):
        r = 12-j
        yield 'stage',block(-r,r,-1 if not j else .25*j,.25*(j+1),-r,r)
    for i in range(-32,32):
        yield 'tread',block(-8,8,1.25,1.4,i/4,i/4+.25)
