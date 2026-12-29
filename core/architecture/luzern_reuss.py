"""Reuss guild viaduct. Imagined Swiss covered crossing, metres Y up."""
from .woolhall import block, brace, cut_stock
from .garan import slope


def saddle(draft=.025):
    """Reverse the toothed saddle each course. One dropped oak key binds all six ends."""
    if not .01 <= draft <= .05:
        raise ValueError('key draft')
    xs = [-3,-1.4,-.86,-.2,.2,.86,1.4,3]
    zs = [-.55,-.22,.22,.55]
    levels = [4,1,2,2,2,3,0]

    def taper(m):
        x,y,z = m.vertices.T
        q = abs(x)==.2
        x[q] *= 1+draft*(y[q]+1.8)/.2
        return m

    heights = [-3.36]
    for layer in range(3):
        ys = [round(-3+.8*layer+.2*i,2) for i in range(5)]
        heights.extend(ys[:4])
        steps = levels if layer!=1 else levels[::-1]
        for side in range(2):
            west = side == layer%2
            m = cut_stock(xs,ys,zs,lambda i,j,k: (j<steps[i])==(side==0) and (i,k)!=(3,1))
            yield ('west' if west else 'east')+str(layer),taper(m)
    yield 'key',taper(cut_stock(xs[3:5],heights+[-.6],zs[1:3],lambda *p: True))


def arch():
    yield from saddle()
    for s in (-1,1):
        for i in range(10):
            x = 3+i*2
            a,b = sorted((s*x,s*(x+2)))
            def top(u,v):
                return -.6-.15*(i*i+(abs(u)-x)*(2*i+1)/2)
            for j in range(3):
                yield slope(('oak','honey')[(i+j)%2],a,b,-.55,.55,
                            lambda u,v: top(u,v)-.8*(3-j),.8)
            if i:
                yield upright(s*x,s,top)


def upright(x,s,top):
    m = block(*sorted((x,x+.48*s)),0,1,-.36,.36)
    u,y,v = m.vertices.T
    y[:] = top(u,v)*(1-y)-.6*y
    return 'spandrel',m


def frame(x,tower):
    yield 'tie',block(x-.26,x+.26,6,6.5,-5.8,5.8)
    for s in (-1,1):
        z = 4.6*s
        yield 'post',block(x-.25,x+.25,.2,6,z-.25,z+.25)
        for d in (-1,1):
            if abs(x+d)<72:
                yield 'knee',brace(x,4,z,d*1.6,2)
        yield slope('rafter',x-.19,x+.19,*sorted((0,6*s)),lambda u,v: 11.9-.9*abs(v),.35)
    yield 'king',block(x-.16,x+.16,6.5,11.9,-.16,.16)
    if tower:
        for s in (-1,1):
            yield 'oak',block(x-4,x+4,6.5,7,3*s-.32,3*s+.32)
            yield 'plaster',block(x-2.7,x+2.7,7,13,3*s-.1,3*s+.1)
            yield 'plaster',block(x+s*3-.1,x+s*3+.1,7,13,-2.7,2.7)
            for t in (-1,1):
                yield 'mast',block(x+s*3-.3,x+s*3+.3,7,21,t*3-.3,t*3+.3)
            for y in (13,19,21):
                yield 'red',block(x-3.5,x+3.5,y,y+.45,3*s-.3,3*s+.3)
                yield 'red',block(x+3*s-.3,x+3*s+.3,y,y+.45,-2.7,2.7)
            for k in range(11):
                a = -2.7+k*.48
                yield 'gold',block(x+a,x+a+.18,13.45,19,s*3-.12,s*3+.12)
                yield 'gold',block(x+s*3-.12,x+s*3+.12,13.45,19,a,a+.18)
        for i in range(36):
            r = 4.8-i*.125
            m = block(-r,r,21.45+i*.4,21.85+i*.4,-r,r)
            m.vertices[m.vertices[:,1]>21.65+i*.4,::2] *= (r-.125)/r
            yield ('copper','jade')[i%2],m.apply_translation([x,0,0])
        yield 'gold',block(x-.2,x+.2,35.85,38,-.2,.2)
        yield 'red',block(x+.2,x+3,36.7,38,-.06,.06)


def members():
    yield 'river',block(-78,78,-22,-21,-23,23)
    for x in (-72,-24,24,72):
        yield 'ishi',block(x-1,x+1,-23,-.6,-6,6)
        for s in (-1,1):
            yield 'ishi',block(x+s*2-1,x+s*2+1,-23,-18,-6,6)
    for x in (-48,0,48):
        for z in (-4,-2,0,2,4):
            for role,m in arch():
                yield role,m.apply_translation([x,0,z])
    for x in range(-72,73,4):
        yield from frame(x,abs(x)==24)
    for x in range(-72,72):
        yield 'joist',block(x,x+1,-.6,0,-5.3,5.3)
        for i in range(4):
            yield 'board',block(x+i/4,x+(i+1)/4,0,.2,-5.3,5.3)
        for s in (-1,1):
            z = 4.6*s
            for y in (.2,1.7,5.6):
                yield 'rail',block(x,x+1,y,y+.25,z-.16,z+.16)
            for i in range(4):
                a = x+i*.25
                yield ('red','plaster')[i%2],block(a,a+.16,.45,1.7,z-.11,z+.11)
            for i in range(3):
                for j in range(24):
                    a = x+i/3
                    if abs(abs(a+.16)-24)<3.33 and j<14:
                        continue
                    yield slope(('tile','clay')[(x+i+2*j)%3==0],a,a+1/3,
                                *sorted((s*j/4,s*(j+1)/4)),lambda u,v:12.25-.9*abs(v),.14)
