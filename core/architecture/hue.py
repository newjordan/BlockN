"""Huế-inspired linked throne halls. Dimensions in metres, front at negative Z."""
from .kigumi import block
from .woolhall import cut_stock, brace


BENTS = range(-20,21,4)
HALLS = ((-13,14),(13,16))


def keo():
    """One descending blade. Two mortises, projecting post tongues and tapered cross keys."""
    ys = [-.8,-.49,-.31,0]
    xs = [-.32,-.15,.15,.32]
    dz = [-.22,-.1,.1,.22]

    def pitch(m):
        x,y,z = m.vertices.T
        # Splay both bore walls before pitching, leaving the feet horizontal.
        middle = (y>-.6)&(y<-.2)
        y[middle] += (y[middle]+.4)*x[middle]*.65
        y[y>-1] -= .5*z[y>-1]
        return m

    cuts = [a+d for a in (4,8) for d in dz]
    yield 'keo',pitch(cut_stock(xs,ys,[0,*cuts,10],lambda i,j,k:
        not (i==1 and k in (1,2,3,5,6,7) or j==1 and k in (2,6))))
    for a in (4,8):
        zs = [a+d for d in dz]
        post = cut_stock([-.38,-.15,.15,.38],[-13.6,*ys],
                         [a-.38,*zs,a+.38],lambda i,j,k: j==0 or
                         (i==1 and 1<=k<=3 and not (j==2 and k==2)))
        yield 'pillar',pitch(post)
        yield 'key',pitch(block(-.52,.52,-.49,-.31,a-.1,a+.1))
        # Stepped scroll cut into the haunch silhouette on either side.
        for s in (-1,1):
            for j in range(5):
                ends = sorted(a+s*(.38+.21*i) for i in (j,j+1))
                m = block(-.23,.23,-1.5+.12*j,-.8,*ends)
                m.vertices[:,1] -= .5*m.vertices[:,2]
                yield 'scroll',m


def canopy():
    def bend(m):
        x,y,z = m.vertices.T
        y += .56-.5*abs(z).clip(min=abs(x)-20)+.9*(abs(x)/30)**10*(z/10)**4
        return m
    for i in range(-60,60):
        x = i/2
        for j in range(-20,20):
            z = j/2
            yield 'kawara',bend(block(x,x+.5,0,.14,z,z+.5))
            yield 'roll',bend(block(x+.18,x+.32,.14,.24,z,z+.5))
            if j%4==0:
                yield 'rafter',bend(block(x+.16,x+.34,-.2,0,z,z+2))
    yield 'ridge',block(-20,20,.8,1.34,-.22,.22)
    for s in (-1,1):
        for t in (-1,1):
            for j in range(20):
                m = block(-.18,.18,.24,.6,j/2,j/2+.5)
                u,v,w = m.vertices.T
                u += s*(20+w)
                w *= t
                if t<0:
                    m.invert()
                yield 'hip',bend(m)
        for j in range(16):
            x = s*(13+.45*j)
            y = 1.34+.24*(j%4)+.05*j
            yield 'dragon',block(x-.28,x+.28,1.34,y+.27,-.16,.16)


def hall(h):
    frame = list(keo())
    for x in BENTS:
        for s in (-1,1):
            for role,m in frame:
                part = m.copy()
                part.vertices[:,2] *= s
                if s<0:
                    part.invert()
                if role=='pillar':
                    part.vertices[part.vertices[:,1]<-10,1] = .4-h
                yield role,part.apply_translation((x,h,0))
            for a in (4,8):
                z = s*a
                yield 'ishi',block(x-.55,x+.55,0,.4,z-.55,z+.55)
                for t in (-1,1):
                    if abs(x+t)<20:
                        yield 'brace',brace(x,h-a/2-3,z,2*t,1.8)
        yield 'tie',block(x-.22,x+.22,h-6,h-5.5,-8,8)
    for z in range(-10,11,2):
        top = h+.36-abs(z)/2
        yield 'purlin',block(-20-abs(z),20+abs(z),top-.36,top,z-.15,z+.15)
    for s in (-1,1):
        for a in (4,8):
            z = s*a
            yield 'nuki',block(-24,24,h-a/2-1.2,h-a/2-.8,z-.2,z+.2)
            for t in (-1,1):
                x = t*24
                yield 'ishi',block(x-.5,x+.5,0,.4,z-.5,z+.5)
                yield 'pillar',block(x-.34,x+.34,.4,h-a/2-1.2,z-.34,z+.34)
        for i in range(-32,32):
            yield 'screen',block(s*25-.09,s*25+.09,0,h-5,i/4,i/4+.13)
        yield 'sill',block(s*25-.16,s*25+.16,h-5,h-4.65,-8,8)
    for r,m in canopy():
        yield r,m.apply_translation((0,h,0))


def vault():
    def arch(m):
        x,y,z = m.vertices.T
        y += 8.5-z*z/6
        return m
    for j in range(-12,12):
        z = j/4
        for x in BENTS:
            yield 'rib',arch(block(x-.17,x+.17,-.4,0,z,z+.25))
        for i in range(-40,40):
            yield 'shell',arch(block(i/2,i/2+.5,0,.16,z,z+.25))
    for s in (-1,1):
        yield 'spring',block(-24,24,6.22,6.6,s*3-.2,s*3+.2)
        for x in BENTS:
            yield 'arm',block(x-.16,x+.16,5.9,6.22,*sorted((s*3,s*5)))


def members():
    yield 'ishi',block(-32,32,-2,0,-26,26)
    for x in (-16,0,16):
        for i in range(10):
            yield 'approach',block(x-3,x+3,-2,-1.8+.2*i,-30+.4*i,-29.6+.4*i)
    for z,h in HALLS:
        for r,m in hall(h):
            yield r,m.apply_translation((0,0,z))
    yield from vault()
    for i in range(5):
        yield 'dais',block(-5+i*.4,5-i*.4,.2*i,.2*i+.2,10+i*.4,16)
    yield 'gold',block(-1.5,1.5,1,1.8,13,15)
    yield 'gold',block(-1.5,1.5,1.8,4,14.7,15)
    for s in (-1,1):
        yield 'gold',block(s*1.36-.14,s*1.36+.14,1.8,2.5,13,14.7)
