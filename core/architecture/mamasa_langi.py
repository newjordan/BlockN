"""Langi — interpretive Mamasa ridge circle. Uru gable trees, metres Y up."""
from math import pi
from .woolhall import block, cut_stock
from .huanghe import turn


def fork(draft=.09):
    """Open bridle pierced through both ears and the ridge. Flat sole, sloping key head."""
    if not .04 <= draft <= .14:
        raise ValueError('key draft')
    x = [-.64,-.32,.32,.64]
    z = [-.5,-.18,.18,.5]
    y = [0,.32,.72,1.08]
    tree = cut_stock(x,[-1,*y],z,lambda i,j,k: j==0 or i!=1 and (j,k)!=(2,1))
    ridge = cut_stock(x[1:3],y,[-1.5,*z,1.5],lambda i,j,k:(j,k)!=(1,2))
    wedge = cut_stock([-.98,*x,.98],y[1:3],z[1:3],lambda *_:True)
    for role,m in [('uru',tree),('spine',ridge),('wedge',wedge)]:
        a,b,c = m.vertices.T
        bore = (b==.72)&(abs(c)==.18)
        b[bore] += draft*a[bore]
        yield role,m


def height(z):
    # Tangent chords meet at half-bays; an entire fork bears on one plane.
    t = 3*((z+1.5)//3)
    return 15+.045*t*(2*z-t)


def house():
    for z in range(-15,16,3):
        if abs(z)==15:
            m = block(-.32,.32,0,1.08,z-1.5,z+1.5)
            m.vertices[:,1] += height(m.vertices[:,2])
            yield 'spine',m
        for role,m in (fork() if abs(z)<15 else ()):
            a,b,c = m.vertices.T
            foot = b==-1
            b += height(z+c)
            b[foot] = .5
            yield role,m.apply_translation([0,0,z])
        m = block(-.08,.08,1.08,1.88,z-1.5,z+1.5)
        m.vertices[:,1] += height(m.vertices[:,2])
        yield 'crest',m
        if abs(z)<=9:
            for a in (-1.5,.5):
                yield 'board',block(-.64,.64,4,4.16,z+a,z+a+1)
        if abs(z)<15:
            yield 'pad',block(-.9,.9,-.21,.5,z-.8,z+.8)
        for s in (-1,1):
            def span(a,b):
                return sorted((s*a,s*b))
            # Split bamboo laid down the pitch with separate cover strips.
            for i in range(24):
                u = z-1.5+i*.125
                for role,w,h,d in [('bamboo' if i%3 else 'honey',.125,1.68,.12),('rib',.044,1.8,.07)]:
                    m = block(*span(.08,7.8),h,h+d,u,u+w)
                    x,y,v = m.vertices.T
                    y += height(v)-.88*abs(x)
                    yield role,m
            for i in range(4):
                t = z-1.5+i*.75
                m = block(*span(.64,7.8),1.32,1.68,t,t+.15)
                x,y,v = m.vertices.T
                y += height(v)-.88*abs(x)
                yield 'rafter',m
            for a in (.64,5.25):
                h = 1.32-.88*a
                m = block(*span(a,a+.32),h-.46,h,z-1.5,z+1.5)
                m.vertices[:,1] += height(m.vertices[:,2])-.88*(abs(m.vertices[:,0])-a)
                yield 'rail',m
            if abs(z)<15:
                # Shoulder under the inner purlin, clear of the wedge.
                m = block(*span(.64,1.28),-.6,0,z-.34,z+.34)
                x,y,v = m.vertices.T
                y += height(v)+.86-.88*abs(x)
                yield 'corbel',m
            if abs(z)<=9:
                yield 'pad',block(*span(4.8,6),-.21,.5,z-.6,z+.6)
                m = block(*span(5.16,5.66),.5,1,z-.25,z+.25)
                x,y,v = m.vertices.T
                y[y==1] = height(v[y==1])+1.32-.88*x[y==1]*s-.46
                yield 'stilt',m
                yield 'sill',block(*span(.64,5.16),3.4,4,z-.22,z+.22)
                for i in range(10):
                    u = z-1.5+.3*i
                    yield 'board',block(*span(.64,5.16),4,4.16,u,u+.3)
                    yield 'wall',block(*span(4.92,5.08),4.16,8.6,u,u+.3)
        m = block(-.32,.32,1.88,2.15,z-1.5,z+1.5)
        m.vertices[:,1] += height(m.vertices[:,2])
        yield 'ridge',m
    for s in (-1,1):
        for i in range(-16,17):
            x = i*.3
            lo = 6.9 if 4<=i<=9 else 4.16
            hi = height(10.5)+1.25-.88*abs(x)
            yield 'red',block(x-.15,x+.15,lo,hi,s*10.4-.1,s*10.4+.1)
            for j in range(14):
                y = 7+j*.62
                if y+.52>hi:
                    break
                m = block(x-.15,x+.15,y,y+.28,s*10.55-.05,s*10.55+.05)
                m.vertices[:,1] += (-1)**i*.8*(m.vertices[:,0]-x)
                yield ('coal','ivory','gold')[(j+abs(i)//4)%3],m
    for j in range(16):
        yield 'tread',block(1.03,2.87,4-.26*j,4.16-.26*j,-10.82-.32*j,-10.5-.32*j)
    for x in (1.04,2.86):
        m = block(x-.09,x+.09,0,4.16,-15.7,-15.38)
        m.vertices[:,2] += m.vertices[:,1]*.32/.26
        yield 'stringer',m


def members():
    stock = [(r,m.apply_translation([0,0,50])) for r,m in house()]
    for i in range(12):
        yield from turn(((r,m.copy()) for r,m in stock),i*pi/6)
        for j in range(12):
            yield from turn([('path',block(-1,1,-.21,0,3+2.6*j,5.54+2.6*j))],i*pi/6)
    yield 'grass',block(-71,71,-.6,-.21,-71,71)
