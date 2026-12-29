"""Toraja-inspired harvest court: five saddle halls with laminated bamboo scissors."""
from .woolhall import block, cut_stock, brace
from .garan import slope


def diagonal(m):
    u,v,z = m.vertices.T.copy()
    # The peg flares towards +Z; deform both bore walls to match.
    u[abs(abs(u)-.1)<1e-8] *= 1+.4*z[abs(abs(u)-.1)<1e-8]
    m.vertices[:,0] = u-v
    m.vertices[:,1] = u+v
    return m


def cradle():
    grid = [-10,-.32,-.1,.1,.32,1.05]
    for i in range(2):
        def keep(a,b,c):
            if i:
                a,b = b,a
            return a in (0,4) or c==i and not (a==2 and b==1)
        x,y = (grid[1:-1],grid) if i else (grid,grid[1:-1])
        m = diagonal(cut_stock(x,y,[-.4,0,.4],keep))
        feet = m.vertices[:,1]<-9
        m.vertices[feet,0] += (1-2*i)*(-10.32-m.vertices[feet,1])
        m.vertices[m.vertices[:,1]<-9,1] = -10.32
        yield ('sunrise','sunset')[i],m
    yield 'pin',diagonal(block(-.1,.1,-.1,.1,-.72,.72))


def lift(z):
    return 16*(abs(z)/32)**3


def hall(h):
    joint = list(cradle())
    for z in range(-32,33,4):
        y = h+lift(z)
        for role,m in joint:
            yield role,m.copy().apply_translation((0,y,z))
        yield 'tie',block(-11,11,y-10.72,y-10.32,z-.52,z+.52)
        for s in (-1,1):
            x = s*10
            yield 'ishi',block(x-.9,x+.9,0,.65,z-.9,z+.9)
            yield 'pile',block(x-.52,x+.52,.65,y-10.72,z-.52,z+.52)
            yield 'knee',brace(x,y-14,z,-s*3.4,3.28)
            yield 'king',block(x-.28,x+.28,y-10.32,y-6.24,z-.3,z+.3)
            for j in range(5):
                yield 'cuff',block(x-.58,x+.58,6+j*.5,6.23+j*.5,z-.58,z+.58)
        # Flat bearing at each fork; scarf-length pitched spans between forks.
        yield 'ridge',diagonal(block(.32,1.08,.32,1.08,-.4,.4)).apply_translation((0,y,z))
        if z<32:
            m = diagonal(block(.32,1.08,.32,1.08,.4,3.6))
            m.vertices[:,1] += (m.vertices[:,2]-.4)*(lift(z+4)-lift(z))/3.2
            yield 'ridge',m.apply_translation((0,y,z))
        yield 'joist',block(-12,12,4,4.6,z-.26,z+.26)
        for x in (-5,5):
            yield 'stilt',block(x-.4,x+.4,0,4,z-.4,z+.4)
    for z in range(-32,32):
        for j in range(4):
            yield 'board',block(-12,12,4.6,4.8,z+j/4,z+j/4+.248)
        for s in (-1,1):
            for j in range(4):
                x = s*11.8
                yield 'rail',block(x-.08,x+.08,4.8,6,z+j/4,z+j/4+.1)
            yield 'nuki',block(x-.16,x+.16,6,6.2,z,z+1)
            for j in range(4):
                x = s*(4+j)
                yield 'dais',block(x-.5,x+.5,4.8,5.1+.35*j,z,z+1)
    for s in (-1,1):
        for j in range(24):
            a = 32+j*.36
            yield 'tread',block(-3,3,4.46-.2*j,4.8-.2*j,*sorted((s*a,s*(a+.36))))
        yield 'sill',block(-14,14,h-6.5,h-6,s*32.6-.26,s*32.6+.26)
        for x in (-10,10):
            yield 'gablepost',block(x-.34,x+.34,4.8,h-6.5,s*32.6-.26,s*32.6+.26)
            yield 'foot',block(x-.45,x+.45,0,4.8,s*32.6-.26,s*32.6+.26)
        # Painted hanging gables, stepped to follow the deep rakes.
        for i in range(-28,28):
            for j in range(23-int(abs(i+.5)*.75)):
                y = h-6+j
                role = ('ivory','lacquer','coal','ochre','coal','lacquer')[int(abs(i+.5)+2*j)%6]
                yield role,block(i/2,i/2+.49,y,y+1,s*32.6-.12,s*32.6+.12)
    for z in range(-34,34):
        for s in (-1,1):
            for i in range(15):
                a,b = sorted((s*i,s*(i+1)))
                def skin(x,t):
                    return h+lift(t)+2.16-.84*abs(x)
                yield slope('rafter',a,b,z-.13,z+.13,lambda x,t:skin(x,z),.42)
                yield slope('rattan',a,b,z,z+1,lambda x,t:skin(x,t)+.42,.18)
                for j in range(2):
                    dye = 'ochre' if i==14 or abs(z+.5)>33 else ('thatch','reed')[(i+j+z//4)%2]
                    yield slope(dye,a+j*.5,a+j*.5+.496,z,z+1,lambda x,t:skin(x,t)+.6,.22)


def members():
    for i in range(-2,3):
        for role,m in hall(32-4*abs(i)):
            yield role,m.apply_translation((35*i,0,-6*i*i))
