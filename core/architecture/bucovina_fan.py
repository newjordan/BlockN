"""Bucovina fân court: imagined monumental hay barracks, metres, Y up."""
from .kigumi import block
from .woolhall import cut_stock, brace


LEVELS = (12, 13.4, 14.8)


def lift(stage=0, draw=0):
    """Two orthogonal oak dogs at different heights; pull both before raising."""
    if stage not in range(3) or draw < 0:
        raise ValueError('outside lift range')
    h = LEVELS[stage]
    a = [-.35,-.10,.10,.35]
    b = [-.85,-.36,-.10,.10,.36,.85]
    holes = [v+d for v in LEVELS for d in (-.34,-.14,.14,.34)]
    yield 'mast',cut_stock(a,[1.6,*holes,15.7],a,
                          lambda i,j,k: not (j%4==1 and k==1 or j%4==3 and i==1))
    yield 'collar',cut_stock(b,[h+d for d in (-.6,-.34,-.14,.14,.34,.6)],b,
                             lambda i,j,k: not (0<i<4 and 0<k<4 or
                                               j==1 and k==2 or j==3 and i==2))
    yield 'dog',block(-1.12+draw,1.12+draw,h-.34,h-.14,-.1,.1)
    yield 'bolt',block(-.1,.1,h+.14,h+.34,-1.12+draw,1.12+draw)


def hip(a,h):
    """Common pitch on four planes; shrink each shingle row to the hip lines."""
    for side in range(4):
        width = a if side%2==0 else 11
        for row in range(34):
            d = 11*row/34
            n = round(3*(width-d))
            for j in range(n):
                m = block(-1+2*j/n,-1+2*(j+.99)/n,0,.15,d,d+10.99/34)
                x,y,z = m.vertices.T
                x *= width-z
                y += h+1.5*z
                z[:] = (11 if side%2==0 else a)-z
                for _ in range(side):
                    x[:],z[:] = z.copy(),-x.copy()
                m.invert()
                yield 'red' if row in (3,4,24) else 'kawara',m
    yield 'ridge',block(10.8-a,a-10.8,h+16.48,h+17,-.3,.3)
    for s in (-1,1):
        for t in (-1,1):
            m = brace(s*a,h-.3,t*11,-11*s,16.5)
            m.vertices[:,2] -= t*(m.vertices[:,1]-h+.3)/1.5
            yield 'hip',m
        x = s*(a-11)
        for j,r in enumerate((.42,.25,.48,.28,.17,.1)):
            yield 'gold',block(x-r,x+r,h+17+j*.5,h+17.5+j*.5,-r,r)


def barn(bays,stage):
    h = LEVELS[stage]
    b = bays*6
    parts = list(lift(stage))
    for j in range(-2*b-6,2*b+6):
        yield 'board',block(.5*j,.5*j+.49,1,1.3,-8,8)
    for x in range(-b,b+1,6):
        yield 'sill',block(x-.4,x+.4,.55,1,-8,8)
        for s in (-1,1):
            z = s*6
            yield 'ishi',block(x-.9,x+.9,0,.55,z-.9,z+.9)
            yield 'shoe',block(x-.65,x+.65,1.3,1.6,z-.65,z+.65)
            for role,m in parts:
                yield role,m.copy().apply_translation([x,0,z])
            u = s*5.4
            yield 'queen',block(x-.21,x+.21,h+1.2,h+5.1,u-.21,u+.21)
            for t in (-1,1):
                yield 'knee',brace(x,h+2.5,u,t*2.7,2.6)
            if x<b:
                for j in range(19):
                    v = x+.3*j+.3
                    yield 'red',block(v-.07,v+.07,h+4.4-.16*abs(j%6-3),h+5.1,u-.08,u+.08)
        yield 'tie',block(x-.25,x+.25,h+5.1,h+5.7,-5.5,5.5)
        yield 'king',block(x-.18,x+.18,h+5.7,h+14,-.18,.18)
        for s in (-1,1):
            m = brace(0,h+5.7,0,s*2.5,4.25)
            m.vertices[:] = m.vertices[:,[2,1,0]]*[-1,1,1]
            yield 'knee',m.apply_translation([x,0,0])
    for s in (-1,1):
        z = 5.4*s
        yield 'plate',block(-b-1,b+1,h+.6,h+1.2,z-.22,z+.22)
        yield 'purlin',block(-b-3,b+3,h+5.7,h+5.9,5*s-.09,5*s+.09)
        for i in range(7):
            yield 'tread',block(-2,2,0,1.3*(7-i)/7,8+i*.42,8.42+i*.42).apply_translation([s*(b-3),0,0])
        for i in range(-2*b,2*b+1):
            m = block(i*.5-.105,i*.5+.105,-.3,0,0,11)
            _,y,z = m.vertices.T
            y += h+14-1.5*z
            z *= s
            if s<0:
                m.invert()
            yield 'rafter',m
        for j in range(-21,22):
            run = 11-abs(j)*.5
            m = block(0,run,-.28,0,j*.5-.1,j*.5+.1)
            x,y,_ = m.vertices.T
            y += h-2.5+1.5*x
            x[:] = s*(b+11-x)
            if s>0:
                m.invert()
            yield 'jack',m
        for x in range(-b+3,b,6):
            for j in range(14-stage):
                w = 2.42-.22*max(j-8,0)
                for i in range(6):
                    z = s*3+(i-2.5)*w/3
                    yield 'straw' if (i+j)%3 else 'gold',block(x-w,x+w,1.3+.6*j,1.89+.6*j,z-w/6,z+w/6)
    yield from hip(b+11,h-2.5)


def members():
    for i in range(-2,3):
        for role,m in barn(7-abs(i)*2,2-abs(i)):
            yield role,m.apply_translation([0,0,i*25])
