"""Ambositra Rova: imagined Malagasy highland woodcarvers' citadel, metres Y up.
Rosewood denotes appearance, not a contemporary sourcing recommendation.
"""
from .woolhall import cut_stock, block
from .garan import slope, place
from .hida import timber


def console(flare=.22):
    """Drop the fishtail into the open housing, then pin through the bed."""
    xs = [-2,-.29,-.09,.09,.29,2]
    zs = [-.6,-.4,-.09,.09,.6,3.6]
    def shape(m):
        x,_,z = m.vertices.T
        edge = abs(x)==.29
        x[edge] *= 1+flare*(.6-z[edge]).clip(0,1)/.29
        return m
    yield 'ledger',shape(cut_stock(xs,[-1,-.56,0],zs[:-1],lambda i,j,k:
        not (j and 0<i<4 and k or i==k==2)))
    yield 'rose',shape(cut_stock(xs[1:-1],[-.56,0],zs[1:],lambda i,j,k:i!=1 or k!=1))
    yield 'drift',block(-.09,.09,-1.12,0,-.09,.09)


def veranda(y):
    for x in range(-12,13,4):
        for role,m in console():
            yield role,m.apply_translation([x,y,6])
        yield 'post',block(x-.37,x+.37,y-5+(.14 if y>5 else 0),y-1,5.63,6.37)
        yield 'knee',timber([x,y-3,6.37],[x,y-.66,8.9],.16)
        yield 'newel',block(x-.17,x+.17,y+.14,y+1.72,9,9.34)
        if x==12:
            continue
        for h in (.14,1.55):
            yield 'gold',block(x+.17,x+3.83,y+h,y+h+.17,9.03,9.31)
        # Each solid fret has five open lights: cross at centre and corners.
        for i in range(6):
            a = x+.17+.61*i
            for j in range(2):
                b = y+.31+.62*j
                panel = cut_stock([0,.06,.19,.23,.38,.42,.55,.61],[0,.06,.19,.23,.39,.43,.56,.62],
                                  [9.1,9.24],lambda u,v,k:not (u==v==3 or u in (1,5) and v in (1,5)))
                yield ('amber' if (i+j)%2 else 'rust'),panel.apply_translation([a,b,0])
    for i in range(14):
        yield 'board',block(-14,14,y,y+.14,5.4+.3*i,5.698+.3*i)


def house(n):
    for floor in range(n):
        y = floor*5
        yield from veranda(y+5)
        yield from place(veranda(y+5),0,0,2)
        for x in range(-12,13,4):
            yield 'joist',block(x-.22,x+.22,y+4.35,y+5,-5.4,5.4)
        # Stairwell at east end, clear of the last two joists.
        for i in range(36):
            z = -5.4+.3*i
            yield 'board',block(-14,9 if 8<=i<28 else 14,y+5,y+5.14,z,z+.299)
            if 8<=i<28:
                yield 'board',block(11,14,y+5,y+5.14,z,z+.299)
                h = y+.14+.25*(i-7)
                yield 'tread',block(9,11,h-.14,h,z,z+.3)
        for x in (9.15,10.85):
            yield 'string',timber([x,y,-3],[x,y+5,3],.12)
        for s in (-1,1):
            for i in range(27):
                z = -5.4+.4*i
                yield 'earth',block(13.5*s-.18,13.5*s+.18,y,y+5,z,z+.398)
            for x in range(-10,11,4):
                yield 'bench',block(x-1.55,x+1.55,y+1,y+1.2,3*s-.55,3*s+.55)
                for d in (-1,1):
                    yield 'leg',block(x+d-.16,x+d+.16,y+(.14 if floor else 0),y+1,3*s-.38,3*s+.38)
    e = 5*n+3.14
    for x in range(-12,13,4):
        for z in (-9,9):
            yield "attic",block(x-.17,x+.17,e-1.42,e,z-.17,z+.17)
        yield "tie",block(x-.2,x+.2,e-.32,e,-10,10)
    for x in range(-12,13,4):
        yield 'king',block(x-.27,x+.27,e-3,e+16,-.27,.27)
    yield 'ridge',block(-16,16,e+16,e+16.5,-.3,.3)
    for s in (-1,1):
        for x in range(-15,16):
            yield 'rafter',timber([x,e+16,0],[x,e,10*s],.17)
        for i in range(32):
            a,b = sorted([s*i*10/32,s*(i+1)*10/32])
            for x in range(-32,32):
                yield slope(('ink','copper','bark')[(x*7+i*i)%3],x/2,x/2+.499,a,b,
                            lambda x,z:e+16.34-1.6*abs(z),.16)
        for j in range(-19,20):
            z = j*.5
            yield 'gablewood' if j%3 else 'gold',block(13.5*s-.13,13.5*s+.13,e,e+15.55-1.6*abs(z),z-.245,z+.245)
        for d in (-1,1):
            yield 'horn',timber([15*s+d*.22,e,10*d],[15*s+d*.22,e+20,-2.5*d],.21)


def members():
    yield 'clay',block(-51,51,-1,0,-35,38)
    for x,z,r,n,h in [(0,25,2,5,6),(-36,17,3,3,3),(36,17,1,3,3),
                      (-36,-16,3,2,1),(36,-16,1,2,1)]:
        a,b = (11,16) if r%2 else (16,11)
        yield 'earth',block(x-a,x+a,0,h,z-b,z+b)
        for role,m in place(house(n),x,z,r):
            yield role,m.apply_translation([0,h,0])
        b = 11
        for i in range(h*5):
            yield from place([('ishi',block(-6,6,0,h-i*.2,b+.36*i,b+.36*(i+1)))],x,z,r)
