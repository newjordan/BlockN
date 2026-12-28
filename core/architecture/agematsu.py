"""Agematsu: imagined Kiso gorge cascade of four monumental log-release gates."""
from .kigumi import block
from .woolhall import cut_stock


def guides():
    """Ploughed jambs with through tenons wedged above the joint lintel."""
    xs = [-.6,-.32,-.23,.23,.32,.6]
    zs = [3,3.4,3.55,3.72,3.96,4.1,4.25]
    def taper(m):
        x,y,z = m.vertices.T
        mask = y==9.15
        y[mask] += .16*x[mask]
        return m
    for s in (-1,1):
        jamb = cut_stock(xs,[0,8,8.8,9.15,9.42],zs,lambda i,j,k:
            not (i==2 and k==0) if j==0 else
            1<=i<=3 and 2<=k<=4 and not (j==2 and k==3))
        yield 'jamb',taper(jamb).apply_scale([1,1,s])
        yield 'kusabi',taper(block(-1,1,8.8,9.15,3.72,3.96)).apply_scale([1,1,s])
    yield 'lintel',cut_stock([-.78,-.32,.32,.78],[8,8.8],[-5,-4.1,-3.55,3.55,4.1,5],
                              lambda i,j,k: i!=1 or k not in (1,3))


def leaf(lift):
    if not 0<=lift<=4:
        raise ValueError('gate travel')
    for j in range(10):
        yield 'gate',block(-.2,.2,lift+.36*j,lift+.36*(j+1),-3.36,3.36)
    for z in (-2,2):
        for x in (-.34,.2):
            yield 'strap',block(x,x+.14,lift,lift+3.6,z-.17,z+.17)
        yield 'rope',block(-.06,.06,lift+3.6,8,z-.06,z+.06)


def flume():
    # Four metre level apron then a twenty metre run dropping six metres.
    for i in range(-2,22):
        def run(y,h,z,w):
            m = block(i,i+1,y,y+h,z,z+w)
            if i>=2:
                m.vertices[:,1] -= .3*(m.vertices[:,0]-2)
            return m
        for j in range(-12,12):
            yield 'board',run(-.32,.32,j/4,.25)
        if i not in (-1,0):
            for j in range(6):
                for z in (-3.4,3):
                    yield 'wall',run(j/4,.25,z,.4)
        if i>=2:
            for z in (-3,-1.2,.8,2.6):
                yield 'stringer',run(-.92,.6,z,.4)
            if i%3==0:
                y = -.92-.3*(i-2)
                m = block(i,i+.5,y-.55,y,-4,4)
                m.vertices[:,1] -= .3*(m.vertices[:,0]-i)
                yield 'sleeper',m
                for z in (-2.6,2.6):
                    p = block(i,i+.5,-10,y-.55,z-.25,z+.25)
                    x,v,_ = p.vertices.T
                    v[v>-10] -= .3*(x[v>-10]-i)
                    yield 'pile',p


def dam(depth):
    for j in range(depth):
        y = -1.8-j
        for i in range(-2,2):
            yield 'crib',block(i,i+.48,y,y+.5,-15,15)
        for z in range(-15,15):
            yield 'binder',block(-2,2,y+.5,y+1,z,z+.5)
            for i in range(-2,2):
                yield 'ishi',block(i+.48,i+1,y,y+.5,z,z+1)
    yield 'sill',block(-2,2,-.8,-.32,-15,15)
    for z in (-15,3):
        yield 'deck',block(-2,2,-.32,0,z,z+12)


def pavilion():
    for z in (-14,-10,-6,6,10,14):
        for x in (-1.5,1.5):
            yield 'pillar',block(x-.32,x+.32,0,10,z-.32,z+.32)
            for j in range(3):
                a = .44+.21*j
                yield 'arm',block(x-a,x+a,10+.32*j,10.32+.32*j,z-.38,z+.38)
        yield 'tie',block(-4,4,10.96,11.48,z-.34,z+.34)
        yield 'king',block(-.26,.26,11.48,14,z-.26,z+.26)
        for side in (-1,1):
            for bay in (0,2,4):
                beam = block(bay,bay+2,-.32,0,z-.22,z+.22)
                beam.vertices[:,1] += 14-.63*beam.vertices[:,0]
                yield 'principal',beam.apply_scale([side,1,1])
        for s in (-1,1):
            m = block(0,.28,11.48,13.8,z-.18,z+.18)
            m.vertices[:,0] += s*(3.4-(m.vertices[:,1]-11.48)*1.4)-.14
            yield 'brace',m
    for i in range(-6,7,2):
        y = 14-abs(i)*.63
        yield 'purlin',block(i-.2,i+.2,y,y+.4,-18,18)
    def bend(m):
        x,y,z = m.vertices.T
        y += 14.4-.63*abs(x)+1.65*(abs(z)/18)**12*(x/6)**2
        return m
    for j in range(-36,36):
        z = j/2
        for i in range(-12,12):
            x = i/2
            yield 'kawara',bend(block(x,x+.5,.24,.36,z,z+.5))
            yield 'roll',bend(block(x,x+.5,.36,.48,z+.18,z+.32))
            if i%4==0:
                yield 'rafter',bend(block(x,x+2,0,.24,z+.14,z+.36))
    yield 'ridge',block(-.32,.32,14.88,15.65,-18,18)


def members():
    for i in range(4):
        for stream in (dam(10+i%2*2),flume(),guides(),leaf(i),pavilion()):
            for role,m in stream:
                yield role,m.apply_translation([24*i-36,18-6*i,0])
