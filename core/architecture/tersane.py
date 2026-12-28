"""Golden Horn imperial arsenal study: three pointed timber vaults, metres Y up."""
from .garan import place, slope
from .kigumi import block
from .woolhall import cut_stock


def cradle():
    """Full-width bed with reduced ends and vertical, 1:10 tusks outside both jaws."""
    bed = cut_stock([-5.2,-4.75,-4.55,-3.65,3.65,4.55,4.75,5.2],
                    [.4,.55,1.05,1.2],[-.45,-.22,-.09,.09,.22,.45],
                    lambda i,j,k: i==3 or (j==1 and 1<=k<=3 and not (i in (1,5) and k==2)))
    x,y,z = bed.vertices.T
    for s in (-1,1):
        mask = x==s*4.75
        bed.vertices[mask,0] += s*.1*(y[mask]-.8)
    yield 'bed',bed
    for s in (-1,1):
        jaw = cut_stock([3.65,4.55],[.4,.55,1.05,2.0],[-.54,-.22,.22,.54],
                        lambda i,j,k: (j,k)!=(1,1))
        key = block(4.55,4.75,.22,1.52,-.09,.09)
        mask = key.vertices[:,0]>4.6
        key.vertices[mask,0] += .1*(key.vertices[mask,1]-.8)
        for role,m in [('jaw',jaw),('tusk',key)]:
            if s<0:
                m.vertices[:,[0,2]] *= -1
            yield role,m


def crown(x):
    return 20-.48*abs(x)-.036*x*x


def vault():
    for z in range(-36,37,4):
        for s in (-1,1):
            x = 11*s
            yield 'ishi',block(x-.8,x+.8,-2,.4,z-.8,z+.8)
            yield 'pillar',block(x-.44,x+.44,.4,9.5,z-.44,z+.44)
            yield 'capital',block(x-.85,x+.85,9.5,crown(11),z-.55,z+.55)
        for a in range(-11,11):
            yield slope('arch',a,a+1,z-.33,z+.33,lambda x,t:crown(x),.76)
    for a in range(-11,12):
        h = crown(a)+.76
        yield 'purlin',block(a-.14,a+.14,h,h+.32,-38,38)
    for a in range(-11,11):
        for z in range(-38,39):
            yield slope('rafter',a,a+1,z-.075,z+.075,lambda x,t:crown(x)+1.08,.2)
        for z in range(-38,38):
            for i in (0,.5):
                yield slope('kawara',a+i,a+i+.495,z,z+.99,
                            lambda x,t:crown(a)+1.28+(x-a)*(crown(a+1)-crown(a)),.11)
    yield 'ridge',block(-.26,.26,21.39,21.85,-38,38)


def hull(planks):
    yield 'keel',block(-.36,.36,1.2,1.94,-33,33)
    # Flared rib sections narrow towards both stems; leave one galley in frame.
    for s in (-1,1):
        def shell(z,d,offset):
            return s*(.36+(1-(z/33)**2)*(9*d-3*d*d)+offset),1.2+7*d*d
        for z in range(-32,33,2):
            for j in range(10):
                m = block(0,.21,j/10,(j+1)/10,z-.14,z+.14)
                u,d,t = m.vertices.copy().T
                m.vertices[:,0],m.vertices[:,1] = shell(t,d,u)
                if s<0:
                    m.invert()
                yield 'rib',m
        for z in range(-32,32,2):
            for j in range(10):
                if j<9 and not planks:
                    continue
                m = block(.21,.33,j/10,(j+1)/10,z,z+2)
                u,d,t = m.vertices.copy().T
                m.vertices[:,0],m.vertices[:,1] = shell(t,d,u)
                if s<0:
                    m.invert()
                yield 'wale' if j==9 else 'strake',m
    for z in (-32.5,32.5):
        yield 'stem',block(-1.08,1.08,1.94,9.5,z-.5,z+.5)


def members():
    yield 'sea',block(-43,43,-2,-1,-62,42)
    for x in (-36,-12,12,36):
        yield 'quay',block(x-3,x+3,-2,0,-46,40)
        for z in range(-46,40):
            yield 'board',block(x-3,x+3,0,.21,z,z+.98)
    for x in (-24,0,24):
        yield from place(vault(),x,0)
        for dx in (-4.1,0,4.1):
            yield 'runner',block(x+dx-.5,x+dx+.5,-.12,.4,-42,36)
        for z in range(-32,33,4):
            yield 'sleeper',block(x-9,x+9,-1.25,-.12,z-.6,z+.6)
            yield from place(cradle(),x,z)
        yield from place(hull(x!=0),x,0)
