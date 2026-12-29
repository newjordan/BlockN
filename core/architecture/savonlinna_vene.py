"""Savonlinna Vene — imagined Saimaa regatta fleet of pine amphitheatres, Y up."""
from .kigumi import block
from .woolhall import cut_stock
from .bonsho import rod


def floor_joint(lap=.65):
    """One two-metre keelson repeat. Lower port first, then starboard, drift fore-aft."""
    xs = [-1.6,-.6,-.36,-.24,.24,.36,.6,1.6]
    ys = [.3,.42,.54,lap,.76,.88,1]
    def bore(i,j):
        return (i,j) in ((2,1),(4,4))
    yield 'keel',cut_stock([-1,*xs[1:-1],1],[0,*ys],[-1,-.3,.3,1],
                           lambda i,j,k: not j or (k!=1 and not bore(i,j-1)))
    for side in (0,1):
        def keep(i,j,k):
            port = i==0 or (i<6 and j<3)
            return port!=side and not bore(i,j)
        yield ('port','starboard')[side],cut_stock(xs,ys,[-.3,.3],keep)
    for x,y in ((-.3,.48),(.3,.82)):
        yield 'peg',block(x-.06,x+.06,y-.06,y+.06,-1,1)


def beam(z):
    return 10.5-8*(z/26)**4


def strip(side,z,d,t,u,profile,depth):
    """Loft a longitudinal plank between adjacent moulds; t,u run outboard."""
    m = block(t,u,0,depth,z,z+d)
    for p in m.vertices:
        p[1] += profile(p[0],p[2])
        p[0] = side*(1.6+beam(p[2])*p[0])
    if side<0:
        m.invert()
    return m


def hull(t,z):
    return .3+7*t*t


def vessel(rise):
    def sail(t,z):
        return 14+rise*(1-t)**2*(1-(z/26)**2)+6*t*t+5*(z/26)**4
    for j in range(-12,13):
        z = 2*j
        for role,m in floor_joint():
            yield role,m.apply_translation([0,0,z])
        yield 'pile',block(-.55,.55,-4,0,z-.4,z+.4)
        h = sail(0,z)
        yield 'mast',block(-.21,.21,1,h,-.21+z,.21+z)
        yield 'tie',block(-1.65,1.65,h-.38,h,z-.19,z+.19)
        yield 'walk',cut_stock([-1.6,-.21,.21,1.6],[1,1.16],[z-1,z-.21,z+.21,z+1],
                                   lambda i,j,k: i!=1 or k!=1)
        for s in (-1,1):
            for k in range(12):
                yield 'rib',strip(s,z-.3,.6,k/12,(k+1)/12,hull,.7)
                yield 'rafter',strip(s,z-.14,.28,k/12,(k+1)/12,sail,.36)
                t = (k+.5)/12
                x = s*(1.6+t*beam(z))
                level = 1+7*((k+1)/12)**2+.18
                yield 'riser',block(x-.09,x+.09,hull(t,z)+.66,level,z-.09,z+.09)
            x = s*(1.6+beam(z))
            yield 'pillar',block(x-.16,x+.16,8,sail(1,z),z-.16,z+.16)
            yield 'stay',rod((x,13,z),(s*(1.6+.65*beam(z)),sail(.65,z),z),.13)
            if not j%3:
                yield 'pile',block(x-.24,x+.24,-4,7.3,z-.24,z+.24)
                yield 'brace',rod((x,0,z),(s*(1.6+.55*beam(z)),hull(.55,z),z),.18)
    for j in range(-13,13):
        z = 2*j
        for s in (-1,1):
            for k in range(36):
                yield ('blue' if k%6 else 'cap'),strip(s,z,2,k/36,(k+1)/36,lambda t,v:hull(t,v)-.12,.12)
            for k in range(12):
                level = 1.18+7*((k+1)/12)**2
                yield 'bench',strip(s,z,2,k/12,(k+.87)/12,lambda t,v:level,.14)
            for k in range(96):
                role = 'snow' if 41<=k<54 or -4<=z<2 else 'copper'
                yield role,strip(s,z,2,k/96,(k+1)/96,lambda t,v:sail(t,v)+.36,.115)
            yield 'ridge',strip(s,z,2,0,.026,sail,.65)
    for s in (-1,1):
        yield 'ridge',block(-1.65,1.65,18.7,19.4,26*s-.15,26*s+.15)
        yield 'stem',rod((0,0,25*s),(0,21,27*s),.48)
        yield 'gold',rod((0,21,27*s),(0,24,28*s),.35)
    for j in range(-13,13):
        m = block(-1.6,1.6,0,.22,2*j,2*j+2)
        for p in m.vertices:
            p[1] += sail(0,p[2])
        yield 'snow',m


def members():
    for i in range(-2,3):
        for role,m in vessel(21-6*abs(i)):
            yield role,m.apply_translation([27*i,0,-8*abs(i)])
