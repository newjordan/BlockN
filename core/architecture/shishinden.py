"""Kyoto-inspired audience palace. South stair climbs 3.6 m to a cypress stage."""
from .daibutsuden import tier
from .daigokuden import tower, octagon
from .garan import place
from .kigumi import block


def balustrade():
    """Laminate the newels around two continuous raking rails before capping."""
    def rake(a,b,h,k,u,v):
        m = block(a,b,h,k,u,v)
        m.vertices[:,1] += .36*m.vertices[:,2]
        return m

    for h in (.38,.96):
        yield 'runner',rake(-.06,.06,h,h+.16,-.15,10.15)
    for i in range(20):
        z = .25+.5*i
        a,b = z-.11,z+.11
        for x in (-.14,.06):
            m = rake(x,x+.08,0,1.24,a,b)
            m.vertices[[0,1,4,5],1] = .18*(i+1)
            yield 'stile',m
        m = rake(-.06,.06,0,.38,a,b)
        m.vertices[[0,1,4,5],1] = .18*(i+1)
        yield 'heel',m
        for h,k in ((.54,.96),(1.12,1.24)):
            yield 'web',rake(-.06,.06,h,k,a,b)
        yield 'giboshi',rake(-.16,.16,1.24,1.32,a-.03,b+.03)


def canopy():
    """Sagged silk gores held at all four edges by a suspended lacquer frame."""
    for s in (-1,1):
        z = 3*s
        yield 'yoke',block(-3.25,3.25,7,7.26,z-.12,z+.12)
        x = 3*s
        yield 'selvedge',block(x-.12,x+.12,7,7.26,-2.88,2.88)
        for t in (-3,3):
            yield 'cord',block(t-.055,t+.055,7.26,11,z-.055,z+.055)
        for j in range(29):
            u = (j-14)*.2
            yield 'tassel',block(u-.06,u+.06,6.3+.12*(j%3),7,z-.06,z+.06)
            yield 'veil',block(x-.05,x+.05,1.12+.04*(j%2),7,u-.093,u+.093)
    for i in range(30):
        for j in range(30):
            m = block(i*.2-3,i*.2-2.8,7.26,7.3,j*.2-3,j*.2-2.8)
            x,y,z = m.vertices.T
            y -= .68*(1-(x/3)**2)*(1-(z/3)**2)
            yield 'gold' if i%6==0 or j%6==0 else 'silk',m
    for a,b,r in ((0,.25,3.8),(.25,.85,3.5),(.85,1,3.6)):
        yield 'dais' if a==.25 else 'gold',octagon(r,a,b)
    yield 'seat',block(-1.3,1.3,1,1.65,-1,1)
    yield 'silk',block(-1.3,1.3,1.65,1.84,-1,1)
    yield 'gold',block(-1.3,1.3,1.84,4,.85,1)
    for i in range(5):
        yield 'tread',block(-1,1,0,1-.2*i,-4.2-.4*i,-3.8-.4*i)


def members():
    yield 'court',block(-58,58,-4,-3.6,-45,25)
    for x in range(-32,33,4):
        for z in range(-18,19,6):
            yield 'ishi',block(x-.65,x+.65,-3.6,-3.1,z-.65,z+.65)
            yield 'pier',block(x-.38,x+.38,-3.1,-.95,z-.38,z+.38)
        yield 'joist',block(x-.4,x+.4,-.95,-.52,-20,20)
    for z in range(-19,20,2):
        yield 'sleeper',block(-34,34,-.52,-.16,z-.18,z+.18)
    for i in range(170):
        yield 'board',block(i*.4-34,i*.4-33.6,-.16,0,-20,20)
    for i in range(20):
        yield 'flight',block(-8,8,-3.6,-3.42+i*.18,-30+i*.5,-29.5+i*.5)
    for x in (-7.75,-.25,.25,7.75):
        for r,m in place(balustrade(),x,-30):
            yield r,m.apply_translation([0,-3.6,0])
    for r,m in tier(30,16,12,19,16):
        if r in ('panel','renji','lintel') and m.centroid[2]<-15 and abs(m.centroid[0])<12:
            continue
        yield r,m
    yield 'ridge',block(-16,16,28,28.8,-1,1)
    for z in (0,6):
        # Seat on the inward tails of the uppermost through-arms.
        head = 12+16*(.48/19+.52/19**2)-.78
        for s in (-1,1):
            x = s*29
            yield 'shoe',block(x-.28,x+.28,head,head+.6,z-.23,z+.23)
        yield 'summer',block(-29.3,29.3,head+.6,head+1.5,z-.28,z+.28)
        for x in (-10,-4,4,10):
            yield 'drop',block(x-.13,x+.13,11,head+.6,z-.13,z+.13)
    for s in (-1,1):
        yield from place(canopy(),7*s,3)
        yield from place(tower(),44*s,-15)
