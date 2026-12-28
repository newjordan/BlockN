"""Aki festival archery palace, speculative bowstring carpentry. Metres, Y up."""
from .garan import place, slope
from .kigumi import block
from .woolhall import cut_stock
from .bonsho import rod


def arc(x, upper=True):
    return (8 if upper else 6) + (9 if upper else 5)*(1-(x/16)**2)


def chord(a, upper):
    u,v = arc(a,upper),arc(a+2,upper)
    return lambda x,z: u+(v-u)*(x-a)/2


def packet(a, upper=True):
    """Three chord plies with two unequal stations of side-driven oak keys."""
    rise = chord(a,upper)
    xs = [0,.45,.75,1.25,1.55,2]
    for i,role in enumerate(('heart','sap','heart')):
        ys = [0,.1,.2,.3]
        m = cut_stock(xs,ys,[-.32,.32],lambda j,k,l:
            not ((i<2 and j==1 and k==2-2*i) or (i>0 and j==3 and k==4-2*i)))
        m.apply_translation([a,.3*i,0])
        m.vertices[:,1] += rise(m.vertices[:,0],0)
        yield role,m
    for i,x in enumerate((a+.45,a+1.25)):
        yield slope('oak',x,x+.3,-.46,.46,lambda t,z: rise(t,z)+.2+.3*i,.2)


def bent():
    for s in (-1,1):
        x = s*16
        yield 'ishi',block(x-.85,x+.85,-.5,.2,-.85,.85)
        yield 'pillar',block(x-.55,x+.55,.2,5.45,-.55,.55)
        # Scribe the two bearing faces to the unequal end pitches.
        heel = block(x-.55,x+.55,0,1,-.32,.32)
        u,t,_ = heel.vertices.copy().T
        run = (16-abs(u)).clip(min=0)/2
        heel.vertices[:,1] = (1-t)*(6.9+run*(arc(14,False)-6))+t*(8+run*(arc(14)-8))
        yield 'heel',heel
    yield 'string',block(-16.6,16.6,5.45,6,-.42,.42)
    for upper in (True,False):
        for a in range(-16,16,2):
            yield from packet(a,upper)
    for x in range(-16,17,2):
        if abs(x)<16:
            yield 'hanger',block(x-.1,x+.1,6,arc(x,False),-.14,.14)
            yield 'web',block(x-.14,x+.14,arc(x,False)+.9,arc(x),-.18,.18)
        yield 'saddle',block(x-.23,x+.23,arc(x)+.9,arc(x)+1.2,-.26,.26)


def canopy():
    for x in range(-16,17,2):
        yield 'purlin',block(x-.2,x+.2,arc(x)+1.2,arc(x)+1.5,-50,50)
    for a in range(-16,16,2):
        h = chord(a,True)
        for z in range(-50,51):
            yield slope('rafter',a,a+2,z-.08,z+.08,lambda x,z:h(x,z)+1.5,.2)
        for i in range(2):
            for j in range(100):
                yield slope('kawara',a+i,a+i+.99,j-50,j-49.01,lambda x,z:h(x,z)+1.7,.11)
    yield 'ridge',block(-.28,.28,18.81,19.25,-50,50)
    for s in (-1,1):
        for i in range(8):
            a,b = sorted((s*(16+i),s*(17+i)))
            def eave(x,z):
                return 6.15+.05*(abs(x)-23)**2+.9*((abs(x)-23)/7)**4+.001*z**2*(abs(x)-16)/6
            for j in range(-50,50):
                yield slope('kawara',a,b,j,j+.99,eave,.15)
            for z in range(-48,49,2):
                yield slope('rafter',a,b,z-.09,z+.09,lambda x,t:eave(x,t)-.25,.25)


def members():
    yield 'range',block(-16,16,-.5,0,-49,49)
    for z in range(-48,49,4):
        yield from place(bent(),0,z)
    yield from canopy()
    for s in (-1,1):
        for j in range(24):
            z = -48+4*j
            for i in range(24):
                x = s*(16.6+i*.25)
                yield 'board',block(x-.125,x+.125,0,.2,z,z+4)
            for y in (1,2,3,4,5):
                yield 'nuki',block(s*16-.12,s*16+.12,y,y+.24,z+.55,z+3.45)
            for i in range(12):
                x = s*16+.17
                t = z+.62+i*.24
                yield 'renji',block(x-.05,x+.05,1,5.24,t,t+.065)
        for z in range(-48,49,2):
            x = 22*s
            yield 'veranda',block(x-.18,x+.18,.2,5.95+.001*z*z,-.18+z,.18+z)
    for x in range(-12,13,3):
        yield 'butt',block(x-1,x+1,0,2.4,42,44)
        for i in range(5):
            yield 'ink' if i%2 else 'paper',rod([x,1.35,42-.03*(i+1)],[x,1.35,42-.03*i],.84-.16*i)
