"""Emme cheese exchange. Speculative Swiss market bridge, metres, Y up."""
from .bonsho import rod
from .garan import place
from .kigumi import block
from .woolhall import cut_stock


def stirrup():
    """One continuous taper across two unequal eyes at each end of a sling."""
    for s in (-1,1):
        a = .5*s
        cheek = cut_stock([a-.15,a+.15],[2.4,2.6,3,6.8,7.2,7.4],[-.24,-.12,.12,.24],
                          lambda i,j,k: k!=1 or j not in (1,3))
        x,y,_ = cheek.vertices.T
        for level in (2.6,7.2):
            eye = abs(y-level)<1e-8
            y[eye] += .12*x[eye]
        yield 'cheek',cheek
    for lo,hi,slope in ((2.6,3,2.6),(6.8,7.2,7.2)):
        m = block(-.95,.95,lo,hi,-.12,.12)
        x,y,_ = m.vertices.T
        eye = abs(y-slope)<1e-8
        y[eye] += .12*x[eye]
        yield 'cotter',m


def rise(x):
    return -3.6-11*(x/24)**2


def vault():
    for z in (-6,-2,2,6):
        for j in range(6):
            # Stagger butt lines, retaining common one-metre bending stations.
            start = -24
            while start<24:
                end = min(24,start+(3 if start==-24 and j%2 else 6))
                m = cut_stock(range(start,end+1),[j*.25,(j+1)*.25],[z-.48,z+.48],lambda *p: True)
                m.vertices[:,1] += rise(m.vertices[:,0])
                yield 'fir' if j%2 else 'larch',m
                start = end
        for x in range(-20,21,4):
            m = cut_stock([x-.38,x,x+.38],[0,1],[z-.38,z+.38],lambda *p: True)
            u,y,_ = m.vertices.T
            y[:] = [-1.4 if h else rise(x)+1.5+abs(v-x)*(rise(x+(1 if v>x else -1))-rise(x)) for v,h in zip(u,y)]
            yield 'prop',m
            if abs(x)>=12:
                yield 'wind',rod((x,rise(x)+2,z),(x,-1.4,z+(-4 if z>0 else 4)),.14)
    for x in range(-20,21,4):
        yield 'floorbeam',block(x-.4,x+.4,-1.4,-.7,-7,7)


def roof(x,z):
    return max(14-.8*abs(z),20-1.6*abs(x))


def hall():
    yield from vault()
    for i in range(-24,24):
        rafter = cut_stock([i-.09,i+.09],range(2),range(-10,11),lambda *p: True)
        for v in rafter.vertices:
            v[1] = roof(i,v[2])+.24*(v[1]-1)
        yield 'rafter',rafter
    for i in range(120):
        x = -24+i*.4
        yield 'deck',block(x,x+.4,-.2,0,-7,7)
        for j in range(100):
            z = -10+j*.2
            m = block(x,x+.4,0,.13,z,z+.2)
            for v in m.vertices:
                v[1] += roof(v[0],v[2])
            yield ('rust','clay','brick')[(i*7+j*j+i*j)%3],m
    for x in range(-24,24,4):
        yield 'tie',block(x-.35,x+.35,6,6.8,-8,8)
        yield 'king',block(x-.18,x+.18,6.8,roof(x,0),-.18,.18)
        for s in (-1,1):
            z = s*6
            yield 'post',block(x-.3,x+.3,0,6,z-.3,z+.3)
            yield 'knee',rod((x,4,z),(x,6,s*4),.18)
            yield 'brace',rod((x,4,z),(x+2,6,z),.14)
            yield 'brace',rod((x+4,4,z),(x+2,6,z),.14)
            yield 'queen',rod((x,6.8,s*7),(x,roof(x,0),0),.2)
            yield from place(stirrup(),x,s*4)
            yield 'bar',block(x-.35,x+.35,3,3.42,4*s-1,4*s+1)
            for j in range(7):
                a = 4*s+.26*(j-3)
                yield 'rack',block(x,x+4,3.42,3.56,a-.12,a+.12)
            for j in range(4):
                a = x+.5+j
                for h in range(3):
                    yield 'cheese',rod((a,3.56+.24*h,s*4),(a,3.8+.24*h,s*4),.44)
            for j in range(16):
                a = x+j*.25
                yield 'pale',block(a,a+.13,0,1.3,z-.08,z+.08)
            yield 'rail',block(x,x+4,1.3,1.52,z-.12,z+.12)
            yield 'plate',block(x,x+4,5.68,6,z-.2,z+.2)
            yield 'counter',block(x,x+4,1,1.16,4*s-.88,4*s+.88)
            for a in (x+.6,x+3.4):
                yield 'leg',block(a-.16,a+.16,0,1,4*s-.6,4*s+.6)
    for s in (-1,1):
        for i in range(-16,16):
            x = i*.5
            y = 20-1.6*max(abs(x),abs(x+.5))
            yield 'cream',block(x,x+.5,6.8,y,9*s-.12,9*s+.12)
            yield 'fir',block(x,x+.1,6.8,y,9*s-.29,9*s+.29)
        yield 'lintel',block(-8,8,6.35,6.8,9*s-.4,9*s+.4)
        for x in (-4,0,4):
            yield 'outrigger',rod((x,4,s*6),(x,6.4,s*9),.21)
        for y in (10,14):
            for k in range(2):
                a,b = ((1.25,.36),(.36,1.25))[k]
                yield 'white',block(-a,a,y-b,y+b,9.5*s-.06,9.5*s+.06)
            yield 'red',block(-1.65,1.65,y-1.65,y+1.65,9.365*s-.075,9.365*s+.075)


def members():
    yield 'river',block(-73,73,-18,-17,-18,18)
    for x in (-48,0,48):
        yield from place(hall(),x,0)
    for z in range(-6,7):
        yield 'joist',block(-72,72,-.7,-.2,z-.22,z+.22)
    for z in (-6,6):
        yield from place(stirrup(),72,2*z/3)
        yield 'bar',block(71.65,72.35,3,3.42,2*z/3-1,2*z/3+1)
        yield "post",block(71.7,72.3,0,6,z-.3,z+.3)
    yield "tie",block(71.65,72.35,6,6.8,-8,8)
    for x in (-72,-24,24,72):
        yield 'ishi',block(x-2,x+2,-18,-14.6,-8,8)
        for z in (-6,-2,2,6):
            yield 'pier',block(x-.58,x+.58,-12.55,-1.4,z-.58,z+.58)
            heel = cut_stock([x-.58,x,x+.58],[-13.1,-12.55],[z-.48,z+.48],lambda *p: True)
            u,y,_ = heel.vertices.T
            y[y<-13] += abs(u[y<-13]-x)*(rise(23)-rise(24))
            yield 'heel',heel
            # Splayed bearing under the first metre of each live spring.
            for d in (-1,1):
                if abs(x+d)>72:
                    yield 'stop',block(min(x,x+d),max(x,x+d),-14.6,-13.1,z-.48,z+.48)
                    continue
                seat = block(min(x,x+d),max(x,x+d),-14.61,-14.6,z-.48,z+.48)
                u,y,_ = seat.vertices.T
                y[y>-14.605] += abs(u[y>-14.605]-x)*(rise(23)-rise(24))
                yield 'seat',seat
        yield 'floorbeam',block(x-.6,x+.6,-1.4,-.7,-7,7)
