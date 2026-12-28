"""Echigo snow-country weaving towers. Interpretive model in metres, Y up."""
from .garan import place, slope
from .kigumi import block
from .nishijin import line
from .woolhall import cut_stock


def harness():
    """Split stile heads spread by maple wedges into bell-mouth mortises."""
    head = cut_stock([-1.1,-.91,-.81,.81,.91,1.1],[.4,.6],[-.1,-.05,.05,.1],
                     lambda i,j,k: not (i in (1,3) and k==1))
    for s in (-1,1):
        for d in (-1,1):
            v = head.vertices
            mask = abs(v[:,0]-(s*.86+d*.05))<1e-7
            v[mask,0] += d*.1*(v[mask,1]-.4)
    yield 'head',head
    yield 'foot',block(-.95,.95,-.56,-.4,-.09,.09)
    for s in (-1,1):
        stile = cut_stock([-.09,-.05,-.01,.01,.05,.09],[-.4,.4,.6],[-.09,-.05,.05,.09],
                          lambda i,j,k: j==0 or (i in (1,3) and k==1))
        wedge = block(-.01,.01,.4,.66,-.05,.05)
        for role,m in [('stile',stile),('wedge',wedge)]:
            x,y,z = m.vertices.copy().T
            m.vertices[:,0] = s*.86+x+(2*(x>0)-1)*.1*(y-.4).clip(min=0)
            yield role,m


def loom(lift):
    if not 0 <= lift <= .16:
        raise ValueError('jack travel')
    for s in (-1,1):
        a = s*1.3
        yield 'sole',block(a-.1,a+.1,0,.18,-1.8,1.8)
        yield 'upright',block(a-.1,a+.1,.18,3,-.36,.36)
        for b in (-1.55,1.55):
            yield 'cheek',block(a-.1,a+.1,.18,1.55,b-.1,b+.1)
        yield 'roller',line([-1.2,1.38,1.55*s],[1.2,1.38,1.55*s],.12)
        z = .18*s
        h = 1.5+(lift if s>0 else .16-lift)
        for role,m in harness():
            yield role,m.apply_translation([0,h,z])
        for t in (-1,1):
            # Twin fixed-length jacks pivot at the outer standards.
            tip = t*(1.2-(.64**2-(h-1.5)**2)**.5)
            yield 'jack',line([t*1.2,2.66,z],[tip,h+1.16,z],.05)
            yield 'sling',line([tip,h+1.16,z],[.56*t,h+.6,z],.018)
        for i in range(12):
            x = (2*i-11.5+(s+1)/2)*.06
            yield 'heddle',block(x-.007,x+.007,h-.4,h+.4,z-.007,z+.007)
            for t in (-1,1):
                yield slope('silk' if s>0 else 'indigo',x-.022,x+.022,*sorted((z,t*1.55)),
                            lambda u,v:h+(1.5-h)*(v-z)/(t*1.55-z),.014)
    yield 'caprail',block(-1.45,1.45,3,3.17,-.36,.36)


def tower(rise):
    def roof(x,z):
        return 15+rise*(1-abs(x)/12)
    for z in range(-24,25,4):
        for x in (-10,-5,5,10):
            yield 'ishi',block(x-.6,x+.6,-.6,0,z-.6,z+.6)
            yield 'pillar',block(x-.3,x+.3,0,14.4,z-.3,z+.3)
        yield 'tie',block(-11,11,14.4,15,z-.29,z+.29)
        for x in (-8,-4,0,4,8):
            yield 'king',block(x-.2,x+.2,15,roof(x,z),z-.2,z+.2)
        for a in (-12,0):
            yield slope('principal',a,a+12,z-.25,z+.25,roof,.42)
    for x in range(-12,13,2):
        h = roof(x,0)+.42
        yield 'purlin',block(x-.15,x+.15,h,h+.34,-26,26)
    for a in (-12,0):
        for j in range(-51,52):
            yield slope('rafter',a,a+12,j/2-.09,j/2+.09,lambda x,z:roof(x,z)+.76,.22)
        for x in range(a,a+12):
            for j in range(-52,52):
                yield slope('kawara',x,x+.996,j/2,j/2+.496,lambda x,z:roof(x,z)+.98,.14)
    h = 16.12+rise
    yield 'ridge',block(-.36,.36,h,h+.55,-26,26)
    for s in (-1,1):
        z = s*24.45
        for i in range(-23,24):
            x = i*.5
            yield 'gable',block(x-.24,x+.24,15,roof(abs(x)+.24,z),z-.1,z+.1)
        for y in (0,6,12):
            for i in range(-40,41):
                if abs(i)<7 and (s<0 or not y):
                    continue
                yield 'renji',block(i/4-.055,i/4+.055,y,y+(2.4 if y==12 else 5.4),z-.08,z+.08)
    for y in (0,6,12):
        for j in range(-72,72):
            yield 'board',block(-11,11,y-.18,y,j/3,j/3+.33)
        for z in range(-24,25,2):
            yield 'joist',block(-11,11,y-.6,y-.18,z-.16,z+.16)
        if y<12:
            for x in (-3,3):
                for z in range(-20,21,8):
                    for role,m in place(loom(.16 if x>0 else 0),x,z):
                        yield role,m.apply_translation([0,y,0])
        else:
            for x in range(-8,9,2):
                for z in range(-22,23,4):
                    yield 'indigo' if x%4 else 'silk',block(x-.67,x+.67,12.55,14.28,z-.04,z+.04)
                yield 'rod',block(x-.06,x+.06,14.28,14.4,-24,24)


def members():
    yield 'snow',block(-48,48,-1,-.6,-32,32)
    for x in (-30,0,30):
        yield from place(tower(11 if x else 17),x,0)
    for x in (-15,15):
        for z in (-16,0,16):
            for y in (6,12):
                for j in range(-16,16):
                    yield 'bridge',block(x+j/4,x+j/4+.248,y-.18,y,z-2,z+2)
                for s in (-1,1):
                    b = z+s*1.8
                    yield 'girder',block(x-5,x+5,y-.74,y-.18,b-.17,b+.17)
                    yield 'rail',block(x-4,x+4,y+1.2,y+1.36,b-.1,b+.1)
                    for j in range(-15,16):
                        yield 'baluster',block(x+j/4-.04,x+j/4+.04,y,y+1.2,b-.04,b+.04)
    # Switchback stairs across the south facades; landings return to centre.
    for x in (-30,0,30):
        yield "ishi",block(x-6.5,x-4.5,-.6,0,-28,-26)
    for x in (-30,0,30):
        for s,y in ((1,0),(-1,6)):
            for i in range(30):
                a = x-4.5*s+s*(i+.5)*.3
                yield 'tread',block(a-.15,a+.15,y+.2*i,y+.2*(i+1),-28,-26)
            for z in (-27.85,-26.15):
                yield slope('stringer',x-4.5,x+4.5,z-.12,z+.12,
                            lambda u,v:y+3+s*(u-x)*2/3-.55,.45)
            a,b = sorted((x-1.5*s,x+6.5*s))
            yield 'landing',block(a,b,y+5.7,y+6,-26,-24)
            a,b = sorted((x+4.5*s,x+6.5*s))
            yield 'landing',block(a,b,y+5.7,y+6,-28,-26)
            for z in (-27.6,-25):
                yield 'prop',block(x+5.5*s-.2,x+5.5*s+.2,-.6,y+5.7,z-.2,z+.2)
