"""Yoshino-inspired twin noborirō climbing a ravine to a ridge sanctuary."""
from .kigumi import block
from .woolhall import cut_stock
from .garan import slope, place


def crossing():
    """Long projecting bearer, captured by opposed sliding wedges in each pile."""
    for s in (-1,1):
        x = 7*s
        yield 'pile',cut_stock([x-.6,x+.6],[-9,-1,-.2,-.16],[-.6,-.35,.35,.6],
                              lambda i,j,k: j!=1 or k!=1)
        for top in (False,True):
            m = block(x-.6,x+.6,-.4,-.2,-.35,.35)
            v = m.vertices
            mask = v[:,1]==(-.4 if top else -.2)
            v[mask,1] = -.3+s*(v[mask,0]-x)*.1
            yield 'kusabi' if top else 'drift',m
    yield 'bearer',block(-15,15,-1,-.4,-.35,.35)


def landing():
    for z in (.75,3.25):
        yield from place(crossing(),0,z)
        for s in (-1,1):
            yield 'ishi',block(s*7-.9,s*7+.9,-9.5,-9,z-.9,z+.9)
            for j in range(4):
                a,b = sorted((s*7.6,s*(8.2+j*.6)))
                yield 'nuki',block(a,b,-2.6+j*.4,-2.2+j*.4,z-.29,z+.29)
    for x in range(-15,16):
        if abs(x)!=7:
            yield 'joist',block(x-.13,x+.13,-.4,-.16,0,4)
    for j in range(16):
        yield 'board',block(-15.15,15.15,-.16,0,j/4,(j+1)/4)
    for z in (.15,3.85):
        for a,b in ((-15,-12),(-8,8),(12,15)):
            for i in range((b-a)*4+1):
                x = a+i/4
                yield 'nuki',block(x-.045,x+.045,0,1,z-.05,z+.05)
            yield 'rail',block(a-.1,b+.1,1,1.15,z-.1,z+.1)
    for x in (-15,15):
        for j in range(17):
            yield 'nuki',block(x-.05,x+.05,0,1,j/4-.05,j/4+.05)
        yield 'rail',block(x-.1,x+.1,1,1.15,0,4)


def roof(width,length,base,pitch):
    def skin(x,z):
        return base+pitch*z+.54*(width-abs(x))+.42*(abs(x)/width)**4
    for s in (-1,1):
        for j in range(length*3):
            z = j/3
            for i in range(width*4):
                a,b = sorted((s*i/4,s*(i+1)/4))
                yield slope('bark' if (i+j)%4 else 'cedar',a,b,z,z+1/3,skin,.12)
            for i in range(4):
                a,b = sorted((s*i*width/4,s*(i+1)*width/4))
                yield slope('taruki',a,b,z,z+.13,lambda x,z:skin(x,z)-.18,.18)
        x = s*width
        yield slope('fascia',x-.08,x+.08,0,length,lambda x,z:base+pitch*z+.08,.48)
    yield slope('ridge',-.22,.22,0,length,lambda x,z:base+pitch*z+.54*width+.03,.36)


def flight():
    for z in (.4,4,7.6):
        for x in (-2.2,2.2):
            yield 'ishi',block(x-.5,x+.5,-9.5,-9,z-.4,z+.4)
            yield 'pile',block(x-.29,x+.29,-9,z/2-1,z-.25,z+.25)
        yield slope('yoke',-2.65,2.65,z-.27,z+.27,lambda x,z:z/2-1,.48)
    for i in range(24):
        yield 'tread',block(-2,2,i/6,(i+1)/6,i/3,(i+1)/3)
    for x in (-2.2,0,2.2):
        yield slope('stringer',x-.26,x+.26,0,8,lambda x,z:.5*z-.52,.52)
        if not x:
            continue
        for j in range(33):
            z = j/4
            yield 'nuki',block(x-.06,x+.06,z/2,z/2+1,z-.06,z+.06)
        yield slope('rail',x-.1,x+.1,0,8,lambda x,z:.5*z+1,.15)
        for z in (.2,4,7.8):
            h = z/2
            yield 'hashira',block(x-.16,x+.16,h,h+3.4,z-.16,z+.16)
            for j in range(3):
                r = .22+.12*j
                yield 'nuki',block(x-r,x+r,h+3.4+.17*j,h+3.57+.17*j,z-.19,z+.19)
        yield slope('keta',x-.2,x+.2,0,8,lambda x,z:z/2+3.91,.43)
    yield from roof(3,8,4,.5)


def shrine():
    for j in range(56):
        yield 'board',block(-17,17,-.2,0,j/4,j/4+.25)
    for x in range(-16,17,4):
        yield 'sill',block(x-.33,x+.33,-.8,-.2,0,14)
        for z in (1,4,10,13):
            yield 'ishi',block(x-.8,x+.8,-1.3,-.8,z-.8,z+.8)
            yield 'hashira',block(x-.34,x+.34,0,7,z-.34,z+.34)
            for j in range(5):
                r = .45+j*.18
                yield 'nuki',block(x-r,x+r,7+j*.32,7.32+j*.32,z-.42,z+.42)
        yield 'tie',block(x-.3,x+.3,8.6,9,0,14)
        yield 'king',block(x-.25,x+.25,9,13.25,6.75,7.25)
        if x==16:
            continue
        for z in (4,10):
            if z==4 and abs(x+2)<4:
                continue
            yield 'plaster',block(x+.34,x+3.66,0,7,z-.09,z+.09)
            for i in range(15):
                a = x+.42+i*.22
                yield 'renji',block(a,a+.07,1,5,z-.18,z-.09)
    for d in (-6,-3,3,6):
        h = 8+.54*(10-abs(d))+.42*(d/10)**4-.18
        yield 'keta',block(-19,19,h-.35,h,7+d-.16,7+d+.16)
        for x in range(-16,17,4):
            yield 'queen',block(x-.19,x+.19,9,h-.35,7+d-.18,7+d+.18)
    yield from place(roof(10,38,8,0),19,7,1)
    for x in range(-15,16,3):
        yield 'gold',block(x-.23,x+.23,13.79,14.28,5,9)
    for x in (-17,17):
        for s in (-1,1):
            yield slope('chigi',x+.18*s-.17,x+.18*s+.17,2,12,lambda a,z:13.35+s*(z-7)*.62,.5)


def members():
    for i in range(6):
        y,z = 4*i,12*i
        yield 'slope',block(-16,16,-12,y-9.5,z,z+(12 if i<5 else 4))
        for role,m in landing():
            yield role,m.apply_translation([0,y,z])
        if i<5:
            for x in (-10,10):
                for role,m in flight():
                    yield role,m.apply_translation([x,y,z+4])
    yield 'ishi',block(-18,18,-12,18.7,64,78)
    for role,m in shrine():
        yield role,m.apply_translation([0,20,64])
