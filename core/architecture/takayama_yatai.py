"""Takayama procession palace. Imagined overscale festival floats, Y up, metres."""
from math import pi, tan
from trimesh.creation import cylinder
from trimesh.transformations import rotation_matrix
from .kigumi import block, sori
from .woolhall import cut_stock


def sector():
    """Twelve mitred felloes. A tapered axial drift stitches cheek, tenon, cheek."""
    x = [-.5,-.1,-.055,.055,.1,.5]
    y = [1.22,1.35,1.46,1.6]
    z = [-.18,-.11,.11,.18]
    rim = cut_stock(x,y,z,lambda i,j,k: not (1<=i<=3 and k==1 or j==1 and i==2))
    edge = abs(rim.vertices[:,0])>.49
    rim.vertices[edge,0] *= 2*tan(pi/12)*rim.vertices[edge,1]
    # Leave side webs to keep the pierced spoke continuous.
    spoke = cut_stock([-.1,-.055,.055,.1],[.42,1.35,1.46,1.6],[-.11,.11],
                      lambda i,j,k: (i,j)!=(1,1))
    key = block(-.055,.055,1.35,1.46,-.24,.24)
    for role,m in [('felloe',rim),('spoke',spoke),('drift',key)]:
        v = m.vertices
        lip = (v[:,1]==1.46) & (abs(v[:,0])<.06)
        v[lip,1] += v[lip,2]*.16
        yield role,m


def wheel():
    hub = cylinder(.42/0.9659258262890683,.42,12)
    yield 'hub',hub.apply_transform(rotation_matrix(pi/12,[0,0,1]))
    stock = list(sector())
    for i in range(12):
        for role,m in stock:
            yield role,m.copy().apply_transform(rotation_matrix(i*pi/6,[0,0,1]))


def float_frame(accent):
    for x in (-2.6,2.6):
        yield 'axle',cylinder(.18,4.78,24).apply_translation([x,1.6,0])
        for s in (-1,1):
            for role,m in wheel():
                yield role,m.apply_translation([x,1.6,s*2.6])
            yield 'bearing',block(x-.29,x+.29,1.78,3.3,s*1.84-.2,s*1.84+.2)
    for k in range(3):
        a,b,y = 4.5-.55*k,3-.4*k,3.3+3.5*k
        for i in range(30):
            yield 'board',block(-a+i*a/15,-a+(i+1)*a/15,y,y+.18,-b,b)
        for s in (-1,1):
            z = s*(b-.95)
            yield 'nuki',block(-a,a,y+3.18,y+3.5,z-.16,z+.16)
            for x in (1.1-a,0,a-1.1):
                yield 'post',block(x-.15,x+.15,y+.18,y+3.18,z-.15,z+.15)
            for i in range(25):
                x = (i-12)*(a-.15)/12
                yield 'pale',block(x-.045,x+.045,y+.18,y+1.04,s*(b-.12)-.05,s*(b-.12)+.05)
                if i%2==0:
                    yield accent,block(x-.13,x+.13,y+2.39,y+3.04,z-.14,z+.14).apply_translation([0,0,s*.34])
            yield 'gold',block(-a,a,y+1.04,y+1.16,s*(b-.12)-.08,s*(b-.12)+.08)
            yield 'nuki',block(-a,a,y+3.04,y+3.18,z+s*.265-.225,z+s*.265+.225)
    for z in (-1.25,1.25):
        yield "sill",block(-2.55,2.55,13.8,14.58,z-.14,z+.14)
    yield from sori(4.2,3,2.9,2,13.8,5)
    yield 'gold',block(-1.3,1.3,15.8,16.16,-.1,.1)


def palace(levels):
    for k in range(levels):
        y = 9*k
        a,b = 14-2*k,11-2*k
        for i in range(80):
            yield 'board',block(-a+i*a/40,-a+(i+1)*a/40,y,y+.32,-b,b)
        for s in (-1,1):
            z = s*(b-1)
            for i in range(-4,5):
                x = i*(a-1)/4
                yield 'post',block(x-.38,x+.38,y+.32,y+8,z-.38,z+.38)
                for j in range(3):
                    w = .5+j*.4
                    yield 'gold' if j==1 else 'nuki',block(x-w,x+w,y+8+j/3,y+8+(j+1)/3,z-w,z+w)
            for h in (6.2,7.5):
                yield 'nuki',block(-a,a,y+h,y+h+.36,z-.21,z+.21)
            for i in range(101):
                x = (i-50)*(a-1)/50
                yield 'renji',block(x-.055,x+.055,y+6.56,y+7.5,z-.08,z+.08)
            for i in range(-3,4):
                t = i*(b-1)/4
                yield 'post',block(s*(a-1)-.38,s*(a-1)+.38,y+.32,y+9,t-.38,t+.38)
        last = k==levels-1
        yield from sori(a+2,b+2,b+1.9 if last else 4,5 if last else 2,y+9,12 if last else 6)
    yield 'gold',block(-3.1,3.1,9*levels+5,9*levels+5.55,-.1,.1)


def members():
    yield 'ishi',block(-51,51,-2,0,-48,48)
    for x in (-32,0,32):
        for role,m in palace(3 if x else 5):
            yield role,m.apply_translation([x,0,33])
    for i in range(6):
        for x in (-23,0,23):
            for role,m in float_frame(('scarlet','jade','gold')[(i+x)%3]):
                yield role,m.apply_translation([x,0,10-i*10])
