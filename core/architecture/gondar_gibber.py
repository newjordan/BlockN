"""Gibber — imagined Gondarine imperial banquet mountain, not a reconstruction. Y up."""
from .kigumi import block
from .woolhall import cut_stock
from .garan import slope
from .hakama_shoro import rod


def truss(w=.09):
    """Twin square drifts lock the shouldered king pendant through a cedar chord."""
    if not .05 <= w <= .14:
        raise ValueError('drift half width')
    x = [-.4,-w,w,.4]
    y = [0,.28-w,.28+w,.82-w,.82+w,1.1]
    z = [-.28,.28]
    yield 'chord',cut_stock([-9,*x,9],y,[-.62,*z,.62],
        lambda i,j,k: i in (0,4) or (k!=1 and not(i==2 and j in (1,3))))
    yield 'king',cut_stock([-.6,*x,.6],[-1,*y,7.1],[-.44,*z,.44],
        lambda i,j,k: j==6 or (0<i<4 and k==1 and not(i==2 and j in (2,4))))
    for h in (.28,.82):
        yield 'drift',block(-w,w,h-w,h+w,-.86,.86)


def roof(a,b,start,end,height):
    for i in range(int((b-a)*2)):
        x = a+i*.5
        for j in range(2*start,2*end):
            yield slope('straw' if (i*11+j)%5 else 'rush',x,x+.5,j*.5,j*.5+.5,height,.32)


def lantern(start,end,h):
    def peak(x,z):
        return h+7.5-.75*abs(x)
    for z in range(start,end,3):
        for r,m in truss():
            yield r,m.apply_translation([0,h,z+1.5])
        for s in (-1,1):
            x = s*8
            yield 'column',block(x-.48,x+.48,0,h,z+1.02,z+1.98)
            for j in range(1,6):
                yield 'gold',block(x-.54,x+.54,h-j*.47,h-j*.47+.16,z+.96,z+2.04)
            yield slope('rafter',*sorted((s*.6,s*10)),z+1.21,z+1.79,lambda x,z:peak(x,z)-.4,.4)
            yield 'strut',rod((s*.6,h+1.1,z+1.5),(s*4,h+4.1,z+1.5),.21)
            yield 'brace',rod((s*7.52,h-3,z+1.5),(s*5,h,z+1.5),.23)
            for i in range(8):
                u = z+i*.375
                yield "screen",block(x-.12,x+.12,12,h,u,u+.14)
        yield 'gold',rod((0,h-1,z+1.5),(0,h-1.6,z+1.5),.38)
    yield "spine",block(-.5,.5,h+7.1,h+7.5,start,end)
    yield from roof(-10,10,start,end,peak)
    yield 'ridge',rod((0,h+7.8,start),(0,h+7.8,end),.28)
    for z in (start,end):
        for i in range(-36,36):
            x = i*.25
            yield 'ochre' if i%4 else 'red',block(x,x+.25,h,peak(x+.125,z),z-.09,z+.09)
        for s in (-1,1):
            yield 'red',rod((0,h+7.5,z),(s*10,h,z),.24)
            yield 'gold',rod((0,h+5,z),(s*5,h+1,z),.14)


def gallery():
    yield from roof(8,22,-32,32,lambda x,z:16-.5*x)
    for j in range(21):
        z = -30+3*j
        yield slope('rafter',8,22,z-.23,z+.23,lambda x,z:15.6-.5*x,.4)
        yield 'post',block(19.7,20.3,0,5.6,z-.31,z+.31)
    # Projecting transverse heads alternate by half a bay between continuous bands.
    for j in range(4):
        y = j*1.4
        yield 'band',block(19,19.7,y,y+.28,-31,31)
        for i in range(20):
            z = -29.25+i*3+j%2*1.5
            yield 'head',block(18.6,20.65,y+.28,y+.64,z-.18,z+.18)
            yield 'gold',block(20.65,20.72,y+.31,y+.61,z-.15,z+.15)
            yield 'plaster',block(19,19.7,y+.64,y+1.4,z-.18,min(z+2.82,31))
    for k in range(3):
        x,y = 9+3.25*k,.65*(k+1)
        for i in range(13):
            yield 'board',block(x+i*.25,x+(i+1)*.25,y-.2,y,-30,30)
        for j in range(-9,10):
            z = j*3
            yield 'joist',block(x,x+3.25,0,y-.2,z-.24,z+.24)
            yield 'red',rod((x+1.6,y,z),(x+1.6,y+.73,z),.23)
            yield 'gold',rod((x+1.6,y+.73,z),(x+1.6,y+.86,z),.83)
            for s in (-1,1):
                yield 'seat',rod((x+1.6+s*1.14,y,z),(x+1.6+s*1.14,y+.44,z),.36)
                for t in (-1,1):
                    yield 'ivory',rod((x+1.6+s*.35,y+.86,z+t*.35),(x+1.6+s*.35,y+.95,z+t*.35),.21)


def members():
    for i in range(7):
        yield 'ishi',block(-27+i*.7,27-i*.7,-4+i*.5,-3.5+i*.5,-37+i*.7,37-i*.7)
    for i in range(-88,88):
        yield 'board',block(i*.25,i*.25+.25,-.5,0,-32,32)
    for a,b,h in [(-32,-11,15),(-11,10,21),(10,31,15)]:
        yield from lantern(a,b,h)
    for s in (-1,1):
        for r,m in gallery():
            yield r,m.apply_scale([s,1,s])
        for i in range(15):
            x = s*(3+i*.4)
            yield 'red',block(x-.12,x+.12,0,15,-31.9,-31.6)
            for j in range(10):
                y = j*1.4
                yield 'gold',block(x-.16,x+.16,y,y+.24,-32,-31.5)
    for j in range(15):
        yield 'tread',block(-4,4,-4,-4+(j+1)*4/15,-38+j*.4,-37.6+j*.4)
