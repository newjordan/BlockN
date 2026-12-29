"""Alpabzug over an imagined Emmental gorge. Metres, Y up."""
from .kigumi import block
from .woolhall import cut_stock
from .garan import slope
from .hakama_shoro import rod


def scarf(w=.18):
    """Stepped oak lap; two transverse keys driven from opposite faces."""
    if not .12 <= w <= .24:
        raise ValueError('key half width')
    xs = [-4,-1.6,-.8-w,-.8+w,0,.8-w,.8+w,1.6,4]
    ys = [-.8,-.4,-.16,.16,.4,.8]
    def taper(m):
        x,_,z = m.vertices.T
        for c in (-.8,.8):
            mask = abs(x-c)<.3
            x[mask] += (x[mask]-c)*c*z[mask]*.3
        return m
    for left in (True,False):
        def retain(i,j,k):
            if i in (2,5) and 1<=j<=3:
                return False
            return left == (j < (5,2,2,2,3,3,3,0)[i])
        yield 'heel' if left else 'toe',taper(cut_stock(xs,ys,[-.55,.55],retain))
    for c in (-.8,.8):
        yield 'key',taper(block(c-w,c+w,-.4,.4,-.85,.85))


def rise(x):
    return -1.8-x*x/128


def rib(z):
    for a in range(-48,48,8):
        for r,m in scarf():
            m.apply_translation([a+4,0,z])
            m.vertices[:,1] += rise(a)+(m.vertices[:,0]-a)*(rise(a+8)-rise(a))/8
            yield r,m


def cow(x,z,i):
    hide = 'umber' if i%3 else 'cream'
    yield hide,block(x-1,x+.85,6.58,7.38,z-.41,z+.41)
    yield 'cream',block(x+.83,x+1.38,7,7.59,z-.3,z+.3)
    yield 'red',block(x+.7,x+.82,6.54,7.42,z-.44,z+.44)
    yield 'bell',block(x+.62,x+.9,6.29,6.54,z-.17,z+.17)
    for s in (-1,1):
        yield 'cream',rod((x+1,7.48,z+s*.22),(x+1,7.82,z+s*.56),.055)
        for d in (-1,1):
            yield hide,rod((x+d*.68,6.6,z+s*.28),(x+d*.68+s*.14,6,z+s*.28),.092)
        for j in range(5):
            yield 'red' if j%2 else 'bell',rod((x+.98,7.59,z),(x+.98,8-j*.05,z+s*j*.095),.065)


def roof(x,z):
    return 16-.69*abs(z)


def members():
    yield 'river',block(-60,60,-29,-28,-22,22)
    for s in (-1,1):
        for j in range(14):
            x = s*(50.4+max(0,j-5)*.22)
            for k in range(-5,5):
                yield 'ishi',block(x-2,x+2,-28+j*2,-26+j*2 if j<13 else -.86,k*3,k*3+3)
        yield "ishi",block(*sorted((s*46,s*50)),-28,-20.6,-6,6)
    for z in (-4.5,-1.5,1.5,4.5):
        yield from rib(z)
        for x in range(-48,48,8):
            yield "girder",block(x,x+8,-1,-.86,z-.42,z+.42)
        for x in range(-48,49,8):
            if x != 0:
                yield 'spandrel',block(x-.32,x+.32,rise(x)+.8,-1,z-.34,z+.34)
            if abs(x)>=16:
                u = x-(8 if x>0 else -8)
                yield 'strut',rod((x,rise(x)+.8,z),(u,-.86,z),.22)
    for h in (0,6):
        for x in range(-52,52,4):
            for j in range(-16,16):
                yield 'board',block(x,x+4,h-.2,h,j*.34,j*.34+.34)
            for z in range(-5,6):
                yield 'stringer',block(x,x+4,h-.48,h-.2,z-.15,z+.15)
    for x in range(-52,53,4):
        for h in (0,6):
            yield 'tie',block(x-.31,x+.31,h-.86,h-.48,-5.6,5.6)
        yield 'tie',block(x-.25,x+.25,11,11.47,-5.8,5.8)
        yield 'king',block(x-.2,x+.2,11.47,15.6,-.2,.2)
        for s in (-1,1):
            z = s*5
            for h in (0,6):
                yield 'post',block(x-.26,x+.26,h,5.14 if not h else 11,z-.26,z+.26)
                if x<52:
                    yield 'brace',rod((x+.25,h+.3,z),(x+3.75,h+4.9,z),.15)
                    for j in range(4):
                        yield 'red',block(x,x+4,h+.24+j*.37,h+.38+j*.37,z-.39,z-.26)
                    for j in range(12):
                        u = x+j/3
                        yield 'tread',block(u,u+.16,h,h+1.55,z+.26,z+.36)
            yield slope('rafter',x-.21,x+.21,*sorted((0,s*7)),lambda x,z:roof(x,z)-.4,.4)
            yield 'strut',rod((x,11.47,0),(x,13.46,s*3),.15)
            if x%8==0:
                yield 'red',block(x-.84,x+.84,8,10,z+s*.6-.05,z+s*.6+.05)
                for w,h in ((.6,.16),(.16,.6)):
                    yield 'cream',block(x-w,x+w,9-h,9+h,z+s*.68-.03,z+s*.68+.03)
    for i in range(-108,108):
        for j in range(-28,28):
            yield slope('slate' if (i+j*7)%5 else 'silver',i*.5,i*.5+.5,j*.25,j*.25+.25,roof,.2)
    for i in range(24):
        for s in (-1,1):
            yield from cow(-47+i*4+s*.6,s*1.6,i+s)
