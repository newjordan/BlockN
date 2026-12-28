"""Hongū river court study. Invented replaceable split-height guide bushes; Y up."""
from .kigumi import block
from .woolhall import cut_stock
from .yoshino import roof
from .garan import slope


def bush():
    a = [-.61,-.48,-.32,.32,.48,.61]
    for top in (False,True):
        ys = [-.5,0,.12] if top else [-1.12,-1,-.5]
        yield 'lip' if top else 'heel',cut_stock(a,ys,a,lambda i,j,k:
            (i,k)!=(2,2) and (j==int(top) or (0<i<4 and 0<k<4)))


def carriage(lift=0):
    if not -.7 <= lift <= .7:
        raise ValueError('outside landing travel')
    yield 'collar',cut_stock([-6,-5.48,-4.52,4.52,5.48,6],[lift-1,lift],
                             [-.8,-.48,.48,.8],lambda i,j,k:not(i%2 and k==1))
    for x in (-5,5):
        yield 'guide',block(x-.3,x+.3,-6,3,-.3,.3)
        yield 'stop',block(x-.49,x+.49,3,3.22,-.49,.49)
        for role,m in bush():
            yield role,m.apply_translation([x,lift,0])


def raft():
    yield from carriage()
    for z in (-2,2):
        yield 'rib',block(-4,4,-1,0,z-.21,z+.21)
    for i in range(-6,7):
        x = i*.6
        yield 'float',block(x-.28,x+.28,-1.78,-1,-2.94,2.94)
        yield 'runner',block(x-.12,x+.12,0,.26,-3,3)
    for j in range(-12,12):
        yield 'board',block(-4,4,.26,.42,j/4,(j+1)/4)
    for x in (-3.8,3.8):
        for j in range(-9,10):
            yield 'spindle',block(x-.075,x+.075,.42,1.62,j*.31-.06,j*.31+.06)
        yield 'rail',block(x-.12,x+.12,1.62,1.8,-2.99,2.99)


def sanctuary(w):
    for x in range(-w+2,w,2):
        for z in (1,5,9):
            yield 'ishi',block(x-.55,x+.55,0,.3,z-.55,z+.55)
            yield 'hashira',block(x-.24,x+.24,.3,6,z-.24,z+.24)
            for j in range(4):
                r = .33+.18*j
                yield 'hijiki',block(x-r,x+r,6+.25*j,6.25+.25*j,z-.24,z+.24)
        yield 'tie',block(x-.18,x+.18,7,7.42,0,10)
        def bearing(u,z):
            return 7.42+.54*(w-abs(u))+.42*(abs(u)/w)**4
        for z in (1,5,9):
            yield 'king',block(x-.14,x+.14,7.42,bearing(x,0)-.4,z-.14,z+.14)
        for a,b in ((x-.16,x),(x,x+.16)):
            yield slope('keta',a,b,-2,12,lambda u,z:bearing(u,z)-.4,.4)
    for z in (1,5,9):
        for j in range(-w+2,w-2):
            if z!=9 and abs(j+.5)<2:
                continue
            yield 'paper',block(j,j+1,0,6,z-.05,z+.05)
            for k in range(4):
                u = j+k/4
                yield 'renji',block(u,u+.04,0,6,z-.09,z+.09)
    for s in (-1,1):
        x = s*(w-2)
        for j in range(32):
            yield 'panel',block(x-.1,x+.1,0,6,1+j/4,1.25+j/4)
    for j in range(4):
        yield 'altar',block(-2+j*.2,2-j*.2,j*.24,j*.24+.24,6+j*.2,8.6-j*.2)
    for role,m in roof(w,14,7.6,0):
        yield role,m.apply_translation([0,0,-2])
    for z in (0,2,4,6,8,10):
        h = 7.99+.54*w
        yield 'katsuogi',block(-1.3,1.3,h,h+.38,z-.19,z+.19)


def members():
    for i in range(10):
        for role,m in raft():
            yield role,m.apply_translation([0,0,-3-6*i])
    for i in range(3):
        y,z = .42+5*i,24*i
        yield 'bank',block(-42,42,-6,y-.42,z,z+24)
        for x in range(-41,42,2):
            yield 'sill',block(x-.22,x+.22,y-.42,y-.16,z,z+24)
        for j in range(96):
            yield 'board',block(-42,42,y-.16,y,z+j/4,z+(j+1)/4)
        for x in (-32,-11,11,32):
            for role,m in sanctuary(6+2*i):
                yield role,m.apply_translation([x,y,z+6])
        if i<2:
            for j in range(30):
                yield 'tread',block(-3,3,y,y+(j+1)/6,z+12+j*.4,z+12+(j+1)*.4)
