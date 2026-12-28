"""Imagined Sendai Tanabata courts. Metres, Y up; indexed arms, not wind-rated."""
from math import pi, sin, cos
from .akita import rod
from .garan import place
from .kigumi import block
from .woolhall import cut_stock


def spar(stop):
    """Half-metre indexing. Withdraw both headed keys before moving the slide."""
    if stop not in (0,1,2):
        raise ValueError('unlocked position')
    xs = [5,6.9,7.1,7.9,8.1,9]
    ys = [-.45,-.25,-.09,.09,.25,.45]
    yield 'case',cut_stock(xs,ys,[-.45,-.25,.25,.45],lambda i,j,k:
                           not (k==1 and 1<=j<=3 or j==2 and i%2==1))
    holes = [6+i*.5+d for i in range(5) for d in (-.1,.1)]
    slide = cut_stock([5,*holes,13],ys[1:-1],[-.25,.25],lambda i,j,k:not(j==1 and i%2))
    yield 'slide',slide.apply_translation([stop*.5,0,0])
    for x,s in ((7,-1),(8,1)):
        key = cut_stock([-.17,-.1,.1,.17],[-.15,-.09,.09,.15],[-.58,.45,.57],
                        lambda i,j,k:k==1 or i==j==1)
        yield 'key',key.apply_scale([1,1,s]).apply_translation([x,0,0])


def tassel(x,y,color):
    yield 'cord',rod((x,y,0),(x,y-.9,0),.05)
    for i in range(12):
        a = i*pi/6
        yield 'gold',rod((x,y-.9,0),(x+.71*cos(a),y-1.58,.71*sin(a)),.13)
        for j in range(12):
            m = block(-.15,.15,j,j+1,-.022,.022)
            for p in m.vertices:
                u,t,v = p
                b = a+.075*t
                p[:] = x+(.71+v)*cos(b)-u*sin(b)+.22*sin(.55*t),y-1.58-.39*t,(.71+v)*sin(b)+u*cos(b)
            yield 'paper' if i%3==0 else color,m


def face(y,r,stop,color):
    for role,m in spar(stop):
        yield role,m.apply_translation([0,y+6,0])
    yield from tassel(12.7+.5*stop,y+6,color)
    for z in (-4,-2,0,2):
        yield 'post',block(3.77,4.23,y,y+7.5,z-.23,z+.23)
        yield 'capital',block(3.42,4.58,y+7.5,y+7.85,z-.42,z+.42)
        yield 'arm',block(3.8,r-.3,y+7.85,y+8.15,z-.14,z+.14)
    yield 'nuki',block(4.23,5,y+5.55,y+6.45,-4.23,4.23)
    yield 'brace',rod((4.23,y+2,0),(7,y+5.55,0),.18)
    for j in range(-14,15):
        z = j*.4
        yield 'rail',block(5.5,5.62,y,y+1.28,z-.055,z+.055)
    yield 'nuki',block(5.42,5.7,y+1.28,y+1.45,-5.7,5.7)
    # Trapezoidal shingle courses share the diagonal hip and turn up at corners.
    for i in range(9):
        for j in range(-18,18):
            m = block(i,i+1,0,.16,j,j+1)
            for p in m.vertices:
                t,h,u = p
                x = 3+(r-3)*t/9
                p[:] = x,y+8.15+h+1.48*(1-t/9)**2+.82*(u/18)**6*(t/9)**2,x*u/18
            yield 'gold' if i==8 else 'kawara',m


def tower(n):
    for level in range(n):
        y = 10*level
        for j in range(-30,30):
            yield 'board',block(-6,6,y-.28,y,j/5,(j+1)/5)
        for side in range(4):
            if level:
                yield from place([("girder",block(3.65,4.35,y-.64,y-.28,-4.35,3.65)),
                                  ("stool",block(3.77,4.23,y-1.85,y-.64,-.23,.23))],0,0,side)
            yield from place(face(y,10-.42*level,level%3,('red','aqua','violet')[(level+side)%3]),0,0,side)
    h = 10*n
    yield 'shinbashira',block(-.4,.4,-1,h+8,-.4,.4)
    yield 'cap',block(-3,3,h-.37,h,-3,3)
    for i in range(8):
        a = i*pi/4
        yield 'gold',rod((0,h+5,0),(3*cos(a),h+5+3*sin(a),0),.22)


def members():
    for i in range(-3,4):
        x,z = 32*max(-2,min(2,i)),32*max(0,abs(i)-2)
        yield from place(tower(6-abs(i)),x,z)
        for a in range(-4,5,2):
            for b in range(-4,5,2):
                yield 'ishi',block(x+a-.6,x+a+.6,-1,-.28,z+b-.6,z+b+.6)
        if i in range(-2,2) or abs(i)==3:
            for j in range(100):
                d = 6+j*.2
                yield from place([('board',block(d,d+.2,-.28,0,-2,2))],x,0,int(abs(i)==3))
            for s in (-1,1):
                yield from place([('girder',block(4,28,-.8,-.28,s*1.6-.18,s*1.6+.18))],x,0,int(abs(i)==3))
