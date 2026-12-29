"""Hida Kinu — imagined gassho silk exchange and demountable hinoki reels, Y up."""
from trimesh.transformations import rotation_matrix
from math import pi, cos, sin
from trimesh.creation import annulus
from .bonsho import rod
from .woolhall import block, cut_stock


CENTRES = [(x,3.5,z) for x in (-27,-17,-6,6,17,27) for z in range(-15,16,6)]


def spiders():
    """One continuous square arbor, two socketed bosses, transverse drifting bars."""
    a = [-.18,-.06,.06,.18]
    b = [-.46,*a,.46]
    stations = [-1.86]
    for z in (-1.3,1.3):
        stations.extend(z+d for d in (-.22,-.06,.06,.22))
    yield 'shaft',cut_stock(a,a,stations+[1.86],lambda i,j,k: not (j==1 and k in (2,6)))
    for z in (-1.3,1.3):
        yield 'boss',cut_stock(b,b,[-.22,-.06,.06,.22],lambda i,j,k: not (
            1<=i<=3 and 1<=j<=3 or j==2 and k==1)).apply_translation([0,0,z])
        yield 'key',block(-.6,.6,-.06,.06,z-.06,z+.06)


def reel():
    for s in (-1,1):
        z = 2.1*s
        yield 'stand',block(-.29,.29,-2.5,-.32,z-.17,z+.17)
        yield 'bearing',annulus(.16,.34,.34).apply_translation([0,0,z])
    yield from spiders()
    for s in (-1,1):
        yield 'journal',rod((0,0,1.86*s),(0,0,2.42*s),.16)
    for i in range(8):
        a = (i+.5)*pi/4
        def point(r,z):
            return (r*cos(a),r*sin(a),z)
        for z in (-1.3,1.3):
            yield 'spoke',rod(point(.49,z),point(1.87,z),.075)
        yield 'batten',rod(point(1.87,-1.55),point(1.87,1.55),.09)
    for j in range(11):
        yield ('madder' if j in (1,8) else 'silk'),annulus(1.96,2,.137,sections=8).apply_transform(rotation_matrix(pi/8,[0,0,1])).apply_translation([0,0,(j-5)*.19])


def machines():
    stock = list(reel())
    for p in CENTRES:
        for role,m in stock:
            yield role,m.copy().apply_translation(p)


def loft(x,w,h):
    for z in range(-18,19,6):
        yield 'tie',block(x-w,x+w,7,7.6,z-.24,z+.24)
        yield 'collar',block(x-w/2,x+w/2,7.6+h/2-.36,7.6+h/2,z-.17,z+.17)
        for s in (-1,1):
            a = x+s*(w-1)
            yield 'post',block(a-.3,a+.3,1,7,z-.3,z+.3)
            yield 'principal',rod((a,7.6,z),(x,7.6+h,z),.27)
            yield 'brace',rod((a,4.9,z),(a-s*2,7,z),.16)
            if z<18:
                for j in range(16):
                    t = z+.4+j*.34
                    yield 'renji',block(a-.09,a+.09,1,7,t,t+.09)
    yield 'ridge',block(x-.38,x+.38,7.6+h,8.3+h,-21,21)
    for s in (-1,1):
        for i in range(1,10):
            a = x+s*(w-1)*i/10
            y = 7.6+h*(1-i/10)
            yield 'purlin',block(a-.1,a+.1,y+.12,y+.3,-21,21)
        for i in range(32):
            for j in range(84):
                m = block(i/32,(i+1)/32,0,.38,j*.5-21,j*.5-20.5)
                u,v,_ = m.vertices.T
                v += 7.9+h*(1-u*w/(w-1))
                u *= w
                if s<0:
                    m.apply_scale([-1,1,1])
                yield ('straw' if (j+3*i)%7 else 'reed'),m.apply_translation([x,0,0])
        z = s*18
        for i in range(1,int(h/3)):
            y = 7.6+i*3
            r = (w-1)*(1-i*3/h)
            yield 'beam',block(x-r,x+r,y-.24,y,z-.3,z+.3)
        for i in range(-2*(w-1)+1,2*(w-1)):
            a = x+i*.5
            for j in range(int(h*(1-abs(i)*.5/(w-1))//3)):
                y = 7.6+j*3
                window = abs(i)%9 in (2,3,4,5)
                yield 'paper' if window else 'board',block(a-.22,a+.22,y,y+2.76,z-.1,z+.1)
                yield 'renji',block(a+.22,a+.28,y,y+2.76,z-.12,z+.12)
        for i in range(-w+2,w-1):
            if abs(i)>1:
                yield 'indigo',block(x+i-.47,x+i+.47,4.4,7,z-.08,z+.08)
                yield 'crest',block(x+i-.12,x+i+.12,5.3,6,z-.1,z+.1)
    for j in range(4*w):
        a = x-w+j*.5
        for z in range(-20,20,2):
            yield 'board',block(a,a+.5,.7,1,z,z+2)


def members():
    yield 'apron',block(-36,36,-1,.7,-25,25)
    for x in (-22,22):
        yield from loft(x,10,14)
    yield from loft(0,12,21)
    yield from machines()
