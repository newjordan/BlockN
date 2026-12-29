"""Hakodate Fune — imagined ceremonial slipway, Y up in metres."""
from math import atan
from trimesh.transformations import rotation_matrix
from .garan import place
from .nagahama import roof, SIGNS
from .woolhall import block, cut_stock

GRADE = rotation_matrix(atan(.1),[1,0,0])
GRADE[1,3] = 7


def cradle(p=.12):
    """Two flush square keys register the bolster on a pair of notched skids."""
    zs = [-2,-.5,-p,p,.5,2]
    for s in SIGNS:
        x = 2*s
        yield 'skid',cut_stock([x-.5,x-p,x+p,x+.5],[0,.75,1],zs,
                              lambda i,j,k: k in (0,4) or j==0 and (i,k)!=(1,2))
        yield 'key',block(x-p,x+p,0,1.5,-p,p)
    xs = [-3,-2.5,-2-p,-2+p,-1.5,1.5,2-p,2+p,2.5,3]
    yield 'bolster',cut_stock(xs,[.5,.75,1.5],zs[1:-1],lambda i,j,k:
                             i in (0,4,8) or j==1 and not (i in (2,6) and k==1))


def hull():
    # Flat run over the cradle; flared topsides and rising sheer at the stems.
    def plank(a,b,c,d,e,f):
        m = block(a,b,c,d,e,f)
        x,y,z = m.vertices.T
        end = ((abs(z)-20).clip(min=0)/8)**2
        x *= (1+.17*(y-1.85).clip(min=0))*(1-.94*end)
        y += 3*end
        return m
    for i in range(-28,28):
        yield 'sole',plank(-3.25,3.25,1.5,1.85,i,i+1)
        for s in SIGNS:
            for j in range(16):
                y = 1.85+j*.3
                role = 'gold' if j in (11,15) else 'red' if j>11 else 'lacquer'
                yield role,plank(s*3.13-.12,s*3.13+.12,y,y+.3,i,i+1)
                yield 'rib',plank(s*2.89-.12,s*2.89+.12,y,y+.3,i+.4,i+.6)
        yield 'thwart',plank(-2.77,2.77,5.3,5.55,i+.4,i+.6)
        for k in range(5):
            yield 'board',plank(-2.77,2.77,5.55,5.74,i+k/5,i+(k+1)/5)
    for s in SIGNS:
        z = s*28
        yield 'stem',block(-.36,.36,4.5,11,z-.18,z+.18)
    for z in range(-9,10,3):
        for s in SIGNS:
            x = s*3
            yield 'red',block(x-.19,x+.19,5.74,10,z-.19,z+.19)
            if z!=9:
                yield 'paper',block(x-.07,x+.07,6.3,9.6,z+.19,z+2.81)
                for i in range(1,10):
                    a = z+i*.3
                    yield 'renji',block(x-.1,x+.1,6.3,9.6,a-.03,a+.03)
        yield 'nuki',block(-4,4,10,10.4,z-.21,z+.21)
    yield from roof(4,11,10.4,3,12,88)
    for z in (-15,14):
        yield 'mast',block(-.29,.29,5.74,23,z-.29,z+.29)
        yield 'gold',block(-.4,.4,23,23.7,z-.4,z+.4)
        for j in range(32):
            y = 15+j*.24
            yield 'red' if 9<j<22 else 'paper',block(-.05,.05,y,y+.24,z+.29,z+4)


def action():
    for z in range(-18,19,4):
        yield from place(cradle(),0,z)
    yield from hull()


def stand():
    for z in range(-54,54,4):
        for j in range(16):
            x,h = 10+j,4+j*.8
            yield 'sill',block(x-.34,x+.34,-4,h,z-.34,z+.34)
            yield 'nuki',block(x-.28,x+.28,h-.52,h,z,z+4)
            for k in range(4):
                a = x-.5+k/4
                yield 'board',block(a,a+.25,h,h+.18,z,z+4)
            yield 'seat',block(x,x+.38,h+.18,h+.58,z+.14,z+3.86)
            for k in range(5):
                a = z+.22+k*.72
                yield 'indigo' if (k+j)%3 else 'red',block(x,x+.38,h+.58,h+.66,a,a+.62)
        for x in (9,26):
            yield 'red',block(x-.35,x+.35,-4,23,z-.35,z+.35)
            for k in range(3):
                w = .5+k*.34
                yield 'gold' if k==1 else 'nuki',block(x-w,x+w,23+.3*k,23.3+.3*k,z-.4,z+.4)
            yield 'lamp',block(x-.4,x+.4,20,22,z+1.5,z+2.5)
            yield 'renji',block(x-.07,x+.07,22,24,z+1.93,z+2.07)
        yield 'tie',block(7,28,23.9,24.5,z-.26,z+.26)
    for j in range(16):
        x,h = 10+j,4+j*.8
        yield "sill",block(x-.34,x+.34,-4,h,53.66,54.34)
        for k in range(4):
            a = x-.5+k/4
            yield "tread",block(a,a+.25,-4,h+.18+.2*k,54,56)
    for x in (9,26):
        yield 'sill',block(x-.38,x+.38,23.9,24.5,-56,56)
    yield from place(roof(11,57,24.5,6,20,200),17.5,0)


def members():
    yield 'sea',block(-36,36,-5,-2,-68,68)
    yield from stand()
    yield from place(stand(),0,0,2)
    for s in SIGNS:
        x = 2*s
        yield 'way',block(x-.66,x+.66,-.64,0,-62,62).apply_transform(GRADE)
    for z in range(-60,61,3):
        yield 'sleeper',block(-4,4,-1.3,-.64,z-.44,z+.44).apply_transform(GRADE)
        for s in SIGNS:
            m = block(2*s-.44,2*s+.44,-2,-1.3,z-.4,z+.4).apply_transform(GRADE)
            m.vertices[m.vertices[:,1]<7-.1*z-1.6,1] = -4
            yield 'pile',m
    for role,m in place(action(),0,-32):
        yield role,m.apply_transform(GRADE)
