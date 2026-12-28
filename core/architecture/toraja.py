"""Toraja-inspired ceremonial court. Tongkonan face smaller alang across the yard."""
from math import pi
from trimesh.transformations import rotation_matrix
from .kigumi import block
from .woolhall import cut_stock, brace


X = (-4,0,4)
Z = (-8,-4,0,4,8)


def beam(stations, upper):
    """Opposed half-depth seats and square through-bores in remaining webs."""
    cuts = [s+d for s in stations for d in (-.3,-.09,.09,.3)]
    return cut_stock([stations[0]-1,*cuts,stations[-1]+1],[3,3.3,3.6],[-.3,-.09,.09,.3],
                     lambda i,j,k: i%4==0 or (j==upper and not (i%4==2 and k==1)))


def crib():
    for z in Z:
        yield 'cross',beam(X,False).apply_translation((0,0,z))
    for x in X:
        rail = beam(Z,True).apply_transform(rotation_matrix(-pi/2,[0,1,0]))
        yield 'long',rail.apply_translation((x,0,0))
        for z in Z:
            yield 'lock',block(x-.09,x+.09,3,3.6,z-.09,z+.09)
            yield 'pile',block(x-.4,x+.4,.4,3,z-.4,z+.4)
            yield 'ishi',block(x-.62,x+.62,0,.4,z-.62,z+.62)


def height(x,z):
    return 14-abs(x)+(9-.7*abs(x))*(z/14)**4


def saddle(a,b,c,d,e,f):
    m = block(a,b,c,d,e,f)
    x,y,z = m.vertices.T
    y += height(x,z)
    return m


def canopy():
    for j in range(56):
        z = j*.5-14
        yield 'ridge',saddle(-.18,.18,.08,.52,z,z+.5)
        for sign in (-1,1):
            for i in range(30):
                x = sign*(i+.5)*.2
                yield ('reed' if (i+j)%3 else 'straw'),saddle(x-.1,x+.1,0,.16,z,z+.5)
            for i in range(6):
                x = sign*(i+.9)
                yield 'purlin',saddle(x-.08,x+.08,-.42,-.24,z,z+.5)
            x = sign*6
            yield 'nuki',saddle(x-.08,x+.08,-.36,.16,z,z+.5)
    for j in range(-13,14):
        for a,b in ((-6,0),(0,6)):
            yield 'rafter',saddle(a,b,-.24,0,j-.07,j+.07)
    for j in range(-14,14):
        yield 'spine',saddle(-.25,.25,-.8,-.24,j,j+1)
    for z in (-12,12):
        yield 'ishi',block(-.7,.7,0,.4,z-.7,z+.7)
        yield 'mast',block(-.33,.33,.4,height(.25,z)-.8,z-.33,z+.33)
        for i in range(13):
            for s in (-1,1):
                yield 'horn',brace(0,4+.59*i,z,.95*s,.46)


def house(roof=canopy):
    yield from crib()
    for i in range(40):
        yield 'board',block(-5,5,3.6,3.8,-9+.45*i,-8.55+.45*i)
    for z in Z:
        for x in (-4,4):
            yield 'post',block(x-.2,x+.2,3.8,height(x,z)-.42,z-.2,z+.2)
            yield 'brace',brace(x,7,z,-x,5)
        yield 'tie',block(-4,4,7.7,8,z-.16,z+.16)
        yield 'king',block(-.2,.2,8,height(.25,z)-.8,z-.2,z+.2)
    for s in (-1,1):
        for j in range(64):
            z = j*.25-8
            if j%16 not in range(6,10):
                yield 'wall',block(s*4-.07,s*4+.07,3.8,height(4,z)-.42,z,z+.25)
            else:
                for a,b in ((3.8,5),(6.6,height(4,z)-.42)):
                    yield 'wall',block(s*4-.07,s*4+.07,a,b,z,z+.25)
        for i in range(-16,16):
            x = i*.25
            bottom = 6.2 if s==-1 and -4<=i<4 else 3.8
            yield 'panel',block(x,x+.25,bottom,height(x+.125,8)-.42,s*8-.08,s*8+.08)
        # Relief diamonds on the end screens, with contrasting central bosses.
        for j in range(7):
            y = 6.3+j*.95
            for i in range(-4,5):
                x = i*.84
                if y+1.4>height(abs(x)+.4,8):
                    continue
                for side in (-1,1):
                    yield 'lacquer',brace(x,y,s*8.2,.38*side,.44)
                    yield 'ochre',brace(x+.38*side,y+.44,s*8.2,-.38*side,.44)
                yield 'horn',block(x-.11,x+.11,y+.33,y+.55,s*8.2-.1,s*8.2+.1)
    for j in range(19):
        z = -9-.27*(19-j)
        yield 'tread',block(1,3,.2*j,.2*j+.2,z,z+.27)
    for x in (1.2,2.8):
        m = brace(0,0,0,5.13,3.8).apply_transform(rotation_matrix(-pi/2,[0,1,0]))
        yield 'stringer',m.apply_translation((x,-.2,-14.13))
    yield from roof()


def members():
    stock = list(house())
    for x in (-17,0,17):
        for scale,z in ((1 if x else 1.24,21),(-.64,-14)):
            for role,m in stock:
                piece = m.copy().apply_scale(abs(scale))
                if scale<0:
                    piece.apply_transform(rotation_matrix(pi,[0,1,0]))
                yield role,piece.apply_translation((x,0,z))
