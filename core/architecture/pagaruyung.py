"""Pagaruyung-inspired audience mountain; three nested gonjong, Y up, metres."""
import numpy as np
from .istano import house, panel
from .kigumi import block, solid, _U, _V, _W
from .woolhall import cut_stock
from .bonsho import rod


def taper(m):
    # One inclined plane through both cheeks and the captured saddle rib.
    face = m.vertices[:,1] == .49
    m.vertices[face,1] += .08*m.vertices[face,0]
    return m


def bent(b):
    """Continuous rib; all stations bored before the transverse tusks go in."""
    stations = range(-b,b+1,4)
    ys = [0,.27,.49,.8]
    zs = [-b-2]+[p+d for p in stations for d in (-.13,.13)]+[b+2]
    yield 'rib',taper(cut_stock([-.24,.24],ys,zs,lambda i,j,k: j!=1 or k%2==0))
    for p in stations:
        fork = cut_stock([-.5,-.24,.24,.5],[-8]+ys,[-.5,-.13,.13,.5],
                         lambda i,j,k: j==0 or (i!=1 and (j,k)!=(2,1)))
        yield 'fork',taper(fork).apply_translation([0,0,p])
        yield 'tusk',taper(block(-.86,.86,.27,.49,-.13,.13)).apply_translation([0,0,p])


def crown(a,b,h):
    width,depth = a+2,b+2
    def height(x,z):
        return h+(7+14*(x/width)**8)*(1-abs(z)/depth)**1.65

    # Leave a rectangular lantern well for the next storey, not a buried roof.
    for i in range(-4*width,4*width):
        x = (i+_U)/4
        well = b>4 and abs(i+.5)<4*(a-16+.5)
        if not well:
            y = height(x,0)
            yield 'crest',solid(np.column_stack((x,y+.16+.28*_V,.42*_W-.21)))
            yield 'spine',solid(np.column_stack((x,y-.48+.28*_V,.42*_W-.21)))
        for j in range(-2*depth,2*depth):
            if well and abs(j+.5)<2*(b-4+.5):
                continue
            z = (j+_W)/2
            y = height(x,z)
            yield ('ijuk','fibre','ijuk','slate')[i%4],solid(np.column_stack((x,y+.16*_V,z)))
            if i%4==0 or i==4*width-1:
                yield 'rafter',solid(np.column_stack((x,y-.2+.2*_V,z)))
            if i in (-4*width,4*width-1):
                yield 'braid',solid(np.column_stack((x,y-.43+.23*_V,z)))
    for s in (-1,1):
        r = .21-.19*_V
        yield 'horn',solid(np.column_stack((s*(width+1.4*_V)+r*(2*_U-1),
                                            h+21.44+3*_V,r*(2*_W-1))))
        for j in range(-2*b,2*b):
            z = (j+_W)/2
            yield 'fan',solid(np.column_stack((s*a+.18*(_U-.5),h-.2+(height(a,z)-h)*_V,z)))
    for x in range(-a,a+1,4):
        if b==4 or abs(x)>a-16:
            top = height(x,0)-.48
            yield 'king',block(x-.23,x+.23,h-.2,top,-.2,.2)
            for s in (-1,1):
                yield 'strut',rod((x,h-.2,s*b*.65),(x,top-1,0),.17)


def storey(a,b,floor):
    h = floor+9
    for x in range(-a,a+1,4):
        for role,m in bent(b):
            yield role,m.apply_translation([x,h-1,0])
        if floor==5:
            for z in range(-b,b+1,4):
                yield 'ishi',block(x-.86,x+.86,0,.5,z-.86,z+.86)
                yield 'stilt',block(x-.48,x+.48,.5,4.45,z-.48,z+.48)
                for j in range(7):
                    y = 1+j*.46
                    yield 'gilt' if j%2 else 'lacquer',block(x-.54,x+.54,y,y+.14,z-.54,z+.54)
    for z in range(-b,b+1):
        yield 'joist',block(-a-.5,a+.5,floor-(.55 if floor==5 else 1.2),floor-.2,z-.17,z+.17)
    for i in range(-4*a-2,4*a+2):
        yield 'board',block(i/4,(i+1)/4,floor-.2,floor,-b-.5,b+.5)
    for s in (-1,1):
        for x in range(-a+2,a,4):
            if (floor,s,x)!=(5,-1,0):
                yield from panel(x,s*b,floor,h-1,s)
        for z in range(-b+2,b,4):
            for role,m in panel(z,-s*a,floor,h-.2,-s):
                m.vertices = m.vertices @ np.array([[0,0,1],[0,1,0],[-1,0,0]])
                yield role,m
        yield 'plate',block(-a-.5,a+.5,h-.2,h,s*b-.26,s*b+.26)
    yield from crown(a,b,h)


def members():
    yield 'court',block(-62,62,-.6,0,-43,22)
    for k in range(3):
        yield from storey(46-16*k,12-4*k,5+10*k)
    for j in range(25):
        z = -22.5+.4*j
        yield 'tread',block(-1.5,1.5,.2*j,.2*(j+1),z,z+.4)
        for s in (-1,1):
            yield 'rail',block(s*1.5-.09,s*1.5+.09,0,.2*j+1.25,z,z+.4)
    for s in (-1,1):
        yield 'gilt',rod((s*1.5,1.25,-22.5),(s*1.5,6.25,-12.5),.13)
        for d in (23,41):
            for role,m in house(True):
                yield role,m.apply_translation([s*d,0,-31])
