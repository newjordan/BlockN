"""Dabali: imagined octagonal Newar chariot crossing beside the five-roof shrine."""
from math import pi, tan
from trimesh.transformations import rotation_matrix
from .garan import place
from .nyatapola import members as shrine
from .bhaktapur_rath import rath
from .kigumi import block
from .woolhall import cut_stock


K = tan(pi/8)


def shore(w=.1):
    """Opposite blind sockets capture both plumb ends of a flared sal tundal."""
    if not .06 <= w <= .15:
        raise ValueError('pin radius')
    z = [-.29,-w,w,.29]
    y = [-.7,-.35-w,-.35+w,0]
    for top in (False,True):
        seat = cut_stock([-.62,-.28,.28,.62],[-1,*y],[-.55,*z,.55],
                         lambda i,j,k:not(i==1 and j and 1<=k<=3 or j==2 and k==2))
        pin = block(-.82,.82,y[1],y[2],-w,w)
        for role,m in [('capital' if top else 'shoe',seat),('bolt',pin)]:
            if top:
                m.apply_transform(rotation_matrix(pi,[1,0,0])).apply_translation([0,5,-3])
            yield role,m
    ys = y+[.4,1,2,3,4,4.6]+[5-t for t in reversed(y)]
    shaft = cut_stock([-.46,-.28,.28,.46],ys,[-.43,*z,.43],
                      lambda i,j,k:3<=j<=9 or i==1 and 1<=k<=3 and not(j in (1,11) and k==2))
    x,h,d = shaft.vertices.T
    x[abs(x)>.4] *= (1-.32*(1-abs(h[abs(x)>.4]-2.5)/2.5))
    d -= .6*h.clip(0,5)
    yield 'tundal',shaft
    for i in range(20):
        a = i*.25
        m = block(-.3,.3,a,a+.25,-.59,-.43)
        x,h,d = m.vertices.T
        x *= 1+(-1)**i*3*(h-a-.125)
        d -= .6*h
        yield 'gold' if i%4==1 else 'petal',m


def canopy(radius,bore,h,rise):
    # Eight sectors, common hip nodes; the lower ring stays open to the lantern.
    for i in range(32):
        for j in range(-1,16):
            m = block(i+.3,i+.7,0,.32,0,16) if j<0 else block(i,i+1,.32,.49,j,j+1)
            x,y,z = m.vertices.T
            t = z/16
            r = radius+(bore-radius)*t
            x[:] = (x/16-1)*K*r
            y += h+rise*t*(.6+.4*t)
            z[:] = -r
            yield ('rib' if j<0 else 'gold' if j==0 else 'tile' if i%4 else 'red'),m


def sector(portal=False):
    for x in (-4,0,4):
        if not (portal and x==0):
            yield 'pier',block(x-.55,x+.55,0,10,-12.55,-11.45)
            for i in range(6):
                yield 'gold',block(x-.6,x+.6,8+i*.3,8.1+i*.3,-12.6,-11.4)
        for role,m in shore():
            yield role,m.apply_translation([x,12,-12])
        yield 'upper',block(x-.42,x+.42,12.45,17.6,-11.55,-10.71)
        yield 'cross',block(x-.35,x+.35,17.6,18,-14.45,-9)
        yield "heel",block(x-.35,x+.35,11.6,12,-11.45,-10.71)
    for r,h in [(11.13,12),(15,18),(9,22),(9,26)]:
        m = block(-K,K,h,h+.45,-r-.4,-r+.4)
        m.vertices[:,0] *= -m.vertices[:,2]
        yield 'ring',m
    yield 'header',block(-4.6,4.6,10,11,-12.55,-11.45)
    for x in (-3,0,3):
        yield 'outrigger',block(x-.24,x+.24,26.45,26.85,-12,-8.6)
    # Upper eave rail bears on the cantilever ends.
    rail = block(-K,K,26.85,27.25,-12,-11.6)
    rail.vertices[:,0] *= -rail.vertices[:,2]
    yield 'rail',rail
    for x in range(-3,4):
        yield 'lantern',block(x-.18,x+.18,22.45,26,-9.2,-8.8)
        if x<3:
            for i in range(8):
                u = x+.18+i*.08
                yield 'grille',block(u,u+.04,22.45,26,-9.08,-8.92)
    yield from canopy(16,9,18.45,3.55)
    yield from canopy(12,.4,27.25,7)


def members():
    yield 'court',block(-30,30,-.6,0,-27,81)
    for role,m in place(shrine(),0,53):
        if role!='approach':
            yield role,m
    for i in range(8):
        turn = rotation_matrix(i*pi/4,[0,1,0])
        for role,m in sector(i%2==0):
            yield role,m.apply_transform(turn)
    for j,w in enumerate((.7,1,.8,.57,.4,.26,.12)):
        yield 'gold',block(-w,w,34.25+j*.55,34.8+j*.55,-w,w)
    for x,z,k in [(0,0,1),(-21,-14,.82),(21,-14,.82)]:
        yield from place(rath(),x,z,scale=k)
