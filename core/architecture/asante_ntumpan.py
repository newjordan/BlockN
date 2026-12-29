"""Imagined Asante drum academy: four high thatched teaching houses, metres Y up."""
from math import pi, cos, sin
import trimesh
from .garan import slope, place
from .kigumi import block
from .woolhall import cut_stock


STATIONS = range(-24,25,6)


def veranda(p=.09):
    """Stagger the two peg bores across the grain of each fork and plate."""
    if not .06 <= p <= .12:
        raise ValueError('peg radius')
    levels = [9,9.4-p,9.4+p,10-p,10+p,10.4]
    def cuts(x):
        return [x-.6,x-.28-p,x-.28+p,x+.28-p,x+.28+p,x+.6]
    xs = [-25]+[u for x in STATIONS for u in cuts(x)]+[25]
    yield 'plate',cut_stock(xs,levels,[-.26,.26],lambda i,j,k:(i%6,j) not in ((2,1),(4,3)))
    for x in STATIONS:
        yield 'fork',cut_stock(cuts(x),[.4]+levels,[-.6,-.26,.26,.6],lambda i,j,k:
                               j==0 or (k!=1 and (i,j) not in ((1,2),(3,4))))
        for u,y in ((x-.28,9.4),(x+.28,10)):
            yield 'peg',block(u-p,u+p,y-p,y+p,-.75,.75)


def screen(x,z):
    """Six columns of open lozenges; alternating relief on the two faces."""
    yield 'clay',block(x,x+4.8,0,1.8,z-.24,z+.24)
    yield 'lime',block(x,x+4.8,1.8,2,z-.26,z+.26)
    for j in range(5):
        y = 2+j*1.4
        yield 'rail',block(x,x+4.8,y,y+.15,z-.18,z+.18)
        for i in range(12):
            a = x+i*.4
            for s in (-1,1):
                m = block(a,a+.4,y+.15,y+.3,z-.14,z+.14)
                t = (m.vertices[:,0]-a)/.4
                m.vertices[:,1] += .55*(1+s*(2*t-1)*(-1)**i)
                yield ('lime' if (i+j)%2 else 'gold'),m


def drum(x,y,z,h):
    """Carved hollow goblet, hide and twelve projecting tuning pegs."""
    profile = [(.28,0),(.15,.39),(.31,.7),(.29,1),(.24,1),(.26,.7),(.1,.39),(.23,0),(.28,0)]
    for role,points in [('shell',profile),('hide',[(0,1),(.3,1),(.3,1.03),(0,1.03)])]:
        m = trimesh.creation.revolve(points,sections=24).apply_scale(h)
        yield role,m.apply_transform([[1,0,0,x],[0,0,1,y],[0,-1,0,z],[0,0,0,1]])
    for i in range(12):
        t = i*pi/6
        m = block(.3,.39,.78,.82,-.025,.025).apply_scale(h)
        yield 'gold',m.apply_transform([[cos(t),0,-sin(t),x],[0,1,0,y],[sin(t),0,cos(t),z],[0,0,0,1]])


def house():
    for s in (-1,1):
        yield from place(veranda(),0,6*s)
        for x in STATIONS:
            yield 'pad',block(x-.8,x+.8,0,.4,s*6-.8,s*6+.8)
        for x in STATIONS[:-1]:
            if s>0 or abs(x+3)>10:
                yield from screen(x+.6,s*6)
        for i in range(100):
            a = -25+i*.5
            for j in range(16):
                yield slope(('straw','reed','honey')[(i*7+j//4)%3],a,a+.5,
                            *sorted((s*j*.5,s*(j+1)*.5)),lambda x,z:22-1.75*abs(z),.48)
        # Continuous eave runner supports the intermediate common rafters.
        for x in STATIONS[:-1]:
            yield 'runner',block(x+.25,x+5.75,10.4,11,*sorted((s*5.65,s*6)))
        for x in range(-24,25):
            yield slope('rafter',x-.14,x+.14,*sorted((0,s*8)),lambda x,z:21.5-1.75*abs(z),.5)
        for j in range(7):
            yield 'bench',block(-22+j*6, -16+j*6,.45,.7,s*3.8-.2,s*3.8+.2)
            for a in (-21,-17):
                yield 'leg',block(a+j*6,a+j*6+.3,0,.45,s*3.8-.2,s*3.8+.2)
        for i in range(16):
            yield from drum(-21+2.8*i,0,s*2,1.45+.25*(i%3))
    for x in STATIONS:
        yield 'tie',block(x-.25,x+.25,10.4,11,-6,6)
        yield 'king',block(x-.23,x+.23,11,21.08,-.24,.24)
        for s in (-1,1):
            m = block(x-.16,x+.16,11,15,-.15,.15)
            m.vertices[:,2] += s*(.39+15-m.vertices[:,1])
            yield 'brace',m
    yield 'ridge',block(-25,25,22.48,22.9,-.24,.24)


def members():
    yield 'earth',block(-44,44,-.5,0,-44,44)
    for i,(x,z) in enumerate(((0,34),(-34,0),(0,-34),(34,0))):
        yield from place(house(),x,z,i)
    for i in range(12):
        r = 16-.5*i
        m = trimesh.creation.cylinder(radius=r,height=.25,sections=64)
        yield ('clay' if i%2 else 'lime'),m.apply_transform([[1,0,0,0],[0,0,1,.125+.25*i],[0,-1,0,0],[0,0,0,1]])
    for n,r,h in ((24,9,2),(12,6,3),(4,2.8,5)):
        for i in range(n):
            yield from drum(r*cos(2*pi*i/n),3,r*sin(2*pi*i/n),h)
