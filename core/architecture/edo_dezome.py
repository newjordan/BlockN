"""Dezome — interpretive New Year ladder review; paired counter-spun matoi. Y up, m."""
import numpy as np
from . import renritsu
from .chichibu_hana import turned
from .aomori_nebuta import rod
from .woolhall import cut_stock, block

SITES = [(20+10*i,17-abs(i),-40+.4*i*i) for i in range(-6,7)]
PIVOTS = [(x,h+5*k,z) for x,h,z in SITES for k in range(2)]


def bearing(flare=.05):
    """Split rotary boxes stitched fore and aft by axial butterfly splines."""
    if not 0 < flare < .09:
        raise ValueError('butterfly flare')
    xs = [i/30 for i in range(10)]+[.72]
    zs = [-.72,-.59,-.45,*[i/30 for i in range(-9,10)],.45,.59,.72]
    def carve(m):
        x,y,z = m.vertices.T
        bore = np.maximum(abs(x),abs(z))<=.3
        scale = .256/np.hypot(x[bore],z[bore])
        x[bore] *= scale
        z[bore] *= scale
        edge = (abs(x)<=.2) & (np.isclose(abs(z),.59)|np.isclose(abs(z),.45))
        z[edge] += np.sign(z[edge])*np.sign(abs(z[edge])-.52)*flare*abs(x[edge])/.2
        # No flare beyond the socket.
        return m
    for s,name in [(-1,'west'),(1,'east')]:
        m = cut_stock(xs,[-.35,.35],zs,lambda i,j,k: not (i<9 and 3<=k<21 or i<6 and k in (1,22)))
        yield name,carve(m).apply_scale((s,1,1))
    for s in (-1,1):
        m = cut_stock([-.2,0,.2],[-.35,.35],[.45,.59],lambda *_:True)
        yield 'spline',carve(m).apply_scale((1,1,s))


def drum(k):
    yield from bearing()
    r = 2.42+.42*k
    for sign in (-1,1):
        yield 'arm',block(.72,r-.13,-.16,.16,-.13,.13).apply_scale((sign,1,1))
        yield 'arm',block(-.13,.13,-.16,.16,.72,r-.13).apply_scale((1,1,sign))
    yield 'lacquer',turned([(r-.15,-.28),(r,-.28),(r,.28),(r-.15,.28),(r-.15,-.28)])
    for i in range(36):
        a = i*np.pi/18
        for j in range(14):
            m = block(-.056,.056,j/14,(j+1)/14,0,.045)
            u,t,v = m.vertices.T.copy()
            theta = a+u+(1-2*k)*.58*t*t
            radius = r-.09+v+1.35*t*t
            y = -.28-t*(3.5+.42*np.cos(6*a))
            m.vertices[:] = np.column_stack((radius*np.cos(theta),y,radius*np.sin(theta)))

            yield 'gold' if j in (2,12) else ('snow','scarlet','snow','indigo')[(i+k+j//7)%4],m
    if k:
        # Three-bar brigade badge on a pair of lacquer uprights.
        for s in (-1,1):
            yield 'lacquer',block(s*.6-.09,s*.6+.09,.35,4,-.13,.13)
        for j,w in enumerate((2.3,1.46,2)):
            yield 'gold',block(-w,w,1+j*1.14,1.72+j*1.14,-.46,-.13)


def moving():
    stock = [list(drum(k)) for k in range(2)]
    for j,p in enumerate(PIVOTS):
        for role,m in stock[j%2]:
            yield role,m.copy().apply_translation(p)


def members():
    yield from renritsu.members()
    yield 'street',block(-46,86,-.5,0,-48,-7)
    for x,h,z in SITES:
        yield 'ishi',block(x-2,x+2,0,.6,z-2,z+2)
        levels = [.6,h-1,h+1,h+4,h+5.35]
        profile = [(0,.6),*((.25,y) for y in levels),(0,h+5.35)]
        yield 'pole',turned(profile).apply_translation((x,0,z))
        for level in (h,h+5):
            yield 'stop',turned([(.25,-.55),(.42,-.55),(.42,-.35),(.25,-.35),(.25,-.55)]).apply_translation((x,level,z))
        for s in (-1,1):
            yield 'rail',rod((x+s,.6,z+1),(x+s,h-4.5,z+1),.17)
            for d in (-1,1):
                yield 'brace',rod((x+s*1.7,.6,z+d*1.8),(x,h-5,z),.12)
        for j in range(2*(h-5)):
            y = 1+.5*j
            yield 'rung',rod((x-1,y,z+1),(x+1,y,z+1),.097)
    yield from moving()
