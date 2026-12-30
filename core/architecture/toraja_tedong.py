"""Tedong — imagined terraced tongkonan crescent, South Sulawesi. Y up, m."""
from math import sin, cos
import numpy as np
from .toraja import house, height, saddle
from .woolhall import block, cut_stock

ROWS = tuple(5.6+.78*i for i in range(13))


def trophies(draft=.09):
    """One continuous perforated tulak somba. Drive wedges down behind it."""
    if not .03 <= draft <= .16:
        raise ValueError('unsafe wedge toe')
    levels = [.4,*(h+d for h in ROWS for d in (-.18,.18)),16.85]
    yield 'mast',cut_stock([-.38,-.17,.17,.38],levels,[-.38,.38],
                          lambda i,j,k: i!=1 or not j%2)
    for h in ROWS:
        xs = [-.46,-.17,-.09,.09,.17,.46]
        ys = [-.27,-.18,.18,.27]
        zs = [-.8,-.38,.38,.56,.73]
        tongue = cut_stock(xs,ys,zs,lambda i,j,k: not k or
                           (j==1 and 1<=i<=3 and not (i==2 and k==2)))
        key = cut_stock(xs[2:4],[-.33,-.18,.18,.33],zs[2:4],lambda *_: True)
        for role,m in [('yoke',tongue),('wedge',key)]:
            _,y,z = m.vertices.T
            mask = np.isclose(z,.56)
            z[mask] += draft*y[mask]
            yield role,m.apply_translation((0,h,0))
        for s in (-1,1):
            horn = cut_stock(np.linspace(.46,1.95,13),[-1,1],[-1,1],lambda *_:True)
            x,y,z = horn.vertices.T
            t = (x-.46)/1.49
            y[:] = h+.53*t**3-.1*t+y*(.2-.18*t)
            z[:] = -.59-.35*t*t+z*(.19-.17*t)
            if s<0:
                horn.apply_transform(np.diag([-1,1,1,1]))
            yield 'ivory',horn


def roof():
    for j in range(40):
        a,b = (j-20)*.7,(j-19)*.7
        yield 'ridge',saddle(-.21,.21,.16,.58,a,b)
        cuts = [q for q in (-12.38,-11.62,11.62,12.38) if a<q<b]
        spine = cut_stock([-.38,.38],[-.8,-.24],[a,*cuts,b],lambda *_:True)
        spine.vertices[:,1] += height(spine.vertices[:,0],spine.vertices[:,2])
        x,y,z = spine.vertices.T
        # Flat soffit over the end props, rising outboard to the prow.
        seat = (abs(z)>=11.2-1e-6)&(abs(z)<=12.6+1e-6)&(y<height(x,z)-.5)
        y[seat] = 16.85
        yield 'spine',spine
        for s in (-1,1):
            for i in range(24):
                x = s*(i+.5)*.25
                yield ('reed','straw','honey')[(i+j//4)%3],saddle(x-.125,x+.125,0,.16,a,b)
            for i in range(1,7):
                x = s*i
                yield 'purlin',saddle(x-.09,x+.09,-.42,-.24,a,b)
            yield 'rafter',saddle(min(0,s*6),max(0,s*6),-.24,0,a,a+.14)
            yield 'red' if j%2 else 'gold',saddle(s*6-.09,s*6+.09,-.24,0,a+.14,b)
    for s in (-1,1):
        yield 'ishi',block(-.64,.64,0,.4,s*12-.64,s*12+.64)
        for role,m in trophies():
            yield role,m.apply_transform([[-s,0,0,0],[0,1,0,0],[0,0,-s,12*s],[0,0,0,1]])


def members():
    stock = list(house(roof))
    for i in range(-3,4):
        x,z,h = 20*i,-2*i*i,6-2*abs(i)
        a = i*.22
        mat = [[cos(a),0,sin(a),x],[0,1,0,h],[-sin(a),0,cos(a),z],[0,0,0,1]]
        for role,m in stock:
            yield role,m.copy().apply_transform(mat)
        yield 'terrace',block(-8,8,-h-1,0,-16,16).apply_transform(mat)
        for k in range(5*h):
            b = -16-k*.32
            yield 'approach',block(-3,4,-h-1,-.2*k,b-.32,b).apply_transform(mat)
