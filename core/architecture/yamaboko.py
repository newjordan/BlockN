"""Imaginary Kiso festival ascent. Static floats on stepped courts, metres Y up."""
import numpy as np
from .garan import place
from .kigumi import block, solid, _U, _V, _W
from .woolhall import cut_stock


def journal():
    """Pull the transverse stop, withdraw the feather, slide the nave off +X."""
    zs = [-.42,-.3,-.1,.1,.3,.42]
    yield 'shaft',cut_stock([0,3.4,4.4,4.6,4.9],
        [1.58,1.7,1.9,2.1,2.2,2.3,2.42],zs,
        lambda i,j,k: not i or (1<=j<=4 and 1<=k<=3 and not
            ((j==4 and k==2) or (i==2 and j==2))))
    yield 'nave',cut_stock([3.4,4.4],[1.4,1.7,2.3,2.4,2.6],[-.6,*zs[1:-1],.6],
        lambda i,j,k: not ((j==1 and 1<=k<=3) or (j==2 and k==2)))
    yield 'feather',block(3.4,4.9,2.2,2.4,-.1,.1)
    yield 'stop',block(4.4,4.6,1.9,2.1,-.84,.84)


def wheel():
    yield from journal()
    for i in range(48):
        a = (i+_W)*np.pi/24
        c,s = np.cos(a),np.sin(a)
        for role,r,R,w in [('spoke',.6/np.maximum(abs(c),abs(s)),1.72,.13),
                           ('felloe',1.72,1.94,.25),('tyre',1.94,2,.26)]:
            if role=='spoke' and i%4 not in (0,3):
                continue
            d = r+(R-r)*_V
            yield role,solid(np.column_stack((3.9+w*(2*_U-1),2+d*c,d*s)))


def roof(h,r,opening):
    # Miter four concave skirts; leave the next storey's core open.
    for side in range(4):
        for j in range(8):
            t = (j+_V)/8
            d = r+(opening-r)*t
            for i in range(32):
                u = (i+_U)/16-1
                y = h+2*t*t+.62*u**4*(1-t)
                for role,a,b in [('kawara',0,.15),('gold' if j==0 else 'red',-.24,0)]:
                    if a<0 and j and i%2:
                        continue
                    m = solid(np.column_stack((u*d,y+a+(b-a)*(1-_W),-d)))
                    yield from place([(role,m)],0,0,side)


def tower(levels,cloth):
    for s in (-1,1):
        for z in (-2.5,2.5):
            yield from place(wheel(),0,z,0 if s>0 else 2)
        x = 2.8*s
        yield 'runner',block(x-.34,x+.34,2.42,4.12,-5,5)
    for j in range(levels):
        y,r = 4.12+7*j,3.9-.65*j
        p = r-1.1
        for i in range(32):
            yield 'board',block(-r,r,y,y+.32,r*(i/16-1),r*((i+1)/16-1))
        for side in range(4):
            def bay():
                yield 'red',block(-p-.18,-p+.18,y+.32,y+4.2,-p-.18,-p+.18)
                yield 'beam',block(-p,p,y+4.2,y+4.76,-p-.2,-p+.2)
                for k in range(16):
                    x = (k+.5)/8-1
                    yield 'red',block(r*x-.05,r*x+.05,y+.32,y+1.3,-r,-r+.1)
                    yield cloth,block(x*(p-.2)-.05,x*(p-.2)+.05,y+3.25+.32*x*x,y+4.2,-p-.06,-p+.06)
                yield 'gold',block(-r,r,y+1.3,y+1.42,-r,-r+.12)
                for x in (-p,p):
                    yield 'gold',block(x-.24,x+.24,y+4.76,y+5,-p-.24,-p+.24)
            yield from place(bay(),0,0,side)
        top = j==levels-1
        if not top:
            for s in (-1,1):
                for t in (-1,1):
                    x,z = s*(p-.42),t*(p-.42)
                    yield "heart",block(x-.16,x+.16,y+.32,y+7,z-.16,z+.16)
        opening = .22 if top else r-.65
        # Carry each skirt on four king studs, cut to its innermost rafter facet.
        for side in range(4):
            d = opening+(r+1.65-opening)*_V/8
            u = _U/16
            head = y+4.76+2*(1-_V/8)**2+.62*u**4*_V/8
            post = solid(np.column_stack((u*d,y+.32+(head-y-.32)*_W,-d)))
            yield from place([('stud',post)],0,0,side)
        yield from roof(y+5,r+1.65,opening)
    yield 'mast',block(-.22,.22,y+.32,y+12,-.22,.22)
    for i in range(9):
        w = .95-.075*i
        yield 'gold',block(-w,w,y+7.4+.48*i,y+7.59+.48*i,-w,w)


def members():
    yield 'court',block(-29,29,-1,0,-10,32)
    for j in range(8):
        yield 'ishi',block(-29,29,j*.5,(j+1)*.5,7+j*.6,32)
    for x,z,n,color in [(0,0,3,'blue'),(-17,0,2,'purple'),(17,0,2,'pine'),
                         (-9,20,3,'pine'),(9,20,3,'purple')]:
        for role,m in place(tower(n,color),x,z):
            if z:
                m.vertices[:,1] += 4
            yield role,m
