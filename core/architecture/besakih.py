"""Besakih-inspired mountain procession; conjectural palm forks. Metres, Y up."""
import numpy as np
from .garan import place
from .kigumi import block, solid, _U, _V, _W
from .woolhall import cut_stock


def fork():
    """Thread the lower tie through the mast, drop the ridge, drive orthogonal pins."""
    a = [-.5,-.2,-.08,.08,.2,.5]
    h = [-2,.0,.22,.38,.6,.82,.98,1.2]
    def wood(i,j,k):
        if j==0:
            return True
        if j<=3:
            return k not in (1,2,3) and not (i==2 and j==2)
        return i not in (1,2,3) and not (k==2 and j==5)
    yield 'fork',cut_stock(a,h,a,wood)
    for side,role in enumerate(('tie','ridge')):
        rail = cut_stock([-1.55,-.08,.08,1.55],[0,.22,.38,.6],[-.2,.2],
                         lambda i,j,k: (i,j)!=(1,1))
        peg = cut_stock([-.14,-.08,.08,.14], [.16,.22,.38,.44],[-.68,-.5,.65],
                        lambda i,j,k: k==0 or i==j==1)
        for label,m in place([(role,rail),('peg',peg)],0,0,side):
            yield label,m.apply_translation([0,.6*side,0])


def skirt(y,radius):
    """Radial mat strips pulled up into hip arrises, with exposed rib tails."""
    n = round(3*radius)
    for i in range(n):
        for j in range(5):
            t = (j+1-_W)/5
            r = .5+(radius-.5)*t
            h = y+2.48-2.32*t*(1.6-.6*t)+.28*t*(2*(i+_U)/n-1)**8
            u = 2*(i+_U)/n-1
            yield ('ijuk','fibre','reed')[(i+j)%3],solid(np.column_stack((u*r,h+.32*_V,-r)))
            v = 2*(i+.34+.32*_U)/n-1
            # Interpolate the sheathing edge to keep narrow ribs flush.
            edge = (2*(i+np.array([0.,1.]))/n-1)**8
            lift = .28*t*(edge[0]+(.34+.32*_U)*(edge[1]-edge[0]))
            yield 'rib',solid(np.column_stack((v*r,y+2.34-2.32*t*(1.6-.6*t)+lift+.14*_V,-r)))
        x = (i+.5)*2*radius/n-radius
        yield 'fringe',block(x-.19,x+.19,y-.25,y+.25,-radius,-radius+.15)


def shrine(base,tiers):
    yield 'plinth',block(-5,5,base,base+.65,-5,5)
    yield 'altar',block(-2,2,base+.65,base+3,-2,2)
    for side in range(4):
        def porch():
            for x in (-4,-2,0,2):
                yield 'post',block(x-.19,x+.19,base+.65,base+4.5,-4.19,-3.81)
                for dy in (1,3.9,4.22):
                    yield 'gilt',block(x-.24,x+.24,base+dy,base+dy+.15,-4.24,-3.76)
            yield 'beam',block(-4,4,base+4.5,base+4.9,-4.24,-3.76)
            for i in range(24):
                x = (i-11.5)/6
                yield 'screen',block(x-.055,x+.055,base+1,base+4.8,-2.15,-2)
                d = abs(i-11.5)%5*.19
                yield 'gilt',block(x-.08,x+.08,base+2+d,base+2.35+d,-2.22,-2.15)
        yield from place(porch(),0,0,side)
    for level in range(tiers):
        y = base+5+3.2*level
        radius = 7.5-4*level/(tiers-1)
        for role,m in fork():
            yield role,m.apply_translation([0,y,0])
        for side in range(4):
            yield from place(skirt(y,radius),0,0,side)
            # Bearing block follows the first straight rib segment, cut to pitch.
            reach = min(1.48,.5+.2*(radius-.5))
            r = reach-(reach-.72)*_W
            top = 2.34-2.32*1.48*(r-.5)/(radius-.5)
            foot = 1.2 if side%2==0 else .6
            prop = solid(np.column_stack((.36*(_U-.5),y+foot+(top-foot)*_V,-r)))
            yield from place([('strut',prop)],0,0,side)
    yield 'spire',block(-.5,.5,y+1.2,y+3,-.5,.5)
    for i in range(12):
        d = .76-.05*i
        yield 'gilt',block(-d,d,y+3+i*.21,y+3+(i+1)*.21,-d,d)


def members():
    for level in range(3):
        z = 24*(level-1)
        base = 4*(level+1)
        yield 'lava',block(-30,30,-1,base,z-12,z+12)
        for i in range(20):
            yield 'step',block(-5,5,base-4,base-4+(i+1)*.2,z-20+i*.4,z-20+(i+1)*.4)
        for s in (-1,1):
            for i in range(10):
                x = s*(6+i*2.5)
                yield 'plinth',block(x-1.2,x+1.2,base,base+.38,z-12,z-11)
                for j in range(14-i):
                    d = 1.16-.07*j
                    yield 'brick',block(x-d,x+d,base+.38+j*.5,base+.88+j*.5,z-11.5-d,z-11.5+d)
            yield from place(shrine(base,5+2*level),s*(14+3*level),z)
    yield from place(shrine(12,11),0,24)
