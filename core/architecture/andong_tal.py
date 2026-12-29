"""Andong Tal — speculative five-court mask dance palace. Metres, Y up."""
from math import pi, tan, cos
import trimesh
from .chichibu import spin
from .kigumi import block
from .woolhall import cut_stock, brace

T = tan(pi/8)


def fan(length=14, lift=0):
    """One eighth of a built-up kingpost. Broad head withdraws upwards."""
    if lift < 0:
        raise ValueError('key bottomed')
    xs = [-1,-.16,-.09,.09,.16,1]
    ys = [0,.24,.76,1]
    zs = [.5,.64,.84,.98,1.24]
    housing = cut_stock(xs,ys,zs,lambda i,j,k: not (
        j==1 and 1<=i<=3 and k>=1 or i==k==2))
    arm = cut_stock([-.32,*xs[1:-1],.32],[.1,.24,.76,.9],zs[1:]+[length],
                    lambda i,j,k: k==3 or j==1 and 1<=i<=3 and not (i==2 and k==1))
    key = block(-.09,.09,-.16,1.2,.84,.98)
    for role,m in [('socket',housing),('arm',arm),('key',key)]:
        x,y,z = m.vertices.T
        edge = abs(x)==1
        x[edge] *= T*z[edge]
        bevel = (z==.98) & ~edge
        z[bevel] += .08*(y[bevel]-.5)
        if role=='key':
            m.apply_translation([0,lift,0])
        yield role,m


def facet(a,b,y,h,r,s,rise=0,kick=0):
    """Ruled trapezoid; a,b are fractions of the octagon's half-face."""
    m = block(a,b,0,h,r,s)
    x,v,z = m.vertices.T
    v += y+rise*(z-r)/(s-r)+kick*x**4
    x *= T*z
    return m


def tier(h,w):
    seat = w-3
    for role,m in fan(seat+.45):
        yield role,m.apply_translation([0,h,0])
    for u in (-.78,0,.78):
        x = seat*T*u
        yield 'mast',block(x-.28,x+.28,h-6.8 if h>10 else h-8,h-1.1,seat-.28,seat+.28)
        for i in range(5):
            a,b = (.6+.22*i,.22) if i%2==0 else (.22,.8+.22*i)
            yield ('jade' if i%2 else 'verm'),block(x-a,x+a,h-1.1+.24*i,h-.86+.24*i,seat-b,seat+b)
        for s in (-1,1):
            yield 'knee',brace(x,h-3,seat,s*1.3,1.9)
    yield 'jade',facet(-1,1,h-.28,.38,seat-.25,seat+.25)
    for i in range(1,6):
        z = 1.3+(seat-1.3)*i/6
        yield 'strut',block(-.14,.14,h+.9,h+1+6*(1-z/w)**2,z-.14,z+.14)
    for i in range(12):
        r,s = [1.24+(w-1.24)*j/12 for j in (i,i+1)]
        y,end = [h+1+6*(1-z/w)**2 for z in (r,s)]
        for j in range(-10,10):
            a,b = j/10,(j+1)/10
            yield 'kawara',facet(a,b,y+.24,.16,r,s,end-y,1.56)
            if j%2==0:
                yield 'rafter',facet(a,a+.06,y,.24,r,s,end-y,1.56)
        yield 'ridge',facet(.96,1,y+.4,.28,r,s,end-y,1.56)
    for j in range(-10,10):
        yield 'gold',facet(j/10,(j+1)/10,h+.76,.48,w-.19,w,0,1.56)


def court(levels):
    for k in range(8):
        rot = spin(k*pi/4)
        yield 'ishi',facet(-1,1,0,1.84,.5,15).apply_transform(rot)
        for j in range(58):
            yield 'board',facet(-1,1,1.84,.16,.5+j*.25,.75+j*.25).apply_transform(rot)
        if k%2:
            for j in range(8):
                r = 7+j*.74
                yield 'bench',facet(-.94,.94,2,.38*(j+1),r,r+.74).apply_transform(rot)
                yield 'gold',facet(-.94,.94,2+.38*(j+1),.07,r,r+.74).apply_transform(rot)
        else:
            for j in range(10):
                yield 'tread',block(-3,3,0,2-.2*j,15+.33*j,15.33+.33*j).apply_transform(rot)
        for n in range(levels):
            h,w = 10+n*8,17-6*n/(levels-1)
            for role,m in tier(h,w):
                yield role,m.apply_transform(rot)
            if n:
                yield "carrier",facet(-1,1,h-7.1,.3,w-3.6,w-2.4).apply_transform(rot)
                yield 'sill',facet(-1,1,h-6.8,.35,w-3.6,w-2.4).apply_transform(rot)
                for j in range(-16,16):
                    yield 'lattice',facet(j/16,(j+.28)/16,h-6.45,3.45,w-3.4,w-3.25).apply_transform(rot)
                yield 'paper',facet(-1,1,h-6.45,3.45,w-3.45,w-3.4).apply_transform(rot)
            # Painted theatrical face suspended beneath each eave.
            yield "hanger",block(-.11,.11,h-1,h+.1,w-2.6,w-2.4).apply_transform(rot)
            for j,width in enumerate((.62,.91,1.1,1.22,1.15,.86)):
                yield 'mask',block(-width,width,h-4+.5*j,h-3.5+.5*j,w-2.6,w-2.4).apply_transform(rot)
            for s in (-1,1):
                yield 'eye',block(.6*s-.33,.6*s+.33,h-2.3,h-2.06,w-2.4,w-2.31).apply_transform(rot)
                yield 'lip',brace(0,h-3.52,w-2.29,s*.61,.27).apply_transform(rot)
            yield 'nose',block(-.2,.2,h-3,h-2,w-2.4,w-1.97).apply_transform(rot)
        yield "ridge",facet(-1,1,10+8*(levels-1)+5.6,1.4,.5,1.24).apply_transform(rot)
    for y,end,role in [(0,2,'board'),(9.8,10+8*(levels-1)+7,'king'),(10+8*(levels-1)+7,10+8*(levels-1)+10,'gold')]:
        m = trimesh.creation.cylinder(.5/cos(pi/8),end-y,sections=8)
        m.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[1,0,0]))
        yield role,m.apply_transform(spin(pi/8)).apply_translation([0,(y+end)/2,0])


def members():
    yield from court(4)
    for i in range(5):
        rot = spin(i*2*pi/5)
        for role,m in court(2):
            yield role,m.apply_translation([0,0,42]).apply_transform(rot)
