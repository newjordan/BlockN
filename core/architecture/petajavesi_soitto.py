"""Finnish concert crossing. Invented scarfed pine dome on the Petäjävesi arms."""
import numpy as np
from .kigumi import block
from .woolhall import cut_stock
from .petajavesi_crib import turn, arm, wedge, T
from .iza_skit import needle


def scarf(r):
    """One octant. Inclined table crossed radially by two square tapered drifts."""
    xs = [r-.5,r+.5]
    zs = [-T*r,-1,-.65,-.45,.45,.65,1,T*r]
    ys = [0,.27,.4,.53,.8]
    for side,role in enumerate(('heel','toe')):
        m = cut_stock(xs,ys,zs,lambda i,j,k: k==6*side or
                      (0<k<6 and j//2==side and not (k in (2,4) and j in (1,2))))
        yield role,finish(m,r)
    for s in (-1,1):
        yield 'drift',finish(block(r-.63,r+.63,.27,.53,.55*s-.1,.55*s+.1),r)


def finish(m,r):
    x,y,z = m.vertices.T
    end = abs(z)>1
    z[end] = np.sign(z[end])*T*x[end]
    mid = (y>0)&(y<.8)&~end
    y[mid] += .15*z[mid]+(y[mid]-.4)*.23*(x[mid]-r)
    return m


def radius(j):
    return 10-.008*j*j


def dome():
    # Overlapping crib beds narrow towards the oculus. Skin follows each step.
    for j in range(30):
        r,y = radius(j),21+.8*j
        for role,m in scarf(r):
            yield role,m.apply_translation((0,y,0))
        a,b = r+1.25,radius(j+1)+1.25
        for s in (-1,1):
            u = .26*s*r
            batten = block(r+.5,a-.12,y,y+.8,u-.065,u+.065)
            outer = batten.vertices[:,0]>r+.51
            batten.vertices[outer,0] += (batten.vertices[outer,1]-y)/.8*(b-a)
            yield "batten",batten
        for k in range(2):
            count = round(3*r)
            for i in range(count):
                m = wedge(a-.12,a,y+.4*k,.4,2*i/count-1,2*(i+1)/count-1)
                x,h,z = m.vertices.T
                d = (h-y)/.8*(b-a)
                z *= (x+d)/x
                x += d
                yield 'brass' if j%6==0 else ('sea' if (i+j)%5 else 'ice'),m
    yield 'cap',wedge(.04,4.1,45,.5)


def organ():
    yield 'stage',block(-5,5,.8,1.4,3,8)
    for i in range(-19,20):
        x = .24*i
        h = 8+abs(i)*.38+2*np.cos(i*np.pi/6)
        yield 'case',block(x-.12,x+.12,1.4,h,7,7.5)
        yield 'pipe',block(x-.1,x+.1,2,h-.2,6.7,7)
        yield 'mouth',block(x-.095,x+.095,2.5,2.68,6.66,6.7)
    for i in range(52):
        yield 'ivory',block(-1.56+i*.06,-1.503+i*.06,2.3,2.39,5.8,6.7)
    yield 'console',block(-1.65,1.65,1.4,2.3,5.9,6.7)


def members():
    yield 'ishi',block(-10,10,0,.6,-10,10)
    for i in range(80):
        yield 'board',block(-10,10,.6,.8,i/4-10,i/4-9.75)
    yield from organ()
    for n in range(8):
        if not n%2:
            yield from turn(arm(),n)
        yield from turn(dome(),n)
    yield from needle(0,0,45.5,2,15,36)
