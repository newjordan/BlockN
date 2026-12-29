"""Cliff retreats above Paro. Imagined Bhutanese carpentry, metres, Y up."""
from .kigumi import block
from .woolhall import cut_stock
from .garan import place


def pack():
    """Three projecting courses clamped by two top-driven hardwood blades."""
    def taper(m):
        x,y,z = m.vertices.T
        lip = abs(x)<.15
        x[lip] *= 1+.32*y[lip]
        return m
    for j,role in enumerate(('heel','step','reach')):
        yield role,taper(cut_stock([-.3,-.12,.12,.3],[-1.2+.4*j,-.8+.4*j],
            [-2-j,-1.55,-1.25,4.05,4.35,6],lambda i,j,k: i!=1 or k not in (1,3)))
    for z in (-1.4,4.2):
        yield 'blade',taper(block(-.12,.12,-1.45,0,z-.15,z+.15))


def gallery():
    for x in range(-8,9,2):
        yield from place(pack(),x,0)
        for z in (-.5,5):
            yield 'post',block(x-.25,x+.25,.2,3.8,z-.25,z+.25)
        yield 'pillar',block(x-.16,x+.16,.2,3.3,-3.76,-3.44)
        yield 'bracket',block(x-.2,x+.2,3.8,4.6,-3.9,-3)
        for j,r in enumerate(('jade','red','gold')):
            w = .3+.18*j
            yield r,block(x-w,x+w,3.3+j/6,3.3+(j+1)/6,-3.8,-3.4)
    for j in range(40):
        yield 'board',block(-8.5,8.5,0,.2,-4+j/4,-4+(j+1)/4)
    for s in (-1,1):
        yield 'plaster',block(s*8-.25,s*8+.25,.2,3.8,-.25,4.75)
    yield 'plaster',block(-8.5,8.5,.2,3.8,5.25,6)
    for i,x in enumerate(range(-7,8,2)):
        for h,t,r in ((.2,.2,'red'),(1.2,.16,'gold'),(2.9,.2,'jade'),(3.1,.7,'red')):
            yield r,block(x-.84,x+.84,h,h+t,-3.72,-3.48)
        for j in range(7):
            u = x+(j-3)*.22
            yield 'renji',block(u-.045,u+.045,.4,1.2,-3.67,-3.53)
            yield 'gold',block(u-.065,u+.065,3.32,3.58,-3.79,-3.72)
        if i!=4:
            yield 'plaster',block(x-.75,x+.75,.2,3.8,-.7,-.3)
        for j in range(4):
            yield 'red',block(x-.68,x+.68,.2,.29,-.1+j, .8+j)
    for j,w in enumerate((2.5,2,1.4,.85,.5)):
        yield ('gold' if j%2 else 'jade'),block(-w,w,.2+.45*j,.65+.45*j,3.3,4.7)


def crown():
    # A hipped copper skin with eaves kicked up along the diagonals.
    def panel(a,b,l,r,h,t):
        m = block(l,r,h,h+t,-b,-a)
        x,y,z = m.vertices.T
        x[:] *= -z
        y[:] += 5+.55*z+.009*x*x
        return m
    for x in range(-8,9,2):
        yield 'tie',block(x-.3,x+.3,-1.2,-.8,-4,6)
        for z in (-.5,5):
            d = max(abs(x),abs(z-1))
            h = 5-.55*d+.009*min(abs(x),abs(z-1))**2
            yield 'post',block(x-.2,x+.2,-.8,h,z-.2,z+.2)
    for turn in range(4):
        for j in range(48):
            a = j/24-1
            yield from place([('rib',panel(.4,10,a,a+.021,0,.2))],0,1,turn)
            for k in range(16):
                d = .4+.6*k
                role = 'gilt' if k in (0,15) else ('copper','verdigris')[(j+k//4)%2]
                yield from place([(role,panel(d,d+.6,a,a+1/24,.2,.29))],0,1,turn)
    for i,w in enumerate((.4,.28,.6,.45,.28,.12)):
        yield 'gold',block(-w,w,4.78+i*.45,5.23+i*.45,1-w,1+w)


def members():
    roof = list(crown())
    floor = list(gallery())
    for i in range(-3,4):
        n = 6-abs(i)
        x,y,z = 21*i,10*(n-3),4*(n-3)
        for j in range(7):
            u = x-10.5+3*j
            m = block(u,u+3,-24,y-1.45,0,11)
            m.vertices[m.vertices[:,1]<-23,2] -= 4+(j*7+i)%5
            yield 'rock' if j%2 else 'slate',m.apply_translation([0,0,z])
        # Split foundation sill leaves a slot under the back row of keys.
        for a,b in ((0,4),(4.4,6)):
            yield 'sill',block(x-8.5,x+8.5,y-1.45,y-1.2,z+a,z+b)
        for level in range(n+1):
            for role,m in roof if level==n else floor:
                yield role,m.copy().apply_translation([x,y+5*level,z])
