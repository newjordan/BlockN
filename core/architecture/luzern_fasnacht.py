"""Lucerne carnival guilds. Speculative spruce mask halls, metres, Y up."""
from .woolhall import block, brace, cut_stock


def valley(n=5):
    """Continuous chain. Each intermediate stick has a tongue and a fork.

    Two bars per splice, driven from opposite sides. The rising upper face
    leaves the lower face horizontal for bearing during lateral insertion.
    """
    for i in range(-n,n):
        a,b = i*6,i*6+6
        def end(z):
            return [z+d for d in (-.8,-.5,-.26,.26,.5,.8)]
        zs = ([a] if i==-n else end(a)) + ([b] if i==n-1 else end(b))
        def keep(ix,iy,iz):
            z = (zs[iz]+zs[iz+1])/2
            if iy==1 and any(.26<abs(z-t)<.5 for t in (a,b)):
                return False
            if z<a+.8 and i!=-n:
                return ix==1
            return ix!=1 if z>b-.8 and i!=n-1 else True
        m = cut_stock([-.5,-.2,.2,.5],[-.6,-.12,.12,.6],zs,keep)
        x,y,z = m.vertices.T
        for t in (a,b):
            for s in (-1,1):
                mask = (y==.12)&(abs(z-t-s*.38)<.13)
                y[mask] += s*.12*x[mask]
        yield 'fork' if i%2 else 'tongue',m
        if i!=-n:
            for s in (-1,1):
                bar = block(-.78,.78,-.12,.12,-.12,.12)
                x,y,_ = bar.vertices.T
                y[y>0] += s*.12*x[y>0]
                yield 'drawbar',bar.apply_translation([0,0,a+s*.38])


def height(x,z,lift):
    # Horn crests turn up at both processional fronts.
    return 19 + (abs(x)/9 if abs(x)<=9 else (16-abs(x))/7)*(7+lift+6*(abs(z)/30)**4)


def mask(lift):
    for s in (-1,1):
        for i in range(24):
            u = i*.5+.25
            x = s*u
            low = 6+.63*u
            high = height(x,30,lift)-1
            eye = 15+.42*u
            spans = [(low,high)]
            if 2<u<9:
                radius = 2-abs(u-5.5)*.51
                spans = [(low,eye-radius),(eye+radius,high)]
                if 5<u<6:
                    yield 'gold',block(x-.25,x+.25,eye-radius,eye+radius,30,30.4)
            for a,b in spans:
                depth = 31.8-u*.15
                yield ('red' if i%4 else 'ochre'),block(x-.25,x+.25,a,b,29.7,depth)
            if i<9:
                yield 'cream',block(x-.2,x+.2,low-1,low,31,31.1)
        yield 'gold',brace(s*1,18,32,s*10,6+lift)
        yield 'horn',brace(s*9,22,29,s*5,13+lift)
    nose = block(-1,1,10,21,31,34)
    x,y,z = nose.vertices.T
    z[z>32] -= .2*(y[z>32]-10)
    yield 'gold',nose


def hall(lift):
    def fold(m):
        for p in m.vertices:
            p[1] += height(p[0],p[2],lift)
        return m
    for role,m in valley():
        yield role,m.apply_translation([0,18.4,0])
    for z in range(-30,31,6):
        yield 'tie',block(-16,16,17.2,17.8,z-.24,z+.24)
        for x in (-15,-9,9,15):
            yield 'ishi',block(x-.7,x+.7,0,.5,z-.7,z+.7)
            yield 'mast',block(x-.36,x+.36,.5,17.2,z-.36,z+.36)
            yield 'king',block(x-.2,x+.2,17.8,height(x,z,lift)-.36,z-.2,z+.2)
            for s in (-1,1):
                if abs(x+3*s)<16:
                    yield 'knee',brace(x,13,z,3*s,4.2)
            if abs(x)==9:
                for s in (-1,1):
                    yield 'strut',brace(x+s*5,17.8,z,-s*5,height(x,z,lift)-19)
        for s in (-1,1):
            yield 'jetty',block(12*s-4,12*s+4,5.4,5.8,z-.24,z+.24)
            yield 'knee',brace(s*15,2,z,-s*4,3.4)
    for s in (-1,1):
        for i in range(32):
            x = s*(8.125+i*.25)
            yield 'board',block(x-.125,x+.125,5.8,6,-30,30)
        for i in range(240):
            z = -30+i*.25
            yield 'baluster',block(s*8-.06,s*8+.06,6,7.3,z,z+.09)
            for y in (1,8):
                yield 'cream',block(s*15-.06,s*15+.06,y,y+4,z,z+.19)
        yield 'rail',block(s*8-.1,s*8+.1,7.3,7.5,-30,30)
        for i in range(30):
            yield 'tread',block(s*12-2,s*12+2,5.8-.2*i,6-.2*i,30+.3*i,30.3+.3*i)
        for y in (1,5,8,12,16):
            yield 'rail',block(15*s-.2,15*s+.2,y-.18,y+.04,-30,30)
        for j in range(-30,30):
            yield 'gold',fold(block(s*9-.14,s*9+.14,.18,.65,j,j+1))
            shoe = block(min(.2*s,.5*s),max(.2*s,.5*s),19,20,j,j+.18)
            for p in shoe.vertices:
                if p[1]>19:
                    p[1] = 19+.375*(height(s,p[2],lift)-.36-19)
            yield 'shoe',shoe
            for i in range(16):
                x = s*(i+.5)
                yield ('slate' if (i+j//4)%6 else 'blue'),fold(block(x-.5,x+.5,0,.19,j,j+1))
                m = block(x-.5,x+.5,-.36,0,j,j+.18)
                if i==0:
                    m.vertices[abs(m.vertices[:,0])<.1,0] = .2*s
                    foot = (abs(m.vertices[:,0])<.3)&(m.vertices[:,1]<0)
                    fold(m)
                    m.vertices[foot,1] = 19
                    yield 'rafter',m
                    continue
                yield 'rafter',fold(m)
    yield from mask(lift)


def members():
    for i in range(-2,3):
        for role,m in hall(6-3*abs(i)):
            yield role,m.apply_translation([34*i,0,-9*abs(i)])
