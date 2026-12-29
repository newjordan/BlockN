"""Matsue lantern canal study. Twin rolling leaves, Y up in metres."""
from math import radians, sin, cos, tan
from .kigumi import block, sori, tokyo
from .woolhall import cut_stock


PITCH = 4*tan(radians(5))


def taper(mesh):
    v = mesh.vertices
    mask = abs(v[:,1]+.4)<.11
    v[mask,1] += (v[mask,1]+.4)*v[mask,2]*.45
    return mesh


def rocker():
    # A single tongue rises out of a faceted rolling sole. Cross-key driven along Z.
    xs = [PITCH*(i+.5) for i in range(-6,3)]
    ys = [-.8,-.5,-.3,0]
    zs = [-.5,-.22,.22,.5]
    yield 'cradle',taper(cut_stock([-5,*xs,2],ys,zs,
        lambda i,j,k: not (4<=i<=6 and k==1 or i==5 and j==1)))
    shoe = cut_stock(xs,[-2,*ys],zs,lambda i,j,k: j==0 or
                     (3<=i<=5 and k==1 and not (i==4 and j==2)))
    for i,x in enumerate(xs):
        a = radians(10*i-55)
        v = shoe.vertices
        v[(v[:,0]==x)&(v[:,1]==-2),:2] = (2*sin(a)/cos(radians(5)),-2*cos(a)/cos(radians(5)))
    yield 'shoe',taper(shoe)
    yield 'key',taper(cut_stock(xs[4:6],ys[1:3],[-.73,*zs,.73],lambda *_: True))


def roll(m,step):
    a = radians(10*step)
    return m.apply_transform([[cos(a),-sin(a),0,-step*PITCH],
                              [sin(a),cos(a),0,0],[0,0,1,0],[0,0,0,1]])


def leaf():
    for s in (-1,1):
        z = s*2.8
        for role,m in rocker():
            yield role,m.apply_translation((0,0,z))
        for j in range(8):
            yield 'ballast',block(-5,-3,j*.32,(j+1)*.32,z-.95,z+.95)
    for i in range(56):
        a = i/4
        def arch(lo,hi,l,r):
            m = block(a,a+.25,lo,hi,l,r)
            v = m.vertices
            v[:,1] += 3*(1-((14-v[:,0].clip(2,14))/12)**2)
            return m
        yield 'tread',arch(0,.18,-3.34,3.34)
        for s in (-1,1):
            z = s*2.8
            if i>=8:
                yield 'bow',arch(-.8,0,z-.5,z+.5)
            yield 'rail',arch(1.35,1.5,z-.11,z+.11)
            yield 'nuki',arch(.54,.64,z-.08,z+.08)
            if i%2==0:
                yield 'pale',arch(.18,1.35,z-.06,z+.06)
            if i%8==0:
                yield 'lamp',arch(1.5,2.2,z-.23,z+.23)
                yield 'cap',arch(2.2,2.3,z-.31,z+.31)


def tower(levels):
    for k in range(levels):
        r = 6-k
        h = k*5
        for s in (-1,1):
            for j in range(5):
                x,z = s*r,(j-2)*r/2
                yield 'hashira',block(x-.2,x+.2,h,h+4.36,z-.2,z+.2)
                yield from tokyo(x,h+4.36,z,s)
            yield 'keta',block(s*r-.23,s*r+.23,h+5,h+5.3,-r-1,r+1)
            for j in range(40):
                t = r*(j/20-1)
                if k or abs(t)>2:
                    yield 'paper',block(s*r-.06,s*r+.06,h+.3,h+4,t,t+r/20)
                    yield 'renji',block(s*r-.11,s*r+.11,h+.3,h+4,t,t+.055)
                yield 'lamp',block(t,t+r/22,h+2.8,h+3.8,s*r-.1,s*r+.1)
                yield 'lath',block(t,t+.06,h,h+4.36,s*r-.14,s*r+.14)
        for j in range(-2,3):
            z = j*r/2
            yield 'nuki',block(-r,r,h+4.03,h+4.36,z-.15,z+.15)
            for i in range(-3,4):
                x = i*r/4
                yield 'cord',block(x-.03,x+.03,h+3.62,h+4.03,z-.03,z+.03)
                yield 'lamp',block(x-.21,x+.21,h+3,h+3.62,z-.21,z+.21)
                yield 'cap',block(x-.22,x+.22,h+2.92,h+3,z-.22,z+.22)
        if k:
            yield 'floor',block(-r-1,r+1,h-.28,h,-r-1,r+1)
        top = k==levels-1
        yield from sori(r+2,r+2,r+1.75 if top else 3,4 if top else 1.75,h+5.5,14)
    yield 'gold',block(-.27,.27,h+9.5,h+12,-.27,.27)


def bank():
    for j in range(400):
        z = j/4-50
        yield 'board',block(-20,-7,-.12,.18,z,z+.25)
    for j in range(-12,13):
        for x in (-19,-8):
            yield 'pile',block(x-.32,x+.32,-6,-.6,4*j-.32,4*j+.32)
        yield 'tie',block(-20,-7,-.6,-.12,4*j-.27,4*j+.27)
    for i,step in enumerate((0,2,4,2,0)):
        z = (i-2)*20
        for role,m in tower((2,1,4,1,2)[i]):
            yield role,m.apply_translation((-13.5,.18,z))
        end = -step*.5
        for j in range(28-2*step):
            yield 'board',block(-7+j/4,-6.75+j/4,-.12,.18,z-1.75,z+1.75)
        for s in (-1,1):
            q = z+2.8*s
            yield 'bed',block(-1.96,1,-2.5,-2,q-.64,q+.64)
            for x in (-1.5,.6):
                yield 'pile',block(x-.35,x+.35,-6,-2.5,q-.4,q+.4)
            yield 'stringer',block(-7,end,-.54,-.12,z+s*1.4-.14,z+s*1.4+.14)
            yield 'pile',block(end-.6,end,-6,-.54,z+s*1.4-.22,z+s*1.4+.22)
        for role,m in leaf():
            yield role,roll(m,step).apply_translation((0,0,z))


def members():
    yield 'water',block(-36,36,-6,-5,-53,53)
    for s in (-1,1):
        for role,m in bank():
            yield role,m.apply_scale((s,1,s)).apply_translation((-14*s,0,0))
