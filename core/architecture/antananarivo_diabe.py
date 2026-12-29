"""Diabe: imaginary Merina royal stair and audience terraces. Y up, metres.
Rosewood is a colour reference. The opposing draw wedges are conjectural.
"""
from .garan import slope, place
from .hida import timber
from .woolhall import block, cut_stock


def fork(draft=.06):
    """A ridge billet drops between cheeks; drive from alternate sides."""
    if not .02 <= draft <= .1:
        raise ValueError('draft')
    xs = [-.8,-.4,.4,.8]
    ys = [-2,0,.35,.65,1,1.3]
    zs = [-2,-.6,-.44,-.2,.2,.44,.6,2]
    def form(m):
        x,y,z = m.vertices.T
        mask = y==.65
        y[mask] += draft*x[mask]*(2*(z[mask]>0)-1)
        return m
    yield 'rose',form(cut_stock(xs,ys,zs[1:-1],lambda i,j,k:
        j==0 or (i!=1 and not (j==2 and k in (1,3)))))
    yield 'ridge',form(cut_stock(xs[1:3],ys[1:-1],zs,lambda i,j,k:
        not (j==1 and k in (2,4))))
    for s in (-1,1):
        yield ('sun' if s>0 else 'moon'),form(cut_stock([-1.1,*xs,1.1],ys[2:4],
            sorted([s*.2,s*.44]),lambda *args: True))


def house():
    for i in range(60):
        yield 'boards',block(-10,10,0,.35,.4*i-12,.4*i-11.6)
    for z in range(-12,13,4):
        yield 'tie',block(-10,10,7.5,8,z-.3,z+.3)
        yield 'king',block(-.48,.48,8,20,z-.5,z+.5)
        for role,m in fork():
            yield role,m.apply_translation([0,22,z])
        for s in (-1,1):
            yield 'rosepost',block(s*8-.34,s*8+.34,.35,7.5,z-.34,z+.34)
            yield 'brace',timber((s*8,4,z),(s*4,7.7,z),.3)
            yield 'strut',timber((0,10,z),(s*5,14,z),.24)
    for s in (-1,1):
        for i in range(54):
            z = i*.5-13.25
            run = .95 if abs(z-round(z/4)*4)<.61 else .4
            yield 'rafter',timber((s*run,22.69-1.6*run,z),(s*10,6.69,z),.21)
        for i in range(25):
            a,b = sorted([s*i*.4,s*(i+1)*.4])
            for k in range(56):
                yield slope(('rush','reed','straw')[(k*k+3*i+k//4)%3],a,b,k*.5-14,k*.5-13.5,
                            lambda x,z:23-1.6*s*x,.29)
        for j in range(48):
            z = .5*j-12
            yield 'ochre',block(6*s-.1,6*s+.1,.35,7.5,z,z+.49)
            yield 'rail',block(9.5*s-.09,9.5*s+.09,.35,1.6,z,z+.14)
            for h in (1.8,4.9):
                yield 'ivory',timber((8*s,h,z),(8*s,h+.66*(-1)**j,z+.5),.085)
        yield 'cap',block(9.5*s-.14,9.5*s+.14,1.6,1.81,-12,12)
        for j in range(-32,32):
            x = j*.25
            z = 11.44*s
            if abs(x+.125)>1.5 and abs(x+.125)<6:
                yield 'ochre',block(x,x+.24,.35,7.5,z-.09,z+.09)
            if abs(x+.125)>.5:
                yield 'gable',block(x,x+.24,8,22-1.6*abs(x+.125),z-.09,z+.09)
        for t in (-1,1):
            z = s*(14.23+.44*(t>0))
            yield 'horn',timber((-9*t,8,z),(4*t,28.8,z),.42)
            for j in range(8):
                x = (2+j*.24)*t
                yield 'sunband',timber((x,22.4+1.6*t*x,z),(x+.09*t,22.544+1.6*t*x,z),.55)
        yield 'cap',block(-9.4,9.4,7.55,8,14.8*s-.24,14.8*s+.24)
        for t in (-1,1):
            yield 'cap',block(8*t-.23,8*t+.23,7.5,8,*sorted([s*12,s*14.56]))


def members():
    for tier in range(3):
        h,z = 4*tier,32-32*tier
        yield 'earth',block(-44,44,-2,h,z-16,z+16)
        for side in (-1,1):
            for role,m in place(house(),side*28,z,1 if side>0 else 3,.76):
                yield role,m.apply_translation([0,h,0])
            for i in range(64):
                x = 43*side
                yield 'pale',block(x-.2,x+.2,h,h+3+.3*(i%2),z-16+.5*i,z-15.54+.5*i)
            for i in range(16):
                x = 6*side
                yield 'standard',block(x-.12,x+.12,h,h+4,z-16+2*i,z-15.76+2*i)
                yield 'red',block(*sorted([x,x+1.8*side]),h+2,h+4,z-16+2*i,z-15.94+2*i)
        for i in range(20):
            yield 'step',block(-5,5,h,h+.2*(i+1),z-6-.5*i,z-5.5-.5*i)
    yield 'earth',block(-32,32,-2,12,-94,-48)
    for role,m in place(house(),0,-71,0,1.45):
        yield role,m.apply_translation([0,12,0])
