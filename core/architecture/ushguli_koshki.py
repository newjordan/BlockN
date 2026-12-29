"""Ushguli Koshki — imagined chestnut watch settlement. Metres, Y up."""
from .garan import place
from .kigumi import block
from .woolhall import cut_stock


STATIONS = range(-4,5,2)


def balcony(depth):
    """Two housed shoulders resist rollout; vertical locust pins trap both seats."""
    xs = [-5,*(x+d for x in STATIONS for d in (-.08,.08)),5]
    for z in (-4,-2):
        yield 'bearer',cut_stock(xs,[0,.7],[z-.32,z-.08,z+.08,z+.32],
                                 lambda i,j,k: not (i%2 and k==1))
    zs = [-depth,*(z+d for z in (-4,-2) for d in (-.32,-.08,.08,.32)),.4]
    for x in STATIONS:
        yield 'arm',cut_stock([x-.3,x-.08,x+.08,x+.3],[.46,.7,1.3],zs,
                              lambda i,j,k: (j or k%4==0) and not (i==1 and k%4==2))
        for z in (-4,-2):
            yield 'pin',block(x-.08,x+.08,-.17,1.3,z-.08,z+.08)


def roof():
    # Four trapezoidal fields cut on hip planes; cap closes the smoke turret.
    for turn in range(4):
        def field():
            for j in range(16):
                for i in range(4+2*j):
                    m = block(0,1,0,.18,.8+.45*j,1.25+.45*j)
                    x,y,z = m.vertices.T
                    x[:] = z*(2*(i+x)/(4+2*j)-1)
                    y[:] += 8-.62*z
                    yield ('slate','kawara','ash')[(i+j)%3],m
            for i in range(25):
                yield 'tooth',block(-8+.64*i,-7.6+.64*i,2.46+.24*(i%2),3.04,7.7,8)
        yield from place(field(),0,0,turn)
    yield 'hood',block(-.8,.8,7.5,8.6,-.8,.8)
    yield 'sun',block(-.18,.18,8.6,10,-.18,.18)


def floor(depth,top,ground):
    yield from balcony(depth)
    for z in (2,4):
        yield 'sill',block(-5,5,0,.7,z-.32,z+.32)
    for x in STATIONS:
        yield 'joist',block(x-.3,x+.3,.7,1.3,.4,5)
        for z in (-4,-2,2,4):
            if x==0 and z==-4:
                yield 'lintel',block(-1.71,1.71,4.8,6,-4.29,-3.71)
                continue
            yield 'post',block(x-.29,x+.29,1.5,6,z-.29,z+.29)
    for j in range(40):
        x = -5+j*.25
        if not ground and 2.5<=x<3.75:
            yield 'board',block(x,x+.25,1.3,1.5,-depth,-1.55)
            yield 'board',block(x,x+.25,1.3,1.5,1.65,5)
        else:
            yield 'board',block(x,x+.25,1.3,1.5,-depth,5)
    if not ground:
        for j in range(20):
            yield 'tread',block(2.5,3.7,-4.8+.3*j,-4.5+.3*j,-1.55+j*.16,-1.39+j*.16)
    else:
        for j in range(6):
            yield 'tread',block(-1,1,0,.25*(j+1),-depth-3+.5*j,-depth-2.5+.5*j)
    for turn in range(4):
        def wall():
            for j in range(15):
                h = 1.5+.3*j
                for i in range(-4,4):
                    if turn==0 and i in (-1,0) and j<11: continue
                    if 5<=j<11 and i in (-3,2): continue
                    yield ('honey','bark','honey','beam')[(i+j)%4],block(i,i+1,h,h+.3,-4.55,-4.3)
        yield from place(wall(),0,0,turn)
    for i in range(41):
        x = -5+.25*i
        if ground and abs(x)<1: continue
        yield 'sun' if i%4==0 else 'red',block(x-.07,x+.07,1.5,2.8,-depth,.18-depth)
    for a,b in ([(-5.1,-1),(1,5.1)] if ground else [(-5.1,5.1)]):
        yield 'sill',block(a,b,2.8,3,-depth,.2-depth)
    for s in (-1,1):
        for j in range(12):
            z = -depth+.25+(depth-4.8)*j/12
            yield 'red',block(4.9*s-.08,4.9*s+.08,1.5,2.8,z,z+.08)
        yield 'sill',block(4.9*s-.12,4.9*s+.12,2.8,3,.2-depth,-4.55)
    yield 'rug',block(-3,2,1.5,1.55,-1.7,1.7)
    for i in range(17):
        for z in (-1.5,1.5):
            x = -3+i*.29
            yield 'sun' if i%2 else 'red',block(x,x+.27,1.55,1.57,z-.12,z+.12)
    for z in (-1,1):
        yield 'bench',block(-2.6,1.7,1.57,2.1,z-.28,z+.28)
    yield 'board',block(-2,1,2.42,2.6,-.45,.45)
    for x in (-1.7,.7):
        yield 'leg',block(x-.14,x+.14,1.55,2.42,-.3,.3)
    if top:
        for turn in range(4):
            def crown():
                for i in range(-4,5):
                    m = block(i-.22,i+.22,6,9,4.25,4.75)
                    _,y,z = m.vertices.T
                    y[y>8] = 11-.62*z[y>8]
                    yield 'post',m
                yield 'sill',block(-4.25,4.25,6,6.35,3.8,4.25)
            yield from place(crown(),0,0,turn)
        for role,m in roof():
            yield role,m.apply_translation([0,3,0])


def members():
    for row in range(3):
        z = 20*row
        yield 'rock',block(-38,38,-4,5*row,z-11,z+9)
        for col in (-1,0,1):
            levels = 4+row+(2 if not col else (row+col+1)//3)
            for n in range(levels):
                depth = 5.5+.75*max(0,n-levels+4)
                for role,m in place(floor(depth,n==levels-1,n==0),23*col,z):
                    yield role,m.apply_translation([0,5*row+6*n,0])
