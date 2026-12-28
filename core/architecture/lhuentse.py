"""Lhuentse-inspired Himalayan prayer terraces, Y up. Invented fork-tail joint."""
from .bonsho import rod
from .kigumi import block
from .woolhall import cut_stock


def fork_tail():
    """Drop two toothed courses over twin horns, then drive one cross-lock."""
    xs = [-.4,-.3,-.12,.12,.3,.4]
    ys = [0,.5,.66,1,1.16,1.5,1.64,1.82]
    for layer,role in enumerate(('fork','step','beak')):
        zs = [-1.6-layer,-.8,-.36,.5,.94,1.6,1.74,1.94,2.08,2.6]
        def keep(i,j,k):
            if i in (1,3) and 5<=k<=7:
                return layer==0 and (j,k)!=(5,6)
            # Shoulders alternate sides of the wall line at successive beds.
            owner = (0,1,1,2,2,3,3)[j]
            return owner-((j,k) in ((1,1),(3,3)))==layer
        m = cut_stock(xs,ys,zs,keep)
        x,y,z = m.vertices.T
        tip = z==zs[0]
        z[tip] += .6*(.5*(layer+1)-y[tip])
        yield role,m
    yield 'kusabi',block(-.5,.5,1.5,1.64,1.74,1.94)


def gallery():
    for x in range(-9,10,3):
        for role,m in fork_tail():
            yield role,m.apply_translation([x,0,0])
        yield 'red',block(x-.19,x+.19,1.8,5.55,-3.44,-3.06)
        for j in range(3):
            w = .32+.19*j
            yield 'gold' if j==1 else 'jade',block(x-w,x+w,5.55+.15*j,5.7+.15*j,-3.5,-3)
        if x==9:
            continue
        for j in range(4):
            u = x+.54+.64*j
            yield 'spindle',rod([u,1.8,-3.25],[u,3.56,-3.25],.055)
            yield 'wheel',rod([u,2.05,-3.25],[u,3.31,-3.25],.28)
            for h in (2.09,2.61,3.19):
                yield 'gold',rod([u,h,-3.25],[u,h+.08,-3.25],.29)
        yield 'jade',block(x+.19,x+2.81,3.56,3.74,-3.41,-3.09)
        for j in range(13):
            u = x+.22+.2*j
            yield 'renji',block(u,u+.09,4.62,5.55,-3.32,-3.18)
        yield 'gold',block(x+.19,x+2.81,4.5,4.62,-3.38,-3.12)
    for j in range(12):
        yield 'board',block(-9.6,9.6,1.5,1.8,-3.6+j*.3,-3.3+j*.3)
    yield 'red',block(-9.6,9.6,6,6.5,-3.55,-2.95)


def canopy(r,h):
    # Four trapezoidal shake fields finish against a square gilded curb.
    for side in range(4):
        for i in range(4*r):
            for j in range(r-1):
                m = block(i,i+1,0,.13,j,j+1)
                x,y,z = m.vertices.T
                x[:] = (x/(2*r)-1)*(r-z)
                y += h+.36*z
                z -= r
                for _ in range(side):
                    x[:],z[:] = -z,x.copy()
                yield 'shake',m
    yield 'gold',block(-1,1,h+.36*(r-1),h+.36*r,-1,1)


def hall(levels):
    for n in range(levels):
        y = n*6
        for role,m in gallery():
            yield role,m.apply_translation([0,y,-6])
        for z in (-5,0,6):
            for x in range(-9,10,3):
                yield 'post',block(x-.28,x+.28,y-(4.2 if n else 4.5),y-.5,z-.28,z+.28)
            yield 'tie',block(-9.5,9.5,y-.5,y,z-.32,z+.32)
        # Leave access pockets for the cotters and proud horns.
        for j in range(40):
            if 4<=j<7:
                for x in range(-9,9,3):
                    yield 'board',block(x+.52,x+2.48,y+1.5,y+1.8,-6+.32*j,-5.68+.32*j)
                continue
            yield 'board',block(-9.5,9.5,y+1.5,y+1.8,-6+.32*j,-5.68+.32*j)
        for x in range(-9,10,3):
            yield 'joist',block(x-.24,x+.24,y,y+1.5,-3.4,6.8)
        for x in (-9.5,9.5):
            yield 'plaster',block(x-.22,x+.22,y-4.5,y+.8,-6,7)
            yield 'red',block(x-.28,x+.28,y+.8,y+1.5,-6,7)
        yield 'plaster',block(-9.28,9.28,y-4.5,y+1.5,6.4,7)
        if not n:
            yield 'plaster',block(-9.28,9.28,y-4.5,y,-6,-5.4)
    h = levels*6
    for x in range(-9,10,3):
        for z in (-5,0,6):
            yield 'post',block(x-.28,x+.28,h-4.2,h,z-.28,z+.28)
        yield 'tie',block(x-.25,x+.25,h,h+.5,-10.4,8.4)
    for s in (-1,1):
        for j in (2,6,9):
            t = h+.5+.36*(12-j)
            yield 'beam',block(-9.4,9.4,h+.5,h+.8,s*j-1.19,s*j-.81)
            for x in range(-j,j+1,j):
                yield 'strut',block(x-.16,x+.16,h+.8,t,s*j-1.16,s*j-.84)
            yield 'plate',block(-j,j,t,t+.18,s*j-1.25,s*j-.75)
    for role,m in canopy(12,h+.68):
        yield role,m.apply_translation([0,0,-1])
    for s in (-1,1):
        for t in (-1,1):
            yield 'red',block(s*.8-.15,s*.8+.15,h+5,h+8,t*.8-1.15,t*.8-.85)
    for role,m in canopy(4,h+7.8):
        yield role,m.apply_translation([0,0,-1])
    yield 'gold',rod([0,h+9.24,-1],[0,h+12,-1],.24)


def members():
    for i in range(-3,4):
        x,z = i*26,-6*abs(i)
        base = 24+z
        for j in range(13):
            a = x-13+2*j
            yield 'ishi',block(a,a+2,0,base-4.5,z-6.5-(j*7+i)%5*.38,12)
        for role,m in hall(6 if not i else 4-abs(i)//2):
            yield role,m.apply_translation([x,base,z])
