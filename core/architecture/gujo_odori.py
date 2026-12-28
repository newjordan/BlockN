"""Gujō Odori river theatre study. Two processions exchange banks three times; Y up, m."""
from math import cos, sin, pi
from .garan import place
from .kigumi import block, sori, tokyo, wedged_bent
from .woolhall import cut_stock


def scarf():
    """Opposite splayed shoulders with a through drift straddling the lap line."""
    x = [-1.5,-.52,-.08,.08,.52,1.5]
    y = [0,.09,.15,.21,.3]
    for left in (True,False):
        m = cut_stock(x,y,[-.13,.13],lambda i,j,k:
                      (i < (4 if j<2 else 1)) == left and not (i==2 and j in (1,2)))
        a,b,c = m.vertices.T
        lip = abs(a)==.52
        a[lip] += (a[lip]/.52)*.94*(b[lip]-.15)
        key = a==.08
        a[key] += .22*c[key]
        yield 'heel' if left else 'nose',m
    m = block(-.08,.08,.09,.21,-.21,.21)
    a,b,c = m.vertices.T
    a[a>0] += .22*c[a>0]
    yield 'drift',m


def path(i,s):
    t = i/48
    return 6+9*sin(pi*t)**2+4*s*sin(3*pi*t),10*s*cos(3*pi*t)


def bay():
    for j in range(12):
        yield 'tread',block(j/4,j/4+.25,-.16,0,-2.5,2.5)
    for z in (-2,0,2):
        yield 'girder',block(0,3,-.65,-.16,z-.16,z+.16)
    for s in (-1,1):
        z = s*2.3
        for j in range(10):
            x = .15+.3*j
            w = .09 if not j else .037
            yield 'upright',block(x-w,x+w,0,1.1,z-w,z+w)
        for role,m in scarf():
            yield role,m.apply_translation([1.5,1.1,z])


def bridge(s):
    stock = list(bay())
    for i in range(49):
        h,z = path(i,s)
        x = 3*i-72
        if abs(z)>3:
            for d in (-2,2):
                yield 'ishi',block(x-.55,x+.55,-1,.36,z+d-.55,z+d+.55)
                yield 'pile',block(x-.28,x+.28,.36,h-1.1,z+d-.28,z+d+.28)
            # Two bevels follow the incoming and outgoing girder soffits.
            for d in (-1,1):
                if 0<=i+d<=48:
                    m = block(*sorted((0,d*.24)),h-1.1,h-.65,z-2.8,z+2.8)
                    top = m.vertices[:,1]>h-.9
                    m.vertices[top,1] += abs(m.vertices[top,0])*(path(i+d,s)[0]-h)/3
                    yield 'cap',m.apply_translation([x,0,0])
        if i==48:
            break
        top,end = path(i+1,s)
        for role,part in stock:
            m = part.copy()
            t = m.vertices[:,0]/3
            m.vertices[:,1] += h+t*(top-h)
            m.vertices[:,2] += z+t*(end-z)
            yield role,m.apply_translation([x,0,0])


def stand(head):
    yield 'ishi',block(-15,15,-1,1,-10,10)
    for j in range(16):
        z,h = j-8,1.45+.45*j
        for i in range(-15,15,3):
            yield 'riser',block(i,i+3,1,h-.15,z,z+.16)
            yield 'board',block(i,i+3,h-.15,h,z,z+1)
            if i in (-9,6):
                yield 'tread',block(i,i+3,h,h+.225,z+.5,z+1)
            else:
                for d in (.35,2.65):
                    yield 'leg',block(i+d-.08,i+d+.08,h,h+.35,z+.5,z+.85)
                yield 'bench',block(i,i+3,h+.35,h+.46,z+.45,z+.9)
    for x in range(-15,16,3):
        yield from place(wedged_bent(9,0,1,head),x,0,1)
        for s in (-1,1):
            yield from tokyo(x,head,s*9,s)
            yield 'fly',block(x-.12,x+.12,head+.46,head+.65,*sorted((s*9.84,s*11)))
            yield 'cord',block(x-.03,x+.03,head-2,head+.46,s*10-.03,s*10+.03)
            for j in range(9):
                r = .32+.26*sin(pi*j/8)
                y = head-3.8+j*.2
                yield 'paper' if j%4 else 'band',block(x-r,x+r,y,y+.2,s*10-r,s*10+r)
    for s in (-1,1):
        yield 'plate',block(-16,16,head+.65,head+.95,s*10.5-.5,s*10.5+.5)
    yield from sori(16,11,10.5,6,head+.95,14)
    yield 'ridge',block(-5.5,5.5,head+6.95,head+7.55,-.5,.5)


def members():
    yield 'river',block(-73,73,-1.4,-1,-18,18)
    for s in (-1,1):
        yield from bridge(s)
        for i in range(-2,3):
            yield from place(stand(13+5*(2-abs(i))),33*i,s*28,0 if s>0 else 2)
        for q in (-1,1):
            for j in range(30):
                x = 72+j*.34
                yield 'tread',block(*sorted((q*x,q*(x+.34))),-1,6-.2*j,s*10-2.5,s*10+2.5)
