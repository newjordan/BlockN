"""Echigo winter ascent. Imagined rotating picture lanterns; metres Y up."""
from math import tan, tau
from .chichibu import roundwood, spin
from .garan import place
from .nagahama import roof, SIGNS
from .woolhall import block, cut_stock

STATIONS = [(2.4*i,12*i-48) for i in range(9)]


def bent():
    """Continuous jambs; two blade ties locked by fore-and-aft oak pins."""
    z = [-.36,-.18,.18,.36]
    xs = [-4.8]
    ys = [0]
    for h in (5.4,13.6):
        ys.extend(h+d for d in (-.4,-.08,.08,.4))
    for x in (-4,4):
        grid = [x+d for d in (-.36,-.08,.08,.36)]
        xs.extend(grid)
        yield 'jamb',cut_stock(grid,ys+[14.6],z,lambda i,j,k:
            not (j%4 and (k==1 or j%4==2 and i==1)))
        for h in (5.4,13.6):
            yield 'pin',block(x-.08,x+.08,h-.08,h+.08,-.5,.5)
    for j in (1,5):
        yield 'blade',cut_stock(xs+[4.8],ys[j:j+4],z[1:3],lambda i,j,k:
            j!=1 or i not in (2,6))
    yield 'spindle',roundwood(.27,7.4,0,5.8,0)
    yield 'thrust',roundwood(.68,.2,0,5.8,0,.27)


def drum():
    yield 'sleeve',roundwood(.44,7,0,6,0,.28)
    for h in (6,12.8):
        yield 'wheel',roundwood(3.1,.2,0,h,0,.44)
    w = 3*tan(tau/48)
    for i in range(24):
        rot = spin(i*tau/24)
        yield 'stile',block(-w,-w+.07,6.2,12.8,2.94,3).apply_transform(rot)
        for j in range(11):
            h = 6.2+.6*j
            # Stepped double wave in illuminated washi.
            d = abs(i%12-6)
            role = 'indigo' if j<d else 'scarlet' if j in (d,d+3) else 'amber'
            yield role,block(-w+.07,w,h,h+.55,2.96,3).apply_transform(rot)
            yield 'lath',block(-w+.07,w,h+.55,h+.6,2.94,3).apply_transform(rot)


def seats(x,offset,width,base,rise,n,level):
    # Match each packer to the piecewise linear underside of a taruki.
    def underside(u):
        q = abs(u-x+offset)*n/width
        i = int(q)
        return base-.28+rise*((1-q+i)*(1-i/n)**1.55+(q-i)*(1-(i+1)/n)**1.55)
    for j in range(9):
        z = -5+1.25*j
        m = block(x-.06,x+.06,level,level+1,z-.1,z+.1)
        for v in m.vertices:
            if v[1]>level:
                v[1] = underside(v[0])+.6*(v[2]/6)**8
        yield 'packer',m


def station(last):
    yield from bent()
    for i in range(12):
        yield 'board',block(-5,5,-.24,0,-6+i*.5,-5.5+i*.5)
    for i in range(12):
        h = 0 if last else .2*(i+1)
        yield 'tread',block(-5,5,-.24,h,i*.5,i*.5+.5)
    yield 'ishi',block(-5,5,-22,-.24,-6,6)
    for r,m in roof(6,6,14.6,4,20,30):
        if r=='kawara':
            yield 'snow',m.copy().apply_translation([0,.11,0])
        yield r,m
    for s in SIGNS:
        x = 4*s
        yield 'plate',block(x-.36,x+.36,14.6,14.86,-6,6)
        yield from seats(x,x,6,14.6,4,20,14.86)
        for z in (-5,5):
            yield 'post',block(x-.23,x+.23,0 if z<0 or last else 2.4,14.6,z-.23,z+.23)
            yield 'tie',block(min(x,0),max(x,0),14.22,14.6,z-.18,z+.18)
        for h in (4.5,9,13):
            for a,b in [(-4.77,-.36),(.36,4.77)]:
                yield 'red',block(x-.15,x+.15,h,h+.22,a,b)
        # Snow gallery with outward-facing shoji and a low inner rail.
        a,b = sorted((5*s,14*s))
        yield 'ishi',block(a,b,-22,-.18,-6,6)
        for j in range(30):
            yield 'board',block(a,b,-.18,0,-6+.4*j,-5.6+.4*j)
        for j in range(4):
            for k in range(5):
                u,v = 9.5*s+1.85*(j-1.5),2.1*(k-2)
                yield 'mat',block(u-.9,u+.9,0,.06,v-1,v+1)
                yield 'seat',block(u-.45,u+.45,.06,.17,v-.45,v+.45)
        for u in (6*s,13*s):
            for z in (-5,0,5):
                yield 'red',block(u-.2,u+.2,0,5,z-.2,z+.2)
            yield 'plate',block(u-.2,u+.2,5,5.34,-6,6)
            yield from seats(u,u-9.5*s,4.5,5.6,2,10,5.34)
        for j in range(60):
            z = .2*j-6
            yield 'renji',block(13*s-.04,13*s+.04,0,5,z,z+.045)
            yield 'paper',block(13*s-.03,13*s+.03,0,5,z+.045,z+.2)
            yield 'rail',block(5.3*s-.04,5.3*s+.04,0,.98,z,z+.06)
        yield 'red',block(5.3*s-.1,5.3*s+.1,.98,1.13,-6,6)
        yield from place(roof(4.5,6,5.3,2,10,20),9.5*s,0)


def members():
    for h,z in STATIONS:
        for r,m in place(station(z==48),0,z):
            yield r,m.apply_translation([0,h,0])
    for h,z in STATIONS:
        for r,m in place(drum(),0,z):
            yield r,m.apply_translation([0,h,0])
