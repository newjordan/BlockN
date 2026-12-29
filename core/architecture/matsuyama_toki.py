"""Matsuyama Toki — speculative hilltop meridian observatory. Metres, Y up."""
from math import pi, sin, cos
from .garan import place
from .woolhall import block, cut_stock

STATIONS = [(x, 14-abs(x)/4) for x in range(-44,45,22)]


def mast(p=.85):
    """Three staggered fingers across X; two flush drifts across all fingers."""
    ys = [0,26.5,28-p-.1,28-p+.1,27.7,28.3,28+p-.1,28+p+.1,29.5,39]
    for low,name in enumerate(('topmast','heel')):
        def keep(i,j,k):
            return (j<(8,4,1)[i])==bool(low) and not (j in (2,6) and k==1)
        yield name,cut_stock([-.6,-.2,.2,.6],ys,[-.6,-.1,.1,.6],keep)
    for y in (28-p,28+p):
        yield 'drift',block(-.6,.6,y-.1,y+.1,-.1,.1)


def face(h,w,inner,entry):
    for i in range(-w+2,w,4):
        z = w-2
        yield 'red',block(i-.24,i+.24,h,h+5,z-.24,z+.24)
        for j in range(4):
            a,b = h+5+j*.25,.38+.31*j
            yield 'gold' if j%2 else 'red',block(i-b,i+b,a,a+.25,z-b*.48,z+b*.48)
        if i==z or (entry and i in (-4,0)):
            continue
        for j in range(1,20):
            x = i+j*.2
            yield 'renji',block(x-.036,x+.036,h,h+1.22,z-.06,z+.06)
        yield 'seat',block(i+.45,i+3.55,h,h+.52,z-1.6,z-.95)
        yield 'amber',block(i+1.64,i+2.36,h+4,h+5.36,z-.36,z+.36)
        yield 'ink',block(i+1.94,i+2.06,h+5.36,h+6,z-.06,z+.06)
    for a,b in ([(-z,-4),(4,z)] if entry else [(-z,z)]):
        yield 'red',block(a,b,h+1.22,h+1.36,z-.1,z+.1)
    yield 'lintel',block(-z-.4,z+.4,h+6,h+6.4,z-.32,z+.32)
    for i in range(-z,z+1):
        height = 3*((w-z)/(w-inner))**1.8+.89*(i/z)**8
        yield 'red',block(i-.1,i+.1,h+6.4,h+6.4+height,z-.14,z+.14)
    for layer,n in [('kawara',48),('taruki',24)]:
        for j in range(18):
            a = inner+(w-inner)*j/18
            for i in range(n):
                tile = layer=='kawara'
                m = block(2*i/n-1,2*(i+1)/n-1 if tile else (2*i+.62)/n-1,
                          0 if tile else -.28,.12 if tile else 0,a,a+(w-inner)/18)
                x,y,r = m.vertices.T
                y += h+6.4+3*((w-r)/(w-inner))**1.8+.89*x**8
                x *= r
                yield layer,m


def tower():
    yield from mast()
    for h,w,inner in [(0,10,5.7),(9.4,6,.66)]:
        if h:
            for x in (-4,4):
                yield 'pier',block(x-.28,x+.28,0,h-.8,-.28,.28)
                for z in (-4,4):
                    yield 'pier',block(x-.28,x+.28,0,h-.8,z-.28,z+.28)
                yield 'tie',block(x-.32,x+.32,h-.8,h-.24,-5.5,5.5)
            for i in range(-22,22):
                for a,b in ([(-5.5,-.6),(.6,5.5)] if -3<=i<3 else [(-5.5,5.5)]):
                    yield 'board',block(i/4,i/4+.25,h-.24,h,a,b)
        for k in range(4):
            yield from place(face(h,w,inner,k==2 and not h),0,0,k)
    yield 'gold',block(-.84,.84,39,39.6,-.84,.84)


def signal():
    """Open poles: even the narrowest latitude clears the square scarf."""
    for j in range(16):
        for i in range(32):
            m = block(0,1,0,1,-.13,0)
            for v in m.vertices:
                a,b = (i+v[0])*pi/16,(j+v[1]-8)*1.2/8
                r = (3.6+v[2])*cos(b)
                v[:] = r*sin(a),34+(3.6+v[2])*sin(b),r*cos(a)
            yield ('start' if not i+j else 'gold' if j in (0,7,8,15) or i%8==0 else 'coral'),m


    for k in range(4):
        yield from place([('shoe',block(-.81,.65,33.48,34.52,.65,.81)),
                          ('spoke',block(-.1,.1,33.88,34.12,.81,3.5))],0,0,k)


def action():
    for x,h in STATIONS:
        for r,m in signal():
            yield r,m.apply_translation([x,h,0])


def members():
    for x,h in STATIONS:
        for i in range(int(h*2)):
            for j in range(11):
                yield 'ishi',block(x-11+2*j,x-9+2*j,i/2,i/2+.5,-12,12)
        for j in range(round(h*6)):
            yield 'tread',block(x-3,x+3,0,h-j/6,-12-.32*(j+1),-12-.32*j)
        for r,m in tower():
            yield r,m.apply_translation([x,h,0])
    yield from action()
