"""Herdburg: three Eltz roasting courts under one knights’ hall."""
from collections import Counter
from math import sin, cos, pi
from .historic import hull
from .kasse import LINE, Z
from .muenzhaus import masonry, SIDES


def feast(c, X, Y, N, roof):
    wall, floor, block = masonry(c,X,Y,N,'herdburg')
    for i in range(7):
        wall(663,Z+6.5+i,26,1,0,22.8,[(6*j,5,0,15,.65,f'brook:{i}:{j}') for j in SIDES],role='curtain')
    floor(663,Z+8,26,4,22.8,23.2)
    wall(663,Z+6.22,26,.44,23.2,24.3,role='dress')
    floor(651,Z+11.5,2,3,22.8,23.2)
    for i in range(50):
        x,h = 652.2+.4*i,23.38+.18*i
        wall(x,Z+11.5,.4,3,22.8,h-.18,axis='z',role='tower')
        for j in SIDES:
            block('stair',x,Z+11.5+.75*j,.4,1.5,h-.18,h,service=('step',i,j))
            for q in range(2):
                block('dress',x,Z+11.5+1.37*j,.4,.26,h+.5*q,h+.5*q+.5)
    for i in range(4):
        wall(672.5+i,Z+11.5,1,3,22.8,31.8,axis='z',role='tower')
    floor(674,Z+11.5,4,3,31.8,32.2)

    for i in range(20):
        wall(694,Z+5.5+i,36,1,0,22.8,[(12*k,4.65,0,14,.60,f'root:{i}:{k}') for k in (-1,0,1)],role='tuf')
    floor(694,Z+15,36,20,22.8,23.2)
    floor(694,Z+12,36,14,31.8,32.2,[(706,710,Z+7,Z+11)])
    for i in range(4):
        x = (676.5,688,700,711.5)[i]
        wall(x,Z+12,1,12,23.2,31.8,[(4,1.48,23.2,27,.5,f'pass:{i}')] if i<3 else [],'z')
    for j in SIDES:
        wall(694,Z+12+6.5*j,36,1,32.2,43,[(3*i,1.04,34,40,.4,f'light:{i}:{j}') for i in range(-5,6)])
        wall(694+17.5*j,Z+12,1,12,32.2,43,[(.5,1.84,32.2 if j<0 else 35,39,.64,f'porch:{j}')],'z')
    roof(676,712,-LINE-19,-LINE-5,34.2,46,hip=.24)
    for k in range(3):
        x = 682+12*k
        wall(x,Z+5.5,12,1,23.2,31.8,[(3*j,1,25,29,.44,f'louvre:{k}:{j}') for j in (-1,0,1)])
        wall(x,Z+18.5,12,1,23.2,31.8,[(0,2.6,23.2,26.6,.62,f'mouth:{k}')])
        for j in SIDES:
            wall(x+3.5*j,Z+21.5,1,5,23.2,28.2,axis='z',role='tower')
            wall(x+3.5*j,Z+13,1,4,23.2,24,axis='z',role='dress')
            block('basalt',x+3.5*j,Z+13,1.2,4,24,24.2)
            block('press_iron',x+j*2,Z+20,.2,.3,23.2,25)
        block('press_iron',x,Z+20,4.6,.15,24.7,24.85,service=('spit',k))
        wall(x,Z+24,8,1,23.2,28.2,role='tower')
        # Hollow corbel courses contract above the spit, then wander around
        # a full turn to shed sparks before the three unequal chimney pots.
        for i in range(54+6*k):
            h = 28.2+.5*i
            a = max(0,min(36,i-12))*pi/18
            u,v = x+1.45*sin(a),Z+21.75+.75*(1-cos(a))
            w,d = max(2.6,8-.45*i),max(2.6,5.5-.24*i)
            for j in SIDES:
                for q in range(5):
                    block('tower',u+(q-2)*w/5,v+j*(d-.65)/2,w/5,.65,h,h+.5,service=('flue',k,i,j,q))
                    block('dress',u+j*(w-.65)/2,v+(q-2)*(d-1.3)/5,.65,(d-1.3)/5,h,h+.5,service=('return',k,i,j,q))
    for i in range(18):
        x = 680+1.32*i
        block('tower',x,Z+13,1,1.6,32.2,33)
        block('dress',x,Z+13,1.32,2,33,33.22,service=('board',i))
        for j in SIDES:
            block('framing',x,Z+13+2*j,1,.9,32.2,32.74)
            block('pinnacle',x,Z+13+2.42*j,1,.14,32.74,34)
            block('basalt',x,Z+13+.64*j,.65,.56,33.22,33.28)

    # Two ropes straddle the serving cage. Each wraps a half sheave in
    # the vertical X-Y plane and returns to a suspended basalt weight.
    for j in SIDES:
        z = Z+9+j
        for x in (706.25,709.75):
            for i in range(24):
                block('tower',x,z,.36,.4,23.2+.75*i,23.95+.75*i)
        block('framing',708,z,3.9,.45,41.2,41.6)
        block('press_iron',708,z,.2,.2,39,41.2)
        for i in range(24):
            pts = [(X(708+r*cos(a)),Y(30.2+r*sin(a)),N(-LINE-9-j+b))
                   for a in (pi*i/12,pi*(i+1)/12) for r in (.14,1) for b in (-.15,.15)]
            c.mesh('press_iron',hull(pts),service=('sheave',j,i))
        for i in range(6):
            block('press_iron',707,z,.08,.08,27+2*i,29+2*i,service=('rope',j,i))
        block('press_iron',709,z,.08,.08,36,39,service=('tail',j))
        block('basalt',709,z,.65,.65,34,36,service=('weight',j))
        for x in (706.65,708.35):
            block('framing',x,z,.13,.14,23.5,26.8)
        block('framing',707.5,z,1.84,.15,26.8,27)
    for i in range(4):
        block('dress',707.5,Z+8.1+.6*i,2,.6,23.2,23.5,service=('tray',i))


def mark(p):
    a = p.parameters
    return ('key',a['opening_id']) if a.get('herdburg') and a.get('keystone') else a.get('service')


def intact(parts):
    tags = Counter(t for p in parts if (t:=mark(p)))
    return all(n==1 for n in tags.values()) and Counter(t[0] for t in tags)==dict(
        key=113,step=100,spit=3,flue=1800,**{'return':1800},board=18,sheave=48,rope=12,tail=2,weight=2,tray=4)


def route():
    for i in range(119):
        yield 646+.5*i,LINE+8,23.2
    for k in range(3):
        for i in range(24):
            yield 682+12*k,LINE+8+.5*i,23.2
    for i in range(8):
        yield 651,LINE+8+.5*i,23.2
    for i in range(50):
        for j in SIDES:
            yield 652.2+.4*i,LINE+11.5+.6*j,23.38+.18*i
    for i in range(13):
        yield 672.2+.5*i,LINE+11.5,32.2
    for i in range(6):
        yield 678,LINE+11.5-.5*i,32.2
    for i in range(56):
        yield 678+.5*i,LINE+9,32.2
