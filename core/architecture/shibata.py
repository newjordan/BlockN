"""Shibata-inspired three-fish turret. Metres Y up; two mirrored roof valleys."""
import numpy as np
from .garan import place
from .kigumi import block, solid, wedged_bent, tokyo, _U, _V, _W
from .tenshukaku import ishigaki, stair, walls, deck
from .woolhall import cut_stock, brace


def ridge_lock():
    """Shouldered T ridge: wedge bears against the back face and raked slot end."""
    xs = [-.32,-.14,.14,.32]
    ys = [-.36,-.21,-.09,.09,.21,.36]
    yield 'through',cut_stock([-8,*xs[1:3],8],ys,[-.32,.32],
                              lambda i,j,k: not (i==1 and 1<=j<=3))
    spur = cut_stock(xs,ys,[-.86,-.59,-.32,.32,7],lambda i,j,k:
                     k==3 or (i==1 and 1<=j<=3 and not (j==2 and k==1)))
    for role,m in [('spur',spur),('tusk',block(-.65,.65,-.09,.09,-.59,-.32))]:
        x,y,z = m.vertices.T
        rake = z==-.59
        z[rake] += .14*x[rake]
        yield role,m


def height(d):
    return 18.66+4.18*(1-d/5)**1.45


def tiles():
    # Parametrize by distance from ridge. At each station both front planes
    # stop exactly on x=+/-z; the back plane is uninterrupted.
    for j in range(40):
        for s in (-1,1):
            d = (j+_W)/8
            y = height(d)+.13*_V
            for i in range(48):
                u = (i+(_U if s==1 else 1-_U))/48
                yield 'kawara',solid(np.column_stack((8*s*(1-u),y,-d)))
                yield 'kawara',solid(np.column_stack((s*(d+(8-d)*u),y,d)))
                yield 'kawara',solid(np.column_stack((s*d,y,d+(7-d)*(1-u))))
    for s in (-1,1):
        for j in range(40):
            d = (j+(_W if s>0 else 1-_W))/8
            yield 'valley',solid(np.column_stack((s*(d+.2*_U-.1),height(d)-.28+.28*_V,d)))


def end(length):
    for j in range(40):
        for s in (-1,1):
            d = (j+(_U if s>0 else 1-_U))/8
            yield 'barge',solid(np.column_stack((s*d,height(d)-.34+.34*_V,length-.1+.2*_W)))
            if j<21:
                yield 'gable',solid(np.column_stack((s*d,18.52+(height(d)-18.52)*_V,length-2.08+.16*_W)))
    yield 'ridge',block(-.21,.21,22.84,23.32,.21,length+.2)
    for i in range(14):
        t = i/14
        r = .31-.19*t
        z = length-.65+.93*t*t
        yield 'shachi',block(-r,r,23.32+i*.12,23.44+i*.12,z-r,z+r)
    for s in (-1,1):
        yield 'shachi',brace(0,25,length+.17,.38*s,.43)


def skirt(a,b,y):
    for turn in range(4):
        w,h = (a,b) if turn%2==0 else (b,a)
        def face():
            for i in range(96):
                q = (i+_U)/48-1
                for j in range(18):
                    t = (j+_W)/18
                    yield 'kawara',solid(np.column_stack(((w-2+3.6*t)*q,
                        y+3.69+1.45*(1-t)**1.6+.32*q**8*t+.12*_V,h-2+3.6*t)))
                yield 'fascia',solid(np.column_stack(((w+1.6)*q,y+3.45+.32*q**8+.24*_V,h+1.45+.15*_W)))
        yield from place(face(),0,0,turn)


def members():
    yield from ishigaki()
    for x in (-2.5,2.5):
        yield 'shinbashira',block(x-.4,x+.4,3,18.52,-.4,.4)
    for k in range(3):
        a,b,y = 10-2*k,8-2*k,7+4*k
        yield from stair(y-4,(-1)**k)
        yield from deck(a+.2,b+.2,y,b+.2+2*bool(k))
        yield from walls(a,b,y,k+1)
        for z in (-b,-2.8,2.8,b):
            yield from wedged_bent(a,z,y,y+3.18)
            yield 'keta',block(-a-.2,a+.2,y+3.18,y+3.52,z-.2,z+.2)
            if not k:
                for x in (-10,-5,5,10):
                    yield 'foot',block(x-.22,x+.22,3,6.18,z-.2,z+.2)
                yield 'sleeper',block(-10.2,10.2,6.18,6.52,z-.2,z+.2)
        if k<2:
            yield from skirt(a,b,y)
        else:
            yield 'landing',block(-1.5,.1,y-.12,y,-2.4,2.4)
            for s in (-1,1):
                for x in range(-6,7):
                    yield from tokyo(x,17.78,s*b,s)
    for x in (-5,0,5):
        yield 'tie',block(x-.24,x+.24,18.52,18.64,-4.2,4.2)
        for z in ([-1,3.5] if not x else [-1]):
            yield 'strut',block(x-.21,x+.21,18.64,21.94,z-.21,z+.21)
            for s in (-1,1):
                if z>0:
                    yield from place([("knee",brace(0,19.42,0,s*1.66,2.52))],x,z,1)
                else:
                    yield "knee",brace(x,19.42,z,s*1.66,2.52)
    for role,m in ridge_lock():
        yield role,m.apply_translation([0,22.3,-1])
    for s in (-1,1):
        for i in range(32):
            x = s*(.125+i*.25)
            for j in range(10):
                d = (j+_W)*.5
                h = height(d)-.19+.19*_V
                yield "rafter",solid(np.column_stack((x-.1*_U,h,-1-d)))
                if abs(x)>=(j+1)*.5:
                    yield "rafter",solid(np.column_stack((x+.1*_U,h,d-1)))
                if (j+1)*.5<=abs(x)<7:
                    yield "jack",solid(np.column_stack((s*d,h,abs(x)-1-s*.1*_U)))
    yield from place(tiles(),0,-1)
    for turn in (0,1,3):
        yield from place(end(8 if turn else 7),0,-1,turn)
