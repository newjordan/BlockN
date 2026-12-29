"""Huế Nhạc — imagined Vietnamese court music theatre on a lotus pond. Y up."""
import numpy as np
from math import pi, sin, cos
from .akita import rod
from .garan import slope
from .woolhall import block, cut_stock, brace


def scarf(w=.12):
    """One continuous tie, outboard jacks dropped over hooked seats, transverse dogs."""
    if not .07 <= w <= .16:
        raise ValueError('dog half width')
    stations = [6.5,7,7.5,8-w,8+w,8.5,9,9.5]
    levels = [0,.32,.5-w,.5,.5+w,.68,1]
    # Deep end teeth prevent longitudinal withdrawal even before pinning.
    profile = [1,5,3,3,3,1,5]
    def bed(i,j):
        return j < profile[i]
    def hole(i,j):
        return i==3 and j in (2,3)
    xs = [-x for x in reversed(stations)]+stations
    def tie(i,j,k):
        a = abs(i-7)-1
        return i==7 or (bed(a,j) and not hole(a,j))
    yield 'tie',cut_stock(xs,levels,[-.4,.4],tie)
    for s in (-1,1):
        jack = cut_stock(stations+[16],levels,[-.4,.4],
                         lambda i,j,k: i==7 or not (bed(i,j) or hole(i,j)))
        if s<0:
            jack.apply_scale([-1,1,-1])
        yield 'jack',jack
        yield 'dog',block(s*8-w,s*8+w,.5-w,.5+w,-.62,.62)


def bent(h):
    for role,m in scarf():
        yield role,m.apply_translation([0,h,0])
    yield 'queen',block(-.32,.32,h+7,h+9,-.3,.3)
    for s in (-1,1):
        for a in (8,14):
            x = s*a
            yield 'ishi',block(x-.76,x+.76,0,2.5,-.76,.76)
            yield 'lacquer',block(x-.4,x+.4,2.5,h-1,-.4,.4)
            for j in range(5):
                d = .46+.12*j
                yield ('gold','jade')[j%2],block(x-d,x+d,h-1+.2*j,h-.8+.2*j,-d,d)
        for j in range(3):
            y = h+1+j*2
            x = s*(11-4*j)
            yield 'queen',block(x-.3,x+.3,y,y+1.5,-.3,.3)
            yield 'gold',brace(x-.43*s,y,0,-s*1.75,1.5)
            a = abs(x)+1
            yield 'collar',block(min(0,s*a),max(0,s*a),y+1.5,y+2,-.36,.36)
        for j in range(8):
            a,b = sorted([s*j*2,s*(j+1)*2])
            yield slope('gilt',a,b,-.26,.26,lambda x,z:h+9-.5*abs(x),.4)


def roof(h):
    def line(x,z):
        return h+9.4-.5*abs(x)+.63*np.maximum(0,abs(z)-32)**2*(.35+.65*abs(x)/16)
    for j in range(-34,34):
        for i in range(-32,32):
            a,b = i/2,(i+1)/2
            tone = 'jade' if i in (-32,-29,28,31) else ('amber','clay')[i%2]
            yield slope(tone,a,b,j,j+1,line,.16)
            yield slope('roll',a,a+.09,j,j+1,lambda x,z:line(x,z)+.16,.09)
        yield slope('ridge',-.23,.23,j,j+1,lambda x,z:line(0,z)+.16,.65)
        for s in (-1,1):
            x = s*16
            yield slope('gold',x-.1,x+.1,j,j+1,lambda u,z:line(x,z)-.4,.56)
    for s in (-1,1):
        for i in range(16):
            z = s*(32+i*.25)
            y = h+10.2+.018*i*i
            yield 'gold',block(-.24,.24,y,y+.78,z-.14,z+.14)


def hall(h):
    for z in range(-32,33,4):
        for role,m in bent(h):
            yield role,m.apply_translation([0,0,z])
    for x in (-14,-8,8,14):
        yield 'sill',block(x-.29,x+.29,1.55,2,-33,33)
    for j in range(-66,66):
        yield 'board',block(-15,15,2,2.2,j/2,(j+1)/2)
    for s in (-1,1):
        for j in range(-32,32):
            x = s*14
            for k in range(5):
                yield 'gold' if k==2 else 'lacquer',block(x-.08,x+.08,2.2,3.45,j+.2*k,j+.2*k+.09)
            yield 'jade',block(x-.17,x+.17,3.45,3.62,j,j+1)
    yield from roof(h)


def lotus(x,z):
    for j in range(10):
        m = block(.05,.84,.02,.15,-.1,.1)
        a,y,b = m.vertices.T
        b *= 3*a
        y += a*(.4+.3*(j%2))
        t = j*pi/5
        m.vertices[:,[0,2]] = m.vertices[:,[0,2]] @ [[cos(t),sin(t)],[-sin(t),cos(t)]]
        yield 'pink' if j%2 else 'ivory',m.apply_translation([x,0,z])
    yield 'gold',block(x-.17,x+.17,0,.55,z-.17,z+.17)


def members():
    yield 'pond',block(-58,58,-1,0,-48,42)
    for x in (-32,0,32):
        for role,m in hall(10 if x else 18):
            yield role,m.apply_translation([x,0,0])
        for i in range(11):
            yield 'tread',block(x-5,x+5,0,2.2-.2*i,-33.5-.5*i,-33-.5*i)
        for s in (-1,1):
            for i in range(6):
                yield from lotus(x+s*(6+1.72*i),-38+2*sin(i))
        for j in range(38):
            z = -30+j
            for side in (-1,1):
                a,b = sorted([side*1.1,side*7])
                y = 2.2+.09*(37-j)
                yield 'seat',block(x+a,x+b,y,y+.22,z,z+.5)
                for u in (2,6):
                    p = x+side*u
                    yield 'sill',block(p-.1,p+.1,2.2,y+.01,z+.1,z+.4)
    for j in range(12):
        yield 'lacquer',block(-7,7,2.2,3.4,12+j,13+j)
    # Graduated bronze gong chime on the rear dais.
    for i in range(-8,9):
        x = i*.78
        yield 'jade',block(x-.36,x+.36,3.4,8.5,22,22.2)
        y = 5+.13*(i+8)
        yield 'gold',rod([x,y,21.84],[x,y,22],.37-.009*(i+8))
        yield 'clay',rod([x,y,21.74],[x,y,21.84],.09)
