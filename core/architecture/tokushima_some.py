"""Tokushima Some — imagined indigo guild, three banner naves. Y up, metres.
Ideal indexed chain drive; cloth represented by articulated dyed strips.
"""
import numpy as np
from .bonsho import rod
from .kigumi import sori, tokyo
from .mino import sleeve
from .woolhall import block, cut_stock


SITES = [(0,0,60),(-32,6,40),(32,6,40)]
LANES = tuple(i/2 for i in range(-21,22,6))
R = .1/np.sin(np.pi/20)
LOW = 1.6


def trestle(n, taper=.12):
    """Double journal standard. Mirrored wedges lock a through sole rail."""
    high = LOW+n*.2
    x = [-.28,-.15,.15,.28]
    y = [0,.32,.68,1.24,1.96,high-.36,high+.36,high+.65]
    z = [-.48,-.36,.36,.48]
    yield 'standard',cut_stock(x,y,z,lambda i,j,k: not (j==1 and i==1 or j in (3,5) and k==1))
    rail = cut_stock([-.15,-.08,.08,.15],y[1:3],[-1.6,-.66,-.48,.48,.66,1.6],
                     lambda i,j,k: i!=1 or k not in (1,3))
    for m in [rail,block(-.08,.08,.12,.98,-.66,-.48),block(-.08,.08,.12,.98,.48,.66)]:
        _,h,d = m.vertices.T
        mask = abs(d)==.66
        d[mask] += np.sign(d[mask])*taper*(h[mask]-.5)
        yield ('foot' if m is rail else 'wedge'),m
    for h in (LOW,high):
        yield 'journal',sleeve(.56,.185,.36,False,True).apply_translation([0,h,0])


def path(n,p):
    """Pitch pin centre, traversing two straight runs and two ten-tooth wraps."""
    p = np.asarray(p)%(2*n+20)
    a = np.clip(p-n,0,10)*np.pi/10
    b = np.clip(p-2*n-10,0,10)*np.pi/10
    y = LOW+.2*(np.minimum(p,n)-np.clip(p-n-10,0,n))+R*(np.sin(a)-np.sin(b))
    return y,R*(np.cos(b)-np.cos(a)-1)


def pose(n,p):
    y,z = path(n,p)
    h,d = path(n,p+1)
    return (y+h)/2,(z+d)/2,np.arctan2(d-z,h-y),np.hypot(d-z,h-y)/.2


def strip(j):
    for i,x in enumerate(LANES):
        w = .12*abs((j+2*i)%10-5)
        for sign in (-1,1):
            a,b = sorted((x+sign*(w+.04),x+sign*1.02))
            yield 'ai',block(a,b,-.099,.099,-.012,.012)
            c = x+sign*1.07
            yield 'link',block(c-.05,c+.05,-.098,.098,-.034,.034)
            yield 'pin',rod([c-.07,-.1,0],[c+.07,-.1,0],.026)
        yield 'resist',block(x-w-.04,x+w+.04,-.099,.099,-.012,.012)


def roller():
    yield 'shaft',rod([-12.5,0,0],[12.5,0,0],.18)
    for x in LANES:
        yield 'drum',sleeve(2,.18,.615).apply_translation([x,0,0])
        for s in (-1,1):
            c = x+s*1.07
            yield 'hub',sleeve(.1,.18,.55).apply_translation([c,0,0])
            for j in range(20):
                a = j*np.pi/10
                t = block(c-.045,c+.045,.545,.602,-.04,.04)
                t.apply_transform(turn(a))
                yield 'tooth',t


def turn(a):
    c,s = np.cos(a),np.sin(a)
    return [[1,0,0,0],[0,c,-s,0],[0,s,c,0],[0,0,0,1]]


def motion():
    for x,z,n in SITES:
        for j in range(-2,2*n+20):
            if j<0:
                y,d,a = LOW+(j+2)*.2*n,0,0
                parts = roller()
            else:
                y,d,a,_ = pose(n,j)
                parts = strip(j)
            for r,m in parts:
                yield r,m.apply_transform(turn(a)).apply_translation([x,y,z+d])


def nave(n):
    e = 4+.2*n
    yield 'plinth',block(-15,15,-1,-.18,-10,10)
    for i in range(100):
        x = -15+i*.3
        yield 'board',block(x,x+.3,-.18,0,-10,10)
    for x in range(-12,13,3):
        for r,m in trestle(n):
            yield r,m.apply_translation([x,0,0])
        yield 'beam',block(x-.21,x+.21,e,e+.45,-7,7)
        yield 'king',block(x-.17,x+.17,e+.45,e+9.2 if abs(x)<=6 else e+4.1,-.17,.17)
        for s in (-1,1):
            z = s*7
            yield 'hashira',block(x-.27,x+.27,0,e,z-.27,z+.27)
            yield from tokyo(x,e+.45,z,s)
            yield 'brace',rod([x,e+.45,z],[x,e+5,0],.19)
    for s in (-1,1):
        z = s*7
        yield 'keta',block(-13,13,e,e+.45,z-.26,z+.26)
        for h in (2.8,e-3,e-.4):
            yield 'nuki',block(-12.6,12.6,h,h+.25,z-.12,z+.12)
        for i in range(160):
            x = -12+.15*i
            yield 'renji',block(x,x+.06,e-2.75,e-.4,z-.08,z+.08)
            if i%20 not in (0,1,18,19):
                yield ('resist' if i%5==0 else 'ai'),block(x,x+.15,e-5,e-3,z-.03,z+.03)
    for x in LANES:
        yield 'vat',cut_stock([x-1.19,x-1.14,x+1.14,x+1.19],[0,.25,1.12],[-1,-.94,.94,1],
                             lambda i,j,k: (i,j,k)!=(1,1,1))
        yield 'bath',block(x-1.14,x+1.14,.25,.99,-.94,.94)
    yield from sori(15,9,5,3,e+1.1,rows=15)
    for z in (-4,4):
        yield 'plaster',block(-10,10,e+4.1,e+5.2,z-.09,z+.09)
    for x in (-10,10):
        yield 'plaster',block(x-.1,x+.1,e+4.1,e+5.2,-4,4)
    yield from sori(12,6,5.98,4,e+5.2,rows=14)
    yield 'ridge',block(-6.4,6.4,e+9.2,e+9.8,-.24,.24)


def members():
    for x,z,n in SITES:
        for r,m in nave(n):
            yield r,m.apply_translation([x,0,z])
    yield from motion()
