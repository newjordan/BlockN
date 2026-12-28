"""Seiffen in the round: a walk-in Weihnachtspyramide. Y up, metres.
Five processions on one spindle inside fixed stepped spruce arcades.
Idealized foot pivot; decorative figures, not a thermal drive simulation.
"""
from math import pi, cos
import trimesh
from .kigumi import block
from .kenroku import sector
from .kaga_yuki import turn
from .woolhall import cut_stock

BAY = pi/12


def wheel(stock,n,phase=0):
    parts = list(stock)
    for i in range(n):
        rot = turn(phase+i*2*pi/n)
        for role,m in parts:
            yield role,m.copy().apply_transform(rot)


def root():
    """Blind socket, matching pierced tongue and square pin in cutting space."""
    x = [-.4,-.18,-.07,.07,.18,.4]
    y = [-.53,-.14,.14,.53]
    z = [1.6,1.85,2.36,2.5,3]
    yield 'hub',cut_stock(x,y,z,lambda i,j,k: not (
        (j==1 and 1<=i<=3 and k>0) or (i==2 and k==2)))
    yield 'tongue',cut_stock(x[1:-1],y[1:-1],z[1:]+[16],
                             lambda i,j,k: (i,k)!=(1,1))
    yield 'pin',block(-.07,.07,-.69,.69,2.36,2.5)


def fan():
    yield from root()
    for i in range(24):
        r = 4+.5*i
        w = .22*r
        for s in (-1,1):
            a,b = sorted((s*.18,s*w))
            yield 'trim' if i%6==5 else 'blade',block(a,b,-.06,.06,r,r+.5)


def vane():
    for role,m in fan():
        m.vertices[:,1] += 44+.54*m.vertices[:,0]
        yield role,m


def lathe(role,r,b,t,z=0,n=16):
    m = trimesh.creation.cylinder(radius=r,height=t-b,sections=n)
    m.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[1,0,0]))
    return role,m.apply_translation([0,(b+t)/2,z])


def miner(r):
    for x in (-.24,.24):
        yield 'boot',block(x-.17,x+.17,0,1.05,r-.2,r+.2)
        yield 'coat',block(3*x-.13,3*x+.13,1.22,2.18,r-.14,r+.14)
    for role,w,b,t in [('coat',.6,1,2.25),('face',.38,2.25,2.95),
                       ('boot',.51,2.95,3.43),('gold',.52,3.43,3.58)]:
        yield lathe(role,w,b,t,r)
    yield 'light',block(.57,.87,.74,1.22,r-.15,r+.15)


def procession(r):
    yield 'spoke',block(-.28,.28,-.85,-.23,1.6,r)
    for j in range(8):
        a = -BAY+j*BAY/4
        for i in range(16):
            d = (r-1.7)/16
            yield 'board',sector(a,a+BAY/4,-.23,1.7+i*d,1.7+(i+1)*d,.23)
        yield 'gold',sector(a,a+BAY/4,-.5,r-.21,r,.27)
    yield from miner(r-1.3)
    for i in range(7):
        role,m = lathe('fir',.78-.1*i,i*.48,(i+1)*.48,r-2)
        yield role,m.apply_transform(turn(BAY))


def arcade(r):
    a,b = -BAY/2,BAY/2
    for i in range(15):
        d = r+.5+i*.3
        yield 'board',sector(a,b,-.25,d,d+.3,.25)
    yield 'tie',block(-.24,.24,-.85,-.25,r+.5,r+5)
    for d in (r+1,r+4):
        yield 'post',block(-.29,.29,0,6.65,d-.29,d+.29)
        for h in (0,.36,5.93,6.29):
            yield 'capital',block(-.4,.4,h,h+.18,d-.4,d+.4)
        yield 'ring',sector(a,b,6.65,d-.32,d+.32,.5)
        if r==16:
            yield 'foot',block(-.44,.44,-2,-.85,d-.44,d+.44)
    yield 'hammer',block(-.2,.2,5.45,5.93,r+.75,r+6.55)
    for j in range(10):
        t = a+j*BAY/10
        yield 'pale',sector(t,t+BAY/40,0,r+4.65,r+4.8,1.25)
        for i in range(12):
            d = r+2.5+i*.375
            h = 7.15-.105*i
            yield 'shingle' if (j+i)%4 else 'frost',sector(t,t+BAY/10,h,d,d+.375,.16,-.105)
            yield 'rafter',sector(t,t+BAY/32,h-.21,d,d+.375,.21,-.105)
    yield 'rail',sector(a,b,1.25,r+4.6,r+4.85,.14)
    yield 'gold',sector(a,b,5.48,r+6.8,r+7,.2)
    yield 'trim',sector(a,b,5.68,r+6.8,r+7,.21)
    tip = 7.1 if r==6 else 8.55
    yield lathe('candle',.28,6.31,tip,r+6.24)
    yield lathe('light',.16,tip,tip+.52,r+6.24)


def members(phase=0):
    yield lathe('ice',24,-.8,0,n=96)
    _,m = lathe('shaft',1.6/cos(BAY),0,45,n=12)
    yield 'shaft',m.apply_transform(turn(BAY+phase))
    yield from wheel(vane(),12,phase)
    for i in range(5):
        r = 16-2.5*i
        for stock in (wheel(procession(r),12,phase),wheel(arcade(r),24)):
            for role,m in stock:
                yield role,m.apply_translation([0,2+8*i,0])
    for i in range(9):
        yield lathe('gold',1.6-.18*i,45+.42*i,45+.42*(i+1))
