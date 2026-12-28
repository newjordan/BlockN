"""Aomori-inspired snow festival depot. Metres, Y up, wagons enter from -Z."""
from .garan import place, slope
from .kigumi import block, wedged_bent
from .suwa import rope

SIDES = (-1, 1)


def scissors():
    """Half-depth rebates at the crossing; plumb cut heels and flush raked tips."""
    for s in SIDES:
        for a,b in ((-12,-.6),(-.6,.6),(.6,6)):
            c,d = (-.24,.24) if a!=-.6 else sorted((0,s*.24))
            m = block(*sorted((s*a,s*b)),0,.6,c,d)
            x,h,_ = m.vertices.T
            if a==-12:
                heel = s*x < -11
                x[heel] += s*h[heel]
            if b==6:
                end = s*x>5
                x[end] -= s*h[end]/2
            h[:] += 14+.5*s*x
            yield 'blade',m
        yield slope('principal',*sorted((0,s*12)), -.28,.28,lambda x,z:26-1.5*abs(x),.72)


def hanger():
    """Cottered oak pendant between paired ridge-parallel carrying beams."""
    yield 'drop',block(-.22,.22,12.4,15.4,-.32,.32)
    yield 'crown',block(-.22,.22,15.68,16,-.32,.32)
    for s in SIDES:
        yield 'jamb',block(-.22,.22,15.4,15.68,*sorted((s*.11,s*.32)))
    for top in (False,True):
        key = block(-.92,.92,15.4,15.68,-.11,.11)
        x,y,_ = key.vertices.T
        mask = (y<15.54) if top else (y>15.54)
        y[mask] = 15.54+.09*x[mask]
        yield 'drive',key


def hoist(lift):
    if not 0<=lift<=1:
        raise ValueError('outside fall travel')
    y = .4+9*lift
    for z in (-1,1):
        yield from place(hanger(),0,z)
        yield 'yoke',block(-2,2,12,12.4,z-.22,z+.22)
        for s in SIDES:
            x = s*1.5
            yield 'fall',rope([x,y+.3,z],[x,12,z],.055)
            yield 'runner',block(x-.12,x+.12,y-.4,y-.1,z*1.5-1.5,z*1.5+1.5)
        yield 'shoe',block(-1.8,1.8,y+.1,y+.3,z-.12,z+.12)
    for i in range(24):
        yield 'deck',block(-1.8,1.8,y-.1,y+.1,i/4-3,i/4-2.75)


def gallery():
    for z in range(-30,31,3):
        yield from wedged_bent(4,z,.3,6)
        for s in SIDES:
            x = 4*s
            yield 'ishi',block(x-.4,x+.4,0,.3,z-.4,z+.4)
            yield slope('outrigger',*sorted((0,5*s)),z-.15,z+.15,lambda x,z:8-.5*abs(x),.3)
        yield 'king',block(-.14,.14,5.61,8,z-.14,z+.14)
    for s in SIDES:
        for j in range(10):
            for i in range(155):
                z = -31+.4*i
                yield slope('kawara',*sorted((s*j/2,s*(j+1)/2)),z,z+.4,lambda x,z:8.3-.5*abs(x),.15)
        for j in range(8):
            x = s*(2.5+j*.18)
            yield 'track',block(x-.09,x+.09,0,.12,-31,31)
        yield slope('ridge',*sorted((0,s*.17)),-31,31,lambda x,z:8.45-.5*abs(x),.3)


def members():
    for z in range(-30,31,3):
        yield from place(scissors(),0,z)
        for s in SIDES:
            x = s*12
            yield 'ishi',block(x-.6,x+.6,0,.4,z-.6,z+.6)
            foot = block(*sorted((11.95*s,s*11.35)),8,8.1,z-.24,z+.24)
            foot.vertices[[2,3,6,7],1] = 8+.5*(12-abs(foot.vertices[[2,3,6,7],0]))
            yield 'heel',foot
            yield 'post',block(x-.36,x+.36,.4,7.55,z-.32,z+.32)
        yield 'strut',block(-.16,.16,16,25.76,z-.16,z+.16)
        yield 'seat',block(-.65,.65,15.4,16,z-.22,z+.22)
    for i,z in enumerate(range(-27,28,6)):
        yield from place(hoist((i%4)/3),0,z+1.5)
    for s in SIDES:
        yield from place(gallery(),18*s,0)
        x = s*12
        yield 'plate',block(*sorted((s*11.35,s*12.4)),7.55,8,-31,31)
        yield 'rail',block(*sorted((s*.22,s*.66)),14.98,15.4,-30.5,30.5)
        for z in range(-30,31,3):
            _, saddle = slope('saddle',*sorted((s*.22,s*.66)),z-.24,z+.24,
                        lambda x,z:14.6+.5*abs(x),.04)
            saddle.vertices[[2,3,6,7],1] = 14.98
            yield 'saddle',saddle
        for j in range(12):
            a,b = sorted((s*j,s*(j+1)))
            yield slope('purlin',a+.37,b-.37,-31,31,lambda x,z:26.72-1.5*abs(x),.32)
            for k in (0,.5):
                for i in range(155):
                    z = -31+.4*i
                    yield slope('shingle',a+k,a+k+.5,z,z+.4,lambda x,z:27.04-1.5*abs(x),.16)
        for end in SIDES:
            z = end*30.65
            for i in range(48):
                x = (i+.5)*.25*s
                yield slope('barge',x-.125,x+.125,z-.09,z+.09,lambda x,z:26-1.5*abs(x),.72)
                yield 'louvre',block(x-.075,x+.075,8,26-1.5*abs(x)-.115,z-.09,z+.09)
            yield 'lintel',block(*sorted((0,12*s)),7.55,8,z-.18,z+.18)
        yield slope('ridge',*sorted((0,s*.24)),-31,31,lambda x,z:27.2-1.5*abs(x),.5)
