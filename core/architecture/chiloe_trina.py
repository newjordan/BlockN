"""Trina: imaginary Chiloé shipwrights' church under three inverted hulls. Y up, m."""
from math import cos, sin, pi
from core.architectural_geometry import extrude_profile
from .chiloe_costilla import beacon
from .garan import place
from .kigumi import block, solid


HULLS = ((0,10,8,15), (-17,5,6,7), (17,5,6,7))
STATIONS = range(-33,34,3)
N = 64


def shell(r,h,rise,i,d):
    t = pi*i/N
    return ((r+d)*cos(t), h+(rise+d)*sin(t))


def frame(r=10,h=8,rise=15,flare=.12):
    """Slide both flared feet axially into the cap blocks before closing the bays."""
    if not .04 <= flare <= .2:
        raise ValueError('tail flare')
    arc = lambda i,d: shell(r,h,rise,i,d)
    a,b = .16,.16+flare
    def tail(s):
        return [(s*(r+x),y) for x,y in [(-a,h),(-b,h-.6),(b,h-.6),(a,h)]]
    profile = [arc(i,-.45) for i in range(N,-1,-1)] + tail(1)
    profile += [arc(i,.45) for i in range(N+1)] + tail(-1)[::-1]
    # Left foot is traversed from the outside back to the intrados.
    yield 'rib',extrude_profile(profile,.8)
    for s in (-1,1):
        cap = [(s*(r-.8),h)] + tail(s) + [(s*(r+.8),h),(s*(r+.8),h-1),(s*(r-.8),h-1)]
        yield 'socket',extrude_profile(cap,.8)
        yield 'post',block(s*r-.5,s*r+.5,0,h-1,-.5,.5)


def bay(r,h,rise):
    yield from frame(r,h,rise)
    for i in range(N):
        for j in range(10):
            # Radial cuts share their entire bed with the outside of the bent.
            m = solid([(*shell(r,h,rise,k,d),z)
                       for k in (i+1,i) for d in (.45,.63+.04*(i%2))
                       for z in (-1.5+.3*j,-1.2+.3*j)])
            yield ('kawara','sea','fog')[(j+i//2+j//3)%3],m
    for s in (-1,1):
        x = s*r
        for d in (-1,1):
            yield 'plate',block(x-.49,x+.49,h-.55,h,*sorted((d*.4,d*1.5)))


def end(r,h,rise,front):
    for i in range(N):
        a,y = shell(r,h,rise,i+1,-.45)
        b,t = shell(r,h,rise,i,-.45)
        low = 5 if front and abs((a+b)/2)<r*.29 else 0
        role = 'cream' if i%8==0 else 'blue'
        yield role,extrude_profile([(a,low),(b,low),(b,t),(a,y)],.2)


def members():
    yield 'ground',block(-42,42,-1,-.5,-60,46)
    for j in range(200):
        x = -25+.25*j
        yield 'deck',block(x,x+.25,-.5,0,-44,36)
    for x,r,h,rise in HULLS:
        for z in STATIONS:
            yield from place(bay(r,h,rise),x,z)
        for s in (-1,1):
            yield from place(end(r,h,rise,s<0),x,s*34.6)
        yield 'runner',block(x-1,x+1,0,.05,-44,29)
        for z in range(-30,27,2):
            for s in (-1,1):
                a,b = sorted((x+1.4*s,x+(r-1.2)*s))
                yield 'seat',block(a,b,.52,.7,z,z+.62)
                yield 'post',block(a,b,.7,1.35,z,z+.12)
                for u in (a,b-.15):
                    yield 'post',block(u,u+.15,0,.52,z,z+.62)
        yield 'cream',block(x-2,x+2,0,1.3,29,31)
        yield 'gold',block(x-.15,x+.15,1.3,h+2,30,30.3)
        yield 'gold',block(x-2,x+2,h,h+.3,30,30.3)
        scale = .75 if not x else .45
        yield from place(beacon(),x,42*scale-34.7-3.5*scale,scale=scale)
    for s in (-1,1):
        # Raised longitudinal light wells between the three hulls.
        for i in range(230):
            z = -34.5+.3*i
            def strip(role,a,b,y,t):
                return role,block(*sorted((s*a,s*b)),y,t,z,z+.3)
            yield strip('gold',10.5,11.2,5.8,6)
            yield strip('cream' if i%5==0 else 'glass',10.8,11,6,8)
            yield strip('sea',10.67,11.1,8,8.15)
            for j in range(20):
                role = 'glass' if 4<=j<17 and 2<=i%10<=7 else ('cream','blue')[j%2]
                yield strip(role,22.8,22.95,j*.3,j*.3+.3)
