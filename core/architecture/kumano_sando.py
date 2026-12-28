"""Imaginary Kumano ascent between twin cataracts. Metres, Y up, enter from -Z."""
from math import cos, sin, tau
from .garan import place
from .kigumi import block, sori, wedged_bent
from .woolhall import cut_stock
from .bonsho import rod


def fan():
    """Three spreading arms saddle a single rail; oblique sockets widen outboard."""
    xs = [-1.62]
    for s in (-1,0,1):
        arm = cut_stock([-.13,.13],[0,.31,.56],[-.35,1.6,2,2.38],
                        lambda i,j,k: not (j and k==1))
        arm.vertices[:,0] += s*(.48+.3*arm.vertices[:,2])
        yield 'ogi',arm
        xs.extend([s*.96-.13,s*.96+.13])
    rail = cut_stock([*xs,1.62],[0,.31,.56],[1.6,2],lambda i,j,k: j or not i%2)
    for v in rail.vertices:
        if .5<abs(v[0])<1.5:
            v[0] += (.3 if v[0]>0 else -.3)*(v[2]-1.6)
    yield 'saddle',rail


def gate():
    for level in range(3):
        h,d,w = level*10,6-level,15-level
        if level:
            for j in range(d*8+4):
                yield 'board',block(-w-.5,w+.5,h-.3,h,j/4-d-.5,(j+1)/4-d-.5)
        for i in (-5,-3,-1,1,3,5):
            x = i*w/5
            yield from place(wedged_bent(d,0,h+.4,h+6),x,0,1)
            yield 'beam',block(min(x,x-i*.25)-.2 if level<2 else x-.18,max(x,x-i*.25)+.2 if level<2 else x+.18,h+6,h+6.32,-d+.42,d-.42)
            if level<2:
                u = i*(w-1.25)/5
                yield 'joist',block(u-.2,u+.2,h+9.24,h+9.7,1-d,d-1)
                for z in range(2-d,d-1,2):
                    yield 'prop',block(u-.16,u+.16,h+6.32,h+9.24,z-.16,z+.16)
            else:
                u = i*1.8
                if i==-5:
                    yield 'summer',block(-w,w,h+6.32,h+6.72,-.2,.2)
                yield 'king',block(u-.15,u+.15,h+6.72,h+13,-.18,.18)
            for s in (-1,1):
                z = s*d
                yield 'pad',block(x-.51,x+.51,h,h+.4,z-.51,z+.51)
                yield 'masu',block(x-.75,x+.75,h+6,h+6.32,z-.42,z+.42)
                for role,m in place(fan(),x,z,1-s):
                    yield role,m.apply_translation([0,h+6.32,0])
        for s in (-1,1):
            z = s*(d+1.8)
            yield 'keta',block(-w-2,w+2,h+6.88,h+7.18,z-.18,z+.18)
            z = s*d
            yield 'lintel',block(-w,w,h+4.6,h+5,z-.2,z+.2)
            for i in range(-2,3):
                x = i*2*w/5
                r = w/5-.2
                if i or level:
                    yield 'scarlet',block(x-r,x+r,h,h+1.65,z-.1,z+.1)
                    for j in range(26):
                        a = x-r+j*r/13
                        yield 'renji',block(a,a+.08,h+1.65,h+4.6,z-.09,z+.09)
                    for j in range(5):
                        yield 'gold',block(x-r,x+r,h+1.8+.6*j,h+1.88+.6*j,z-.11,z+.11)
                else:
                    for j in range(12):
                        a = j*tau/12
                        yield 'gold',rod((.22*cos(a),5.51+.22*sin(a),z),
                                         (.48*cos(a),5.51+.48*sin(a),z),.074)
        if level<2:
            yield from sori(w+2.6,d+2.6,3.6,2.7,h+7,12)
        else:
            yield from sori(w+2.6,d+2.6,6.45,6,h+7,22)
            yield 'ridge',block(-10,10,h+13,h+13.64,-.32,.32)
            for j in range(-4,5):
                yield 'gold',rod((j*2,h+13.8,-1),(j*2,h+13.8,1),.21)


def members():
    for n in range(3):
        h,z = n*10,n*40
        yield 'court',block(-20,20,-2,h,z-10,z+10)
        for role,m in gate():
            yield role,m.apply_translation([0,h,z])
        for s in (-1,1):
            x = s*24
            yield 'water',block(x-4,x+4,-2,h-.18,z-10,z+10)
            if n==2:
                for j in range(14):
                    a = s*(19+j*.94)
                    yield 'ishi',block(a-.5,a+.5,-2,62+6*cos(j*2),91+j%3,102)
                for j in range(24):
                    a = x-3+j*.25
                    yield 'foam' if j%5==0 else 'fall',block(a,a+.25,h-.18,55+2*sin(j),89+.15*cos(j),91)
        if n==2:
            continue
        for j in range(50):
            a = z+10+j*.4
            yield 'approach',block(-5,5,-2,h+.2*(j+1),a,a+.4)
            for s in (-1,1):
                x = s*16.5
                yield 'water',block(x-11.5,x+11.5,-2,h+.02+.2*j,a,a+.4)
                x = s*4.8
                if j%5==0:
                    yield 'scarlet',block(x-.14,x+.14,h+.2*j+.2,h+.2*j+1.5,a,a+.28)
                    yield 'gold',block(x-.17,x+.17,h+.2*j+1.5,h+.2*j+1.66,a,a+.32)
        for x in (-4.8,4.8):
            yield 'scarlet',rod((x,h+1.32,z+10),(x,h+11.32,z+30),.12)
