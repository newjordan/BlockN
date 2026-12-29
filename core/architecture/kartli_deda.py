"""Kartli Deda — speculative Georgian mountain court. Open helical gvirgvini, metres Y up."""
from math import sin, cos, radians
from .garan import place
from .kigumi import block
from .woolhall import cut_stock


def saddle():
    """Integral mother-post tongue through both laps, locked below the roof bed."""
    u = [-1,-.5,-.21,-.1,.1,.21,.5,8]
    y = [0,6,6.6,6.8,7,7.2]
    def tongue(i,k):
        return 2<=i<=4 and 2<=k<=4
    yield 'mother',cut_stock(u,y,u,lambda i,j,k:
        (j==0 and 1<=i<=5 and 1<=k<=5) or
        (j>0 and tongue(i,k) and not (j==3 and k==3)))
    yield 'lower',cut_stock(
        u,y,u,lambda i,j,k: j>0 and 1<=k<=5 and not tongue(i,k) and (j==1 or i in (0,6)) and not (j==3 and k==3 and i==0))
    yield 'upper',cut_stock(u,y,u,lambda i,j,k: j>0 and 1<=i<=5 and not tongue(i,k)
        and (j>=2 or k in (0,6)) and not (j==3 and k==3))
    yield 'pin',block(-1,.5,6.8,7,-.1,.1)


def course(n):
    # Four mitred rails and a thin outer frieze share radial seams.
    r = 9.4*.89**n
    h = 7.2+.54*n
    a = radians(9*n)
    def stave(role,left,right,inner,outer,b,t):
        m = block(left,right,b,t,inner,outer)
        x,_,z = m.vertices.T
        x[:] *= z
        x[:],z[:] = cos(a)*x-sin(a)*z,sin(a)*x+cos(a)*z
        return role,m
    yield stave('crib',-1,1,.78*r,r,h,h+.54)
    for i in range(48):
        role = ('lapis','clay','clay','ochre','clay','clay')[(i+n)%6]
        yield stave(role,i/24-1,(i+1)/24-1,r,1.009*r,h+.04,h+.45)
    yield stave('gilt',-1,1,r,1.012*r,h+.45,h+.54)


def side():
    yield from place(saddle(),-8,-8)
    for n in range(17):
        yield from course(n)
    for j in range(24):
        for i in range(-18,18):
            if abs(i+.5)<3 and j<15:
                continue
            x = i*.5
            yield ('walnut' if j%4 else 'rust'),block(x,x+.5,j*.3,(j+1)*.3,-9.5,-9)
    for s in (-1,1):
        x = 1.72*s
        yield 'rust',block(x-.22,x+.22,0,4.5,-9.94,-9.5)
        for j in range(15):
            yield 'gilt',block(x-.14,x+.14,.3*j,.3*j+.16,-10,-9.94)
    yield 'ochre',block(-2.3,2.3,4.5,4.9,-10,-9.5)
    for j in range(9):
        yield 'rust',block(-8.5,-7.5,.5+j*.56,.65+j*.56,-8.54,-8.5)
    yield 'table',block(-5,5,.85,1,-5.5,-4.5)
    for i in range(-4,5):
        yield 'walnut',block(i-.16,i+.16,0,.85,-5.25,-4.75)
        yield 'gilt',block(i-.28,i+.28,1,1.08,-5.28,-4.72)
        yield 'rust',block(i-.39,i+.39,0,.5,-6.6,-5.9)


def hall():
    for i in range(4):
        yield from place(side(),0,0,i)
    for i in range(-45,45):
        yield 'deck',block(i*.2,(i+1)*.2,-.2,0,-9,9)
    yield 'coal',block(-2,2,0,.26,-2,2)
    for i in range(-6,7):
        yield 'fire',block(.21*i-.1,.21*i+.1,.26,1.6-.19*abs(i),-.6,.6)


def members():
    yield 'ground',block(-40,40,-2,-.6,-38,21)
    for x,z,scale in [(0,0,1.65),(-28,6,1),(28,6,1),(-26,-19,1),(26,-19,1),(-10,-28,.7),(10,-28,.7)]:
        yield 'coal',block(x-10*scale,x+10*scale,-.6,-.2*scale,z-10*scale,z+10*scale)
        yield from place(hall(),x,z,scale=scale)
