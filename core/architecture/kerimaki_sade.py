"""Säde: speculative Finnish pine cross church, 32-ray suspended light well. Y up, m."""
from math import pi, tan, cos, sin
import numpy as np
from .garan import place, slope
from .huanghe import turn
from .kigumi import block, solid, _U, _V, _W
from .woolhall import cut_stock


STEP = pi/16
S = tan(STEP/2)


def hammer():
    """Paired feet pass through the beam; drive headed dogs from opposite sides."""
    xs = [-.46,-.26,.26,.46]
    zs = [8.4,8.56,8.84,9.16,9.44,9.6]
    yield 'beam',cut_stock(xs,[21,22],[8,*zs[1:-1],13.6],lambda i,j,k:i!=1 or k%2==0)
    yield 'hammer',cut_stock(xs,[20.4,20.66,21,22,27],
        [8.4,8.56,8.62,8.78,8.84,9.16,9.22,9.38,9.44,9.6],
        lambda i,j,k:j==3 or (i==1 and k not in (0,4,8) and not (j==1 and k in (2,6))))
    for z,side in [(8.7,-1),(9.3,1)]:
        dog = cut_stock([-.8,-.55,.6],[20.6,20.66,21],[z-.08,z+.08],lambda i,j,k:not i or j)
        if side>0:
            dog.vertices[:,0] *= -1
            dog.faces = dog.faces[:,::-1]
        yield 'dog',dog


def panel(r,R,y,Y,depth,a=-1,b=1):
    """Mitred polygon strip; constant vertical thickness, ordered outward."""
    z = r+(R-r)*_W
    return solid(np.column_stack(((a+(b-a)*_U)*S*z,y+(Y-y)*_W+depth*_V,z)))


def ray(theta):
    # Extend the flashing to the true square corner, including diagonal seams.
    t = S*(2*_U-1)
    edge = 14/np.maximum(abs(cos(theta)+t*sin(theta)),abs(t*cos(theta)-sin(theta)))
    z = 10+(edge-10)*_W
    yield 'apron',solid(np.column_stack((t*z,23.6-.18*(z-10)+.2*_V,z)))
    yield 'pad',block(-.85,.85,0,1,11.7,13.3)
    yield 'mast',block(-.55,.55,1,21,12,13)
    yield 'strut',solid(np.column_stack((-.31+.62*_U,16.5+4.5*_V+1.2*(1-_V)*_W,12-2.25*_V+.65*_V*_W)))
    yield from hammer()
    yield 'ring',panel(9.6,10,22,22,.8)
    yield 'glass',panel(9.65,9.75,22.8,22.8,4.2)
    for h in (23.8,25,26.2):
        yield 'trim',panel(9.75,10,h,h,.14)
    yield 'ring',panel(8.35,10.4,27,27,.6)
    for j in range(24):
        def profile(k):
            a = k*pi/48
            return 2+8*cos(a),27.6+11*sin(a)
        r,y = profile(j+1)
        R,Y = profile(j)
        yield 'rib',panel(r,R,y,Y,.58,-.28,.28)
        for i in range(8):
            yield ('patina','copper','sea')[(i+j//4)%3],panel(r,R,y+.58,Y+.58,.18,i/4-1,i/4-.75)
    yield 'ring',panel(1.65,2,38.6,38.6,.9)
    yield 'honey',panel(1.75,1.85,39.5,39.5,4)
    yield 'trim',panel(1.85,2,39.5,39.5,4,-.35,.35)
    yield 'copper',panel(.22,2.6,48,43.5,.4)


def wing():
    yield 'floor',block(-14,14,0,1,14,35)
    for i in range(112):
        x = -14+.25*i+.246*_U
        top = 23.6-.18*(np.hypot(x,14)-10)
        bottom = 21-.6*abs(x)
        yield 'cheek',solid(np.column_stack((x,bottom+(top-bottom)*_V,13.78+.22*_W)))
    for i in range(112):
        x = -14+i/4
        h = 21-.6*abs(x+.125)
        yield 'pine',block(x,x+.246,6 if abs(x+.125)<2 else 1,h,34.75,35)
    for x in (-5,-2.3,2.3,5):
        yield 'trim',block(x-.26,x+.26,1,8,35,35.52)
    yield 'trim',block(-5.5,5.5,8,8.6,35,35.6)
    for i in range(6):
        yield 'step',block(-6,6,0,1-i/6,35+i*.4,35.4+i*.4)
    for s in (-1,1):
        for i in range(56):
            a,b = sorted((s*i*.25,s*(i+1)*.25))
            for j in range(44):
                z = 14+j*.5
                yield slope(('slate','ash','blue')[(i+2*j+j//3)%3],a,b,z,z+.5,lambda x,z:21-.6*abs(x),.19)
        x = 13.5*s
        for i in range(8):
            z = 14.3+2.9*i
            yield 'mast',block(x-.35,x+.35,1,11.9,z-.3,z+.3)
            a,b = sorted((0,14*s))
            yield slope('rafter',a,b,z-.25,z+.25,lambda x,z:20.3-.6*abs(x),.7)
            if i==7:
                continue
            for k in range(44):
                y = 1+k*.25
                if 4<=y<10:
                    for t in (z+.3,z+2.3):
                        yield 'pine',block(x-.2,x+.2,y,y+.246,t,t+.3)
                else:
                    yield 'pine',block(x-.2,x+.2,y,y+.246,z+.3,z+2.6)
            for k in range(5):
                t = z+.6+k*.34
                for j in range(12):
                    yield ('glass','honey')[(k+j)%5==0],block(x-.1,x+.1,4+j*.5,4.46+j*.5,t,t+.31)
        for j in range(17):
            z = 15+j*1.1
            a,b = sorted((2*s,11*s))
            yield 'pew',block(a,b,1.5,1.65,z,z+.55)
            yield 'pew',block(a,b,1.65,2.25,z+.42,z+.55)
            for x in (a+.3,a+4.5,b-.5):
                yield 'leg',block(x,x+.2,1,1.5,z,z+.55)


def members():
    yield 'floor',block(-14,14,0,1,-14,14)
    for i in range(4):
        yield from place(wing(),0,0,i)
    for i in range(32):
        yield from turn(ray(i*STEP),i*STEP)
    yield 'altar',block(-3,3,1,2.5,-1,1)
    for y,d in [(2.5,.14),(48,.23)]:
        yield 'gilt',block(-d,d,y,y+5,-d,d)
        yield 'gilt',block(-1.5,1.5,y+3.3,y+3.7,-d,d)
