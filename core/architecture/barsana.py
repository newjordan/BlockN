"""Bârsana-inspired monastic close. Sliding tails and helically coursed spires."""
from math import pi
import numpy as np
from .garan import place, slope
from .kigumi import block
from .woolhall import cut_stock, brace


def course():
    """Drop both side logs into stopped-in-plan flared sockets before next lift."""
    rail = cut_stock([-4.6,-4.14,-3.86,3.86,4.14,4.6],[0,.4],[8,8.5,8.66],
                     lambda i,j,k: k or i not in (1,3))
    x,_,z = rail.vertices.T
    mask = (z==8.5)&(abs(x)<4.5)
    x[mask] += np.sign(x[mask]-np.sign(x[mask])*4)*.11
    yield 'socket',rail
    for center in (-4,4):
        tail = cut_stock([-.3,-.14,.14,.3],[0,.4],[0,8,8.5],lambda i,j,k: not k or i==1)
        x,_,z = tail.vertices.T
        x[z==8.5] *= .25/.14
        yield 'tail',tail.apply_translation((center,0,0))


def spire(base,height,radius,rows,cols,twist):
    # Each octant is a ruled patch; rotate successive ring stations, not whole shingles.
    for j in range(rows):
        for side in range(8):
            for i in range(cols):
                m = block(i/cols,(i+1)/cols,j/rows,(j+1)/rows,0,.075+.016*(j%2))
                u,v,w = m.vertices.copy().T
                a = side*pi/4+twist*v
                r = radius*(.035+.965*(1-v)**1.42)+w
                t = r*(1-2*u)*np.tan(pi/8)
                m.vertices[:] = np.column_stack((r*np.cos(a)-t*np.sin(a),base+height*v,
                                                  r*np.sin(a)+t*np.cos(a)))
                yield ('slate','ash','ash','bark')[(i+side+2*j)%4],m
    h = base+height
    yield 'mast',block(-.16,.16,base,h,-.16,.16)
    yield 'gold',block(-.1,.1,h,h+3,-.1,.1)
    for y,w in ((h+.9,.6),(h+2,1)):
        yield 'gold',block(-w,w,y,y+.16,-.1,.1)


def chapel():
    yield 'ishi',block(-5.5,5.5,-.6,0,-20.5,9)
    for j in range(116):
        yield 'board',block(-5,5,0,.2,j/4-20,j/4-19.75)
    for j in range(15):
        y = .2+.4*j
        for role,m in course():
            yield role,m.apply_translation((0,y,0))
        for s in (-1,1):
            for z in (-20,-15,-10,-5):
                gap = 1 if 5<=j<=11 else 0
                yield 'oak',block(4*s-.3,4*s+.3,y,y+.4,z,z+2.5-gap)
                yield 'oak',block(4*s-.3,4*s+.3,y,y+.4,z+2.5+gap,z+5)
            yield 'oak',block(*sorted((s*(1.6 if j<10 else 0),s*3.7)),y,y+.4,-20,-19.5)
    for s in (-1,1):
        for z in (-17.5,-12.5,-7.5,-2.5):
            for i in range(-3,4):
                yield 'grille',block(s*4-.08,s*4+.08,2.2,5,z+i*.3-.05,z+i*.3+.05)
        for j in range(10):
            z = -12+j*1.1
            yield 'seat',block(*sorted((s,s*3.6)),.65,.78,z,z+.45)
            yield 'oak',block(*sorted((s,s*3.6)),.2,1.32,z,z+.12)
    for z in range(-20,9,2):
        yield 'tie',block(-5,5,6.2,6.6,z-.16,z+.16)
        if z>=-10:
            for a,b in ((-6,0),(0,6)):
                yield slope('spar',a,b,z-.12,z+.12,lambda x,z: 6.32+(6-abs(x))*1.35,.28)
            yield 'post',block(-.14,.14,6.6,14.42,z-.12,z+.12)
    for j in range(60):
        z = -10+j/3
        for s in (-1,1):
            for i in range(15):
                yield slope('ash' if (i+j)%3 else 'bark',*sorted((s*i*.4,s*(i+1)*.4)),
                            z,z+1/3,lambda x,z: 6.6+(6-abs(x))*1.35,.12+.02*(i%2))
    for j in range(20):
        w = 6-(j+1)*.295
        yield 'oak',block(-w,w,6.6+j*.4,7+j*.4,8.33,8.66)
    for x in (-4,4):
        for z in (-19,-11):
            yield 'post',block(x-.35,x+.35,6.6,21,z-.35,z+.35)
    yield 'deck',block(-4,4,14.3,14.6,-19,-11)
    for y in (6.6,14.6):
        for turn in range(4):
            def face():
                for i in range(32):
                    x = -4+i*.25
                    yield 'oak',block(x,x+.25,y,y+(7.6 if y<10 else 1.3),-4.18,-4)
                for x in range(-4,5,2):
                    yield 'post',block(x-.14,x+.14,y,y+(7.6 if y<10 else 6),-4.3,-4)
                    for s in (-1,1):
                        if abs(x+s)<=4:
                            yield 'brace',brace(x,y+(6 if y<10 else 4.4),-4.25,s,1.6)
                yield 'tie',block(-4.4,4.4,y+(7.6 if y<10 else 6),y+(8 if y<10 else 6.4),-4.4,-4)
                for j in range(8):
                    for i in range(32):
                        m = block(i/16-1,(i+1)/16-1,0,.13,-6+j*.25,-5.75+j*.25)
                        u,v,w = m.vertices.T
                        u *= -w
                        v += y+(6 if y<10 else 5)+.5*(6+w)
                        yield 'bark' if j%2 else 'ash',m
            yield from place(face(),0,-15,turn)
    yield 'deck',block(-4.5,4.5,21,21.3,-19.5,-10.5)
    yield from place(spire(21.3,28,4.1,64,10,pi/2),0,-15)
    for x in (-3.6,3.6):
        for z in (-18.6,-11.4):
            yield from place(spire(21.3,8,.88,20,3,-pi/3),x,z)


def members():
    yield from chapel()
    for s in (-1,1):
        yield from place(chapel(),s*22,-13,0,.68)
        yield from place(arcade(),s*12,-8)


def arcade():
    for z in range(-18,19,3):
        for x in (-1.6,1.6):
            yield 'post',block(x-.15,x+.15,0,3.7,z-.15,z+.15)
        yield 'tie',block(-2,2,3.7,4,z-.15,z+.15)
    for j in range(108):
        z = j/3-18
        yield 'board',block(-1.85,1.85,0,.2,z,z+1/3)
        for i in range(-6,6):
            yield slope('ash' if i%2 else 'bark',i*.4,(i+1)*.4,z,z+1/3,
                        lambda x,z: 6-abs(x),.13)
