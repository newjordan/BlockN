"""Sarawak Ruai — imagined ridge of Iban-inspired communal houses. Y up, metres."""
import numpy as np
from .garan import place, slope
from .kigumi import block
from .woolhall import cut_stock


def trestle(rake=.31):
    """Plane both mortises at leg rake; drive transverse keys along Z."""
    ys = [6,6.48,6.72,7.2]
    zs = [-.55,-.28,.28,.55]
    cuts = [-.42,-.12,.12,.42]
    xs = [-11,*(c+d for c in (-6,6) for d in cuts),11]
    tie = cut_stock(xs,ys,zs,lambda i,j,k: not (
        k==1 and i in (1,2,3,5,6,7) or j==1 and i in (2,6)))
    def plane(m):
        x,y,_ = m.vertices.T
        x[:] += np.where(abs(x)<10,np.sign(x)*rake*(6-y),0)
        return m
    yield 'tie',plane(tie)
    for c in (-6,6):
        leg = cut_stock([c+d for d in [-.64,*cuts,.64]],[0,*ys],zs,
                        lambda i,j,k: j==0 or (k==1 and 1<=i<=3 and (i,j)!=(2,2)))
        yield 'belian',plane(leg)
        yield 'key',plane(block(c-.12,c+.12,6.48,6.72,-.94,.94))


def height(x,z):
    # The two end bays climb to the projecting ridge tips.
    return 25-1.24*abs(x)+.024*np.maximum(abs(z)-24,0)**2


def roof(length):
    for z in range(-length-2,length+2):
        for s in (-1,1):
            for run in (3,6,9):
                yield slope('purlin',s*run-.16,s*run+.16,z,z+1,
                            lambda x,t:height(x,t)-.76,.4)
            for i in range(20):
                a,b = sorted((s*i*.5,s*(i+1)*.5))
                tone = ('iron','ash','umber','iron')[(z*7+i)%4]
                yield slope(tone,a,b,z,z+1,height,.18)
                if z%2==0:
                    yield slope(
                        'rafter',a,b,z,z+.23,lambda x,t:height(x,t)-.36,.36)
        yield slope('crest',-.22,.22,z,z+1,lambda x,t:height(0,t)+.18,.52)
    for end in (-length,length):
        for s in (-1,1):
            for i in range(36):
                a,b = sorted((s*i*.25,s*(i+1)*.25))
                m = block(a,b,13,25,end-.15,end+.15)
                x,y,z = m.vertices.T
                top = y>20
                y[top] = height(x[top],z[top])-.36
                yield ('ivory','rust','rust','black','honey','black')[i%6],m
                t = end+np.sign(end)*2
                yield slope('tooth' if i%2 else 'rust',a,b,t-.16,t+.16,
                            lambda x,z: height(x,z)-.7-.42*(i%2),1+.42*(i%2))


def house(n):
    length = 4*n
    for z in range(-length,length+1,4):
        yield from place(trestle(),0,z)
        for x in (-9,0,9):
            h = height(x,z)-(.76 if x else .36)
            yield 'post',block(x-.26,x+.26,8,h,z-.26,z+.26)
            for i in range(6):
                y = 9+i*.54
                yield ('rust','ivory','black')[i%3],block(x-.29,x+.29,y,y+.19,z-.29,z+.29)
        yield 'chord',block(-9,9,12.42,13,z-.21,z+.21)
    for x in range(-10,11,2):
        yield 'runner',block(x-.22,x+.22,7.2,7.8,-length,length)
    for i in range(length*6):
        z = -length+i/3
        yield 'board',block(-11,11,7.8,8,z,z+ .33)
    # Open downhill ruai; uphill family chambers behind woven door screens.
    for z in range(-length,length,4):
        for j in range(16):
            t = z+j*.25
            for x in (0,9):
                if 4<=j<12: continue
                for k in range(8):
                    y = 8+k*.55
                    yield ('rust','honey','black','ivory')[(abs(j-8)+abs(k-4))%4],block(
                        x-.09,x+.09,y,y+.54,t,t+.24)
            if abs(t+.125)>2:
                yield 'rail',block(-10.9,-10.76,8,9.35,t,t+.09)
        if z>-length:
            for i in range(30):
                yield 'reed',block(.3*i,.3*i+.29,8,12.4,z-.08,z+.08)
        for x in (-7,-4,-1.7,3,6):
            yield 'mat',block(x-1,x+1,8,8.06,z+.38,z+3.62)
            for d in (.5,3.27):
                yield 'rust',block(x-1,x+1,8.06,8.08,z+d,z+d+.2)
        for x in (-7,-4,6):
            yield 'pillow',block(x-.73,x+.73,8.06,8.36,z+.86,z+1.34)
    yield from roof(length)


def members():
    for level,n in enumerate((7,9,6)):
        x,h = 32*level,9*level
        yield 'earth',block(x-(11 if level else 23),x+21,-2,h,-41,41)
        for role,m in place(house(n),x,0):
            yield role,m.apply_translation([0,h,0])
        rise = 9 if level else 8
        for z in (-1.6,1.6):
            yield slope('stringer',x-21,x-11,z-.16,z+.16,
                        lambda u,v:h+8+(u-x+11)*rise/10-.85,.62)
        for i in range(32):
            a = x-21+i*10/32
            y = h+8-rise+(i+1)*rise/32
            yield 'tread',block(a,a+10/32,y-.29,y,-2,2)
            for side in (-1,1):
                z = side*1.94
                yield 'rail',block(a,a+.12,y,y+1.3,z-.06,z+.06)
                yield slope('honey',a,a+10/32,z-.09,z+.09,
                            lambda u,v:y+1.3+(u-a)*rise/10,.15)
