"""Oak great hall study, metres Y-up. Thirteen transverse frames, no low ties."""
from math import pi, sin, cos
import numpy as np
from .kigumi import block, solid, _U, _V, _W


def slope(a,b,h,t,l,r):
    return solid(np.column_stack((a+(b-a)*_U,h-a-(b-a)*_U+t*_V,l+(r-l)*_W)))


def bow(x,y,w,h,d,z):
    # Concentric quarter ellipses: radial end cuts mate at every seam.
    for i in range(12):
        angle = (i+_U)*pi/24
        yield 'bow',solid(np.column_stack((x+(w-d*_V)*np.cos(angle),
                         y+(h-d*_V)*np.sin(angle),z+.36*_W-.18)))


def frame(z):
    yield 'collar',block(-3.55,3.55,18.95,19.45,z-.24,z+.24)
    for s in (-1,1):
        def stock(a,b,y,h,d=.54):
            return block(min(s*a,s*b),max(s*a,s*b),y,h,z-d/2,z+d/2)
        for i in range(4):
            yield 'corbel',stock(10.72-i*.2,11,6+i*.32,6.32+i*.32,.87)
        yield 'wallpost',stock(10.4,11,7.28,11.4)
        yield 'hammer',stock(5.8,11.55,11.4,12,.65)
        post = stock(6.7,7.3,12,16)
        high = post.vertices[:,1]>15
        post.vertices[high,1] = 23-abs(post.vertices[high,0])
        yield 'hammerpost',post
        for a,b in [(0,3.55),(3.55,11)]:
            yield 'principal',slope(a,b,23,.65,z-.28,z+.28).apply_scale([s,1,1])
        for args in [(7,7.28,3.4,4.12,.46),(.35,12,6.35,6.95,.48)]:
            for role,m in bow(*args,z):
                yield role,m.apply_scale([s,1,1])
        # Carved shield, petal bosses and pendant at the projecting nose.
        yield 'shield',stock(5.67,5.8,11.24,12.16,.94)
        for i in range(12):
            a = i*pi/6
            leaf = block(-.08,.08,.11,.39,-.052,.052)
            leaf.apply_transform([[1,0,0,s*5.59],[0,cos(a),-sin(a),11.7],[0,sin(a),cos(a),z],[0,0,0,1]])
            yield 'rose',leaf
        for j,w in enumerate((.17,.32,.48,.39,.54)):
            yield 'pendant',stock(6.1-w/2,6.1+w/2,10.4+.2*j,10.6+.2*j,w)
        for y in (12.1,13.55,15.32):
            yield 'band',stock(6.64,7.36,y,y+.12,.66)
    yield 'crown',block(-.35,.35,17.94,18.95,z-.22,z+.22)


def roof():
    for s in (-1,1):
        def sheet(a,b,h,t,l,r):
            return slope(a,b,h,t,l,r).apply_scale([s,1,1])
        for x in (0,2,4,6,8,10,11.4):
            for l,r in ([(-31,-2.5),(2.5,31)] if not x else [(-31,31)]):
                if not x and s<0:
                    continue
                yield 'purlin',sheet(x,x+.28,23.65,.36,l,r)
        for i in range(12):
            z = -30+i*5
            for x in (2,4,6,8):
                for end in (-1,1):
                    # Wind knees in the plane below common rafters, between principals.
                    knee = sheet(x+.28,x+2,23.65,.32,0,.1)
                    knee.vertices[:,2] += z+2.45+end*(2.17-1.97*_U)
                    yield 'wind',knee
        for j in range(124):
            z = -31+.5*j
            start = 2 if -2.5<=z<2.5 else 0
            yield 'common',sheet(start,12,24.01,.21,z+.17,z+.33)
            for i in range(start*3,36):
                yield ('slate','blue','lead')[(i*7+j*j+i*j)%3],sheet(i/3,(i+1)/3,24.22,.08,z,z+.5)
    for x in (-2,2):
        for z in (-2.35,0,2.35):
            yield 'lantern',block(x-.14,x+.14,21.65,26,z-.15,z+.15)
        for j in range(9):
            y = 22.5+j*.38
            blade = block(-.24,.24,-.05,.05,-2.5,2.5)
            blade.vertices[:,1] -= blade.vertices[:,0]*x*.26
            yield 'louvre',blade.apply_translation([x,y,0])
        yield 'cap',slope(0,2.55,28,.23,-2.85,2.85).apply_scale([x/2,1,1])
    for z in (-2.35,2.35):
        for sign in (-1,1):
            panel = block(0,2,26,28,z-.14,z+.14)
            panel.vertices[:,1] -= .98*panel.vertices[:,0]*(panel.vertices[:,1]>27)
            yield "gable",panel.apply_scale([sign,1,1])
        for j in range(9):
            y = 22.5+j*.38
            yield 'louvre',block(-1.86,1.86,y,y+.14,z-.14,z+.14)


def members():
    for z in range(-30,31,5):
        yield from frame(z)
    yield from roof()
    for j in range(60):
        for i in range(22):
            yield ('paving' if (i+j)%2 else 'flag'),block(i-11,i-10,-.2,0,j-30,j-29)
    for s in (-1,1):
        for i in range(12):
            z = -30+5*i
            for y,h in [(0,4),(10.8,11.4)]:
                yield 'ashlar',block(11,11.8,y,h,z,z+5).apply_scale([s,1,1])
            for offset in (0,4):
                yield 'ashlar',block(11,11.8,4,10.8,z+offset,z+offset+1).apply_scale([s,1,1])
            for k in range(6):
                l = z+1+k*.5
                yield 'mullion',block(11.2,11.6,4,10.8,l,l+.09).apply_scale([s,1,1])
                for j in range(10):
                    yield ('glass','amber','glass')[(j+k)%3],block(11.36,11.44,4+j*.68,4.68+j*.68,l+.09,l+.5).apply_scale([s,1,1])
        for z in range(-30,31,5):
            for j in range(6):
                yield 'buttress',block(11.8,13.6-.27*j,2*j,2*j+2,z-.6,z+.6).apply_scale([s,1,1])
        for i in range(-22,22):
            x = i*.5
            panel = block(x,x+.5,4.8 if abs(x+.25)<2.5 else 0,23.65,30.3,30.8)
            panel.vertices[:,1] -= abs(panel.vertices[:,0])*(panel.vertices[:,1]>20)
            yield 'gable',panel.apply_scale([1,1,s])
        for j in range(20):
            yield 'door',block(-2.5+j*.25,-2.25+j*.25,0,4.8,30.4,30.6).apply_scale([1,1,s])
