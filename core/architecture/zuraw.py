"""Żuraw-inspired timber port gate, metres Y up. Interpretive half-step brake."""
from math import pi, sin, cos
import numpy as np
from .kigumi import block, solid, _U, _V, _W
from .bonsho import rod
from .woolhall import cut_stock

PITCH = pi/8


def drive():
    z = [-.36,-.12,.12,.36]
    yield 'shaft',cut_stock([-6,6],[-.36,.26,.36],z,lambda i,j,k: not(j and k==1))
    yield 'barrel',cut_stock([-2,2],[-.6,-.36,.36,.46,.6],[-.6,*z,.6],
        lambda i,j,k: not(j==1 and 1<=k<=3 or j==2 and k==2))
    yield 'feather',block(-2.3,2.3,.26,.46,-.12,.12)


def sector(x,width,a,b,r,R):
    angle = a+(b-a)*_W
    radius = r+(R-r)*_V
    return solid(np.column_stack((x+width*_U,radius*np.cos(angle),radius*np.sin(angle))))


def brake(step):
    # Two staggered rings: drop one sliding dog after lifting both for indexing.
    for side in (0,1):
        x = -1.8+3.1*side
        for j in range(16):
            a = (j+(step+side)/2)*PITCH
            # Square barrel to true radial tooth root.
            t = (j+side/2+_W)*PITCH
            r = .6/np.maximum(abs(np.cos(t)),abs(np.sin(t)))
            tooth = sector(x,.5,a,a+PITCH,r,1.3+.45*_W)
            if side and j%4==1:
                # The staggered root straddles a barrel corner. Replace its
                # chord with two flats and split both end caps at the arris.
                vertices = tooth.vertices.tolist()
                faces = []
                angle = a+PITCH/2
                for u in (x,x+.5):
                    vertices.append([u,.6*np.sign(cos(angle)),.6*np.sign(sin(angle))])
                for face in tooth.faces:
                    if set(face)<= {0,1,4,5}:
                        continue
                    for i in range(3):
                        p,q,h = np.roll(face,-i)
                        if {p,q} in ({0,1},{4,5}):
                            mid = 8+p//4
                            faces.extend([(p,mid,h),(mid,q,h)])
                            break
                    else:
                        faces.append(face)
                tooth.vertices = vertices
                tooth.faces = faces+[(0,4,8),(8,4,9),(8,9,1),(1,9,5)]
            yield 'tooth',tooth
        dog = block(x+.05,x+.45,1.3,3.5,0,.28)
        dog.vertices[:,1] += (1-_V)*_W*.28*(1.75*cos(PITCH)-1.3)/(1.75*sin(PITCH))
        yield 'dog',dog.apply_translation([0,.55*((step+side)%2),0])


def engine():
    yield from drive()
    yield from brake(0)
    for s in (-1,1):
        x = 4*s
        yield 'boss',cut_stock([x-1,x+1],[-.64,-.36,.36,.64],[-.64,-.36,.36,.64],
                              lambda i,j,k: j!=1 or k!=1)
        for j in range(96):
            a = j*pi/48
            yield 'tread',sector(x-1.1,2.2,a,a+pi/48,4,4.18)
            if j%2==0:
                yield 'cleat',sector(x-1,2,a,a+pi/90,3.88,4)
            for u in (-1.28,1.1):
                yield 'felloe',sector(x+u,.18,a,a+pi/48,3.75,4.22)
            if j%8==0:
                for u in (-.97,.75):
                    yield 'spoke',rod([x+u,.6*cos(a),.6*sin(a)],[x+u,4*cos(a),4*sin(a)],.11)
        yield 'journal',rod([6*s,0,0],[7*s,0,0],.32)
        yield 'standard',block(6.5*s-.48,6.5*s+.48,-5.7,-.32,-.57,.57)
    for j in range(64):
        a = j*pi/32
        t = a+pi/32*_W
        yield 'stave',sector(-1.3,2.6,a,a+pi/32,.6/np.maximum(abs(np.cos(t)),abs(np.sin(t))),1)
    for j in range(-9,10):
        x = j*.13
        for i in range(32):
            a = i*pi/16
            yield 'rope',rod([x,1.06*cos(a),1.06*sin(a)],[x,1.06*cos(a+pi/16),1.06*sin(a+pi/16)],.06)
    yield 'rope',rod([1.17,0,-1.06],[1.17,-19,-1.06],.06)
    yield 'load',block(-.33,2.67,-21,-19,-2.4,.28)


def turret(cx):
    for j in range(128):
        a = (j+1-_U)*pi/64
        def course(r,y):
            return solid(np.column_stack((cx+r*np.cos(a),y,r*np.sin(a))))
        for k in range(64):
            t = (k+_V)/64
            yield 'kawara',course(9-8.8*t+.18*_W,25+13*t)
        if j%4==0:
            yield 'hip',course(8.7-8.6*_V+.28*_W,25+13*_V)
            yield 'post',course(7.6+.42*_W,25*_V)
        for k in range(5):
            yield 'belt',course(7.5+.65*_W,4.6+5*k+.4*_V)
            if j%8 not in (2,3):
                yield 'plaster',course(7.63+.25*_W,5*k+4.6*_V)
            else:
                for h in (0,3.6):
                    yield 'plaster',course(7.63+.25*_W,5*k+h+_V)
                yield 'window',course(7.65+.12*_W,5*k+1+2.6*_V)
    yield 'gilt',rod([cx,38,0],[cx,41,0],.27)
    yield 'flag',block(cx,cx+3,39,40.7,-.1,.1)


def members():
    yield 'water',block(-36,36,-1,-.8,-28,20)
    for j in range(-64,64):
        yield 'board',block(j/2,(j+1)/2,-.6,0,-9,16)
    for s in (-1,1):
        yield from turret(18*s)
        for z in (-8,-4,0,4,8):
            x = s*8
            yield 'post',block(x-.5,x+.5,0,30,z-.5,z+.5)
            m = block(x-.34,x+.34,8,17.4,z-.32,z+.32)
            m.vertices[:,2] -= 6*_V
            yield 'knee',m
        yield 'plate',block(8*s-.5,8*s+.5,17.4,18,-15,10)
        for i in range(-30,30):
            for j in range(64):
                t = (j+(_U if s<0 else 1-_U))/64
                yield 'kawara',solid(np.column_stack((s*(10-9.98*t),30+12*t+.2*_V,-4+(i+_W)*.4)))
        for j in range(-15,8):
            yield 'rafter',solid(np.column_stack((s*9.98*(_U if s>0 else 1-_U),
                29.6+12*(1-(_U if s>0 else 1-_U))+.4*_V,j+.24*_W)))
            yield 'stud',block(s*8-.17,s*8+.17,18,32,j,j+.22)
        z = -4+s*11
        for j in range(-32,33):
            x = j/4
            yield 'gable',block(x-.12,x+.12,30,41.9-abs(x)*1.2,z-.14,z+.14)
            if abs(j)>20 or abs(j)<8:
                yield 'oak',block(x-.12,x+.12,18,30,z-.14,z+.14)
        for h in (18,21,27,30,33,36,39):
            w = min(8.5,(42-h)/1.2)
            yield 'belt',block(-w,w,h,h+.34,z+.28*s-.14,z+.28*s+.14)
        for h in (21,24,27):
            for j in range(10):
                x = 2+.3*j
                for u in (-x,x):
                    yield 'lath',block(u-.06,u+.06,h,h+3,z-.1,z+.1)
    for j in range(-15,8):
        yield 'tie',block(-8,8,30,30.35,j,j+.26)
        for a,b in ([(-8,-1),(3,8)] if -11<=j<=-8 else [(-8,8)]):
            yield 'board',block(a,b,18,18.3,j,j+1)
    for x in (-6.5,6.5):
        yield 'joist',block(x-.45,x+.45,17.4,18,-15,8)
    for z in (-14,-12,-7,-4,0,4,7):
        yield 'carrier',block(-8,8,16.9,17.4,z-.2,z+.2)
    for z in (-9.25,-8.72):
        yield 'guide',block(-2.5,2.5,26.2,26.8,z,z+.25)
        for x in (-2.4,2.4):
            yield 'hanger',block(x-.1,x+.1,26.8,30,z,z+.25)
    for role,m in engine():
        yield role,m.apply_translation([0,24,-9])
