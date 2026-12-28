"""Siljan midsummer carillon. Imagined Dalarna lake palace, metres Y up."""
from math import sin, cos, pi
import numpy as np
import trimesh
from trimesh.transformations import rotation_matrix
from .akita import rod
from .garan import place
from .kigumi import block, solid, wedged_bent, _U, _V, _W
from .woolhall import cut_stock


def headstock():
    """Oak yoke; draw the opposed cotters along Z across both tenons."""
    yield 'yoke',cut_stock([-4.6,-1.1,-.5,.5,1.1,4.6],[-.6,.6],[-.55,-.24,.24,.55],
                           lambda i,j,k: k!=1 or i not in (1,3))
    for s in (-1,1):
        x = .8*s
        hanger = cut_stock([x-.3,x-.14,x+.14,x+.3],[-1.4,.6,.9,1.2],[-.24,.24],
                           lambda i,j,k: i!=1 or j!=1)
        key = block(x-.14,x+.14,.6,.9,-.86,.86)
        for m in (hanger,key):
            top = m.vertices[:,1]==.9
            m.vertices[top,1] += s*.15*m.vertices[top,2]
        yield 'hanger',hanger
        yield 'cotter',key
        yield 'pivot',rod((4.6*s,0,0),(6.1*s,0,0),.4)


def swing(angle):
    turn = rotation_matrix(angle,[1,0,0])
    for role,m in headstock():
        yield role,m.apply_transform(turn)
    # Continuous hollow casting, flat table under hanger feet.
    profile = [(0,-1.4),(1.3,-1.4),(1.55,-1.7),(1.8,-3.7),(2.2,-4.7),
               (2.8,-5.2),(2.8,-5.45),(2.43,-5.45),(1.92,-4.8),
               (1.58,-3.7),(1.32,-1.98),(0,-1.98)]
    bell = trimesh.creation.revolve(profile[::-1],sections=64)
    bell.apply_transform(rotation_matrix(-pi/2,[1,0,0]))
    yield 'bronze',bell.apply_transform(turn)
    yield 'tongue',rod((0,-1.98,0),(0,-5.7,0),.14).apply_transform(turn)
    ball = trimesh.creation.icosphere(subdivisions=2,radius=.47)
    yield 'tongue',ball.apply_translation((0,-5.7,0)).apply_transform(turn)


def pt(i,r,h):
    return r*cos(i*pi/4),h,r*sin(i*pi/4)


def face(i,r,R,h,H,u=0,v=1,rise=0):
    t = u+(v-u)*_W
    d = r+(R-r)*_U
    a,_,b = pt(i,1,0)
    c,_,e = pt(i+1,1,0)
    return solid(np.column_stack((d*(a+t*(c-a)),h+(H-h)*_V+rise*_U,d*(b+t*(e-b)))))


def tower(h,angle):
    for role,m in swing(angle):
        yield role,m.apply_translation((0,h,0))
    for s in (-1,1):
        x = 5.45*s
        journal = trimesh.creation.annulus(.41,.82,height=.9,sections=48)
        journal.apply_transform(rotation_matrix(pi/2,[0,1,0]))
        yield 'journal',journal.apply_translation((x,h,0))
        yield 'king',block(x-.45,x+.45,0,h-.82,-.46,.46)
        yield 'knee',rod((x,h-4,0),(7*s,h-1,0),.29)
    yield 'ishi',rod((0,-.6,0),(0,0,0),8.6)
    yield 'board',rod((0,5.7,0),(0,6,0),8.5)
    for i in range(8):
        yield 'mast',rod(pt(i,7,0),pt(i,7,h+3),.36)
        for y in range(0,h-7,6):
            for j in (i,i+1):
                yield 'brace',rod(pt(j,7,y),pt(2*i+1-j,7,y+6),.18)
            if y!=6:
                for k in range(20):
                    if 7<=k<13 and y==0:
                        continue
                    yield 'red',face(i,7.36,7.5,y,y+5.96,k/20,(k+.95)/20)
            yield 'tie',face(i,6.6,7.65,y+5.6,y+6)
        for y in (h-7,h+2.5):
            yield 'tie',face(i,6.6,7.65,y,y+.5)
        yield 'walk',face(i,4.7,9,h-7,h-6.7)
        yield 'knee',rod(pt(i,7,h-10),pt(i,9,h-7),.2)
        yield 'trim',rod(pt(i,9,h-5),pt(i+1,9,h-5),.12)
        for k in range(18):
            yield 'red',face(i,8.84,9,h-6.7,h-5,k/18,(k+.48)/18)
        yield 'spar',rod(pt(i,7,h+3),pt(i,.36,h+23),.22)
        yield "collar",face(i,3.3,4.8,h+7.7,h+8)
        for r,R,y,Y,n in [(10,7.5,10,12,6),(10,7.5,h-10,h-8,6),
                          (10,6,h+2,h+5,9),(6,3.6,h+5,h+8,7),
                          (4.8,2,h+8,h+14,12),(2,.28,h+14,h+24,16)]:
            yield 'hip',rod(pt(i,r,y),pt(i,R,Y),.17)
            for j in range(n):
                d = (R-r)/n
                dy = (Y-y)/n
                a = y+dy*(j+1)
                for k in range(14):
                    yield 'trim' if not j else 'shingle',face(i,r+d*(j+1),r+d*j,a,a+.14,k/14,(k+1)/14,-dy)
    yield 'gilt',rod((0,h+23,0),(0,h+29,0),.19)
    yield 'gilt',rod((-1.2,h+27,0),(1.2,h+27,0),.14)


def bridge():
    for j in range(5):
        x = 8+3*j
        for role,m in wedged_bent(2,0,-.6,5.7):
            yield role,m.apply_transform(rotation_matrix(pi/2,[0,1,0])).apply_translation((x,0,0))
        if j==4:
            break
        for s in (-1,1):
            yield 'sill',rod((x,5.5,2*s),(x+3,5.5,2*s),.22)
            yield 'brace',rod((x,0,2*s),(x+3,5.4,2*s),.19)
            yield 'trim',rod((x,7.3,2*s),(x+3,7.3,2*s),.1)
        for k in range(12):
            a = x+k/4
            yield 'board',block(a,a+.247,5.7,6,-2.25,2.25)
            for s in (-1,1):
                yield 'red',rod((a,6,2*s),(a,7.3,2*s),.065)


def members(angle=.32):
    yield from tower(36,angle)
    for i in range(6):
        a = i*pi/3
        yield from place(tower(24,(-1)**i*angle),28*cos(a),28*sin(a))
        for role,m in bridge():
            yield role,m.apply_transform(rotation_matrix(-a,[0,1,0]))
