"""Narita festival study: twelve suspended taiko on a stepped mountain dais."""
from math import pi, sin, cos
import numpy as np
from trimesh.transformations import rotation_matrix
from .bonsho import rod
from .garan import slope
from .hida import timber
from .kigumi import block
from .woolhall import cut_stock


def suspension():
    """Twin hangers. Drive each draw key along Z on a horizontal bed."""
    xs = [-3.4,-2.19,-1.91,1.91,2.19,3.4]
    yield 'yoke',cut_stock(xs,[6,6.7],[-.36,-.22,.22,.36],
                          lambda i,j,k:not (i in (1,3) and k==1))
    for x in (-2.05,2.05):
        hanger = cut_stock([-.23,-.14,-.09,.09,.14,.23],
                           [2.98,6,6.7,6.91,7.19],[-.22,.22],
                           lambda i,j,k:j==0 or 1<=i<=3 and (i,j)!=(2,2))
        key = block(-.09,.09,6.7,6.91,-.61,.61)
        for role,m in [('hanger',hanger),('kusabi',key)]:
            v = m.vertices
            mask = v[:,1]==6.91
            v[mask,1] += .12*v[mask,2]
            yield role,m.apply_translation([x,0,0])


def drum():
    yield from suspension()
    for s in (-1,1):
        x = 3*s
        yield 'pier',block(x-.4,x+.4,0,6,-.39,.39)
        yield 'axle',rod([1.61*s,3.25,0],[2.42*s,3.25,0],.145)
        yield 'hide',rod([0,3.25,s*1.4],[0,3.25,s*1.47],1.46)
    # Radial stave edges share a plane, with a maximum belly at midspan.
    for i in range(40):
        a = i*pi/20
        for j in range(-4,4):
            m = block(-1,1,0,.13,j*.35,(j+1)*.35)
            v = m.vertices
            v[:,1] += 1.61-.28*(v[:,2]/1.4)**2
            v[:,0] *= v[:,1]*np.tan(pi/40)
            m.apply_transform(rotation_matrix(a,[0,0,1]))
            yield 'lacquer' if i%2 else 'keyaki',m.apply_translation([0,3.25,0])
        for s in (-1,1):
            x,y = 1.35*cos(a),3.25+1.35*sin(a)
            yield 'stud',rod([x,y,s*1.47],[x,y,s*1.53],.052)


def face(w,top):
    for role,m in drum():
        yield role,m.apply_translation([0,0,w-3])
    for x in range(-w,w,2):
        if abs(x)>=4:
            yield 'post',block(x-.24,x+.24,0,7.5,w-.24,w+.24)
            for j in range(3):
                r = .38+j*.24
                yield 'arm',block(x-r,x+r,7.5+j*.23,7.73+j*.23,w-r*.45,w+r*.45)
            if x not in (-w,):
                for s in (-1,1):
                    yield 'brace',timber([x,5.8,w],[x+s,7.5,w],.09)
        for j in range(8):
            a = x+j*.25
            yield 'spindle',block(a-.04,a+.04,0,1.23,w+.47,w+.55)
        if x%4==0:
            yield 'lamp',rod([x,5.9,w],[x,7.5,w],.48)
            for h in (5.86,6.14,7.23,7.46):
                yield 'band',rod([x,h,w],[x,h+.08,w],.5)
    for h in (.25,1.18,7.5,8.19):
        z = w+.51 if h<2 else w
        yield 'rail',block(-w-.6,w+.6,h,h+.17,z-.12,z+.12)
    # Four trapezoids meet on hip lines. Lower roofs leave a square well.
    outer = w+3
    inner = .22 if top else w-3
    def height(x,z):
        return 8.05+.051*(outer-z)**2+1.24*(x/outer)**4
    for j in range(20):
        a,b = np.linspace(inner,outer,21)[j:j+2]
        for i in range(-36,36):
            role,m = slope('cap' if i%3==0 else 'kawara',i/36,(i+1)/36,a,b,
                           lambda x,z:height(x*z,z),.19 if i%3==0 else .13)
            m.vertices[:,0] *= m.vertices[:,2]
            yield role,m
        for i in range(-12,12):
            yield 'rafter',timber(*([i*z/12,height(i*z/12,z)-.1,z] for z in (a,b)),.095)
        yield 'ridge',timber([a,height(a,a)+.16,a],[b,height(b,b)+.16,b],.2)


def members():
    for j in range(6):
        w = 22-j
        yield 'ishi',block(-w,w,j,j+1,-w,w)
    for j in range(36):
        z = -31+j*.4
        yield 'tread',block(-5,5,0,(j+1)/6,z,z+.4)
        for s in (-1,1):
            yield 'baluster',block(s*5-.09,s*5+.09,j/6,j/6+1.4,z,z+.18)
    for s in (-1,1):
        yield 'rail',timber([5*s,1.4,-31],[5*s,7.4,-16.6],.12)
    for n,w in enumerate((12,10,8)):
        y = 6+10*n
        for x in range(-w+2,w-1,2):
            for z in range(-w+2,w-1,2):
                if max(abs(x),abs(z))==w-2 and min(abs(x),abs(z))>=4:
                    yield 'core',block(x-.27,x+.27,y,y+9.4,z-.27,z+.27)
            yield 'joist',block(x-.2,x+.2,y+9.4,y+9.82,-w+1,w-1)
        for j in range(8*(w+1)):
            z = -w-1+j*.25
            yield 'board',block(-w-1,w+1,y-.18,y,z,z+.247)
        for i in range(4):
            mat = rotation_matrix(i*pi/2,[0,1,0])
            mat[1,3] = y
            for role,m in face(w,n==2):
                yield role,m.apply_transform(mat)
    yield 'spire',rod([0,35.82,0],[0,45,0],.34)
    for i in range(9):
        yield 'shachi',rod([0,41+i*.4,0],[0,41.16+i*.4,0],1.18-.09*i)
