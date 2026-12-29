"""Falun copper bourse — speculative seven-shaft timber headworks, metres Y up."""
from math import pi, cos, sin, tan, hypot
from trimesh.transformations import rotation_matrix
from .akita import rod
from .kigumi import block
from .woolhall import cut_stock
from .garan import slope


def collar(draw=.012):
    """Split hub. Positive draw models the free tongue bores before driving;
    zero models seated, compressed fibres and straight square pegs."""
    xs = [-1.2,-1,-.65,-.45,.45,.65,1,1.2]
    zs = [-.45,-.2,-.08,.08,.2,.45]
    def tongue(i,k):
        return i in (1,5) and 1<=k<=3
    for top in (True,False):
        d = draw if top else 0
        ys = [-1.2,-.94,-.72+d,-.56+d,-.45,0,.45,1.2]
        def keep(i,j,k):
            if i==3 and 4<=j<=5 or j==2 and k==2 and i!=3:
                return False
            return top == (j>=5 or (j>=1 and tongue(i,k)))
        yield 'fork' if top else 'bed',cut_stock(xs,ys,zs,keep)
    for s in (-1,1):
        yield 'peg',block(.45,1.32,-.72,-.56,-.08,.08).apply_scale((s,1,1))


def drum():
    yield 'shaft',block(-.45,.45,-.45,.45,-4,4)
    for s in (-1,1):
        z = 2.4*s
        yield 'journal',rod((0,0,4*s),(0,0,5.6*s),.44)
        for role,m in collar(0):
            yield role,m.apply_translation((0,0,z))
        for j in range(12):
            a = j*pi/6
            r = 1.2/max(abs(cos(a)),abs(sin(a)))
            yield 'spoke',rod((r*cos(a),r*sin(a),z),(3*cos(a),3*sin(a),z),.15)
    for j in range(48):
        m = block(3,3.22,-1,1,-3,3)
        m.vertices[:,1] *= m.vertices[:,0]*tan(pi/48)
        yield 'lag' if j%2 else 'board',m.apply_transform(rotation_matrix(j*pi/24,[0,0,1]))


R = 3.32
PITCH = .22


def line(turns,drop):
    """Dead end at back flange. One revolution unwound pays one helical turn."""
    for i in range(turns*32+1):
        a = (i-turns*32)*pi/16
        yield R*cos(a),R*sin(a),-2+i*PITCH/32
    yield R,-drop-(14-turns)*hypot(2*pi*R,PITCH),-2+turns*PITCH


def machinery(h):
    yield from drum()
    path = list(line(14,h-6))
    for a,b in zip(path,path[1:]):
        yield 'hemp',rod(a,b,.082)
    x,y,z = path[-1]
    for s in (-1,1):
        yield 'bail',rod((x,y,z),(x+s,y-1.6,z),.07)
        yield 'bearing',block(-.85,.85,-.94,-.44,4.2,5.4).apply_scale((1,1,s))
        for t in (-1,1):
            yield 'leg',block(t*1.65-.3,t*1.65+.3,1-h,-1.5,4.45,5.15).apply_scale((1,1,s))
        yield 'lintel',block(-2,2,-1.5,-.94,4.35,5.25).apply_scale((1,1,s))
    for k in range(24):
        a = k*pi/12
        yield 'bucket',rod((x+cos(a),y-3.6,z+sin(a)),(x+cos(a),y-1.6,z+sin(a)),.13)
    yield 'ore',rod((x,y-3.6,z),(x,y-1.8,z),.88)


def crown(h):
    # Two break pitches, four mitred trapezoidal fields per course.
    for side in range(4):
        turn = rotation_matrix(side*pi/2,[0,1,0])
        for j in range(20):
            r = 9-.44*j
            for k in range(16):
                m = block(k/8-1,(k+1)/8-1,0,.16,r-.44,r)
                x,y,z = m.vertices.T
                x *= z
                y += h+.55*(9-z)+1.25*(6.8-z).clip(min=0)
                yield 'copper' if j%5 else 'seam',m.apply_transform(turn)
    yield 'gold',rod((0,h+12,0),(0,h+17,0),.18)
    yield 'flag',block(0,2.5,h+15,h+16.5,-.09,.09)


def tower(n):
    h = 5*n+1
    yield from crown(h)
    for role,m in machinery(h-5):
        yield role,m.apply_translation((0,h-5,0))
    for i in range(48):
        yield 'board',block(-8,8,.74,1,i/3-8,(i+1)/3-8)
    for side in range(4):
        turn = rotation_matrix(side*pi/2,[0,1,0])
        def put(role,m):
            return role,m.apply_transform(turn)
        yield put("plate",block(-7.81,7.81,h-.42,h,7.16,7.82))
        yield put(*slope("eave",-7.8,7.8,7.2,7.8,lambda x,z:h,.66))
        for x in (-7.5,-2.5,2.5):
            yield put('ishi',block(x-.55,x+.55,0,.74,6.95,8.05))
            yield put('post',block(x-.31,x+.31,1,h,7.19,7.81))
        for j in range(n):
            y = 1+5*j
            yield put('trim',block(-8,8,y+4.58,y+5,7.82,8.12))
            for x in (-5,0,5):
                if j==0 and x==0:
                    continue
                for s in (-1,1):
                    yield put('brace',rod((x-2.5*s,y,7.3),(x+2.5*s,y+4.6,7.3),.16))
                if j in (n-1,n-2):
                    continue
                for k in range(-8,8):
                    a = x+k*.3125
                    window = -3<=k<3
                    yield put('glass' if window else ('red' if k%2 else 'rust'),
                              block(a,a+.307,y,y+4.58,7.82,7.98))
                for k in range(6):
                    yield put('trim',block(x-1,x+1,y+k*.87,y+k*.87+.09,8,8.08))
                for a in (x-1,x,x+1):
                    yield put('trim',block(a-.06,a+.06,y,y+4.58,7.98,8.1))


def exchange():
    # Continuous rear trading nave, ore lots on trestles.
    for i in range(70):
        x = 2*i-70
        yield 'board',block(x,x+2,.68,1,8,26)
        for z in (9,25):
            yield 'post',block(x-.2,x+.2,1,9,z-.2,z+.2)
        for j in range(40):
            z = 7+j*.5
            yield slope('kawara',x,x+2,z,z+.5,lambda x,z:14-.6*abs(z-17),.18)
        for z in (12,16,21):
            yield 'board',block(x,x+1.96,2,2.2,z,z+1.5)
            for a in (.2,1.7):
                yield 'leg',block(x+a,x+a+.16,1,2,z,z+1.5)
            for k in range(10):
                a = x+.37*(k%5)
                b = z+.68*(k//5)
                yield 'ore',block(a,a+.32,2.2,2.45,b,b+.59)


def members():
    yield from exchange()
    for i in range(-3,4):
        for role,m in tower(9-abs(i)):
            yield role,m.apply_translation((20*i,0,0))
