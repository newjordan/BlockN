"""Imagined Māori-inspired coastal meeting ground. Abstract relief only.
Invented flax loops through pierced tongues; solid wraps, not fibre simulation.
"""
from math import pi
from trimesh.transformations import rotation_matrix
from .kigumi import block
from .woolhall import cut_stock


def pitch(m):
    x,y,_ = m.vertices.T
    y[:] -= .55*(abs(x)-.6).clip(min=0)
    return m


def crown():
    """Blind opposed pockets; each loop threads its tongue and exits two chimneys."""
    def keep(i,j,k):
        pocket = i!=3 and j==1 and k==2
        chimney = i in (1,5) and j>=1 and k in (1,3)
        return not (pocket or chimney)
    yield 'spine',cut_stock([-.6,-.44,-.32,-.2,.2,.32,.44,.6],
        [0,.3,.7,1],[-1,-.26,-.18,.18,.26,1],keep)
    for s in (-1,1):
        rib = cut_stock([.2,.32,.44,.6,12],[.2,.3,.44,.52,.7,.8],
            [-.3,-.18,.18,.3],lambda i,j,k: i==3 or
            (k==1 and j in (1,2,3) and not (i==1 and j==2)))
        loop = cut_stock([.32,.44],[.44,.52,1,1.08],[-.26,-.18,.18,.26],
                         lambda i,j,k: j!=1 or k!=1)
        for role,m in [('rib',pitch(rib)),('flax',loop)]:
            yield role,m.apply_scale([s,1,1])


def hall():
    for j in range(96):
        z = j*.5-24
        yield 'board',block(-10.5,10.5,0,.3,z,z+.5)
    stock = list(crown())
    for z in range(-23,24,2):
        for role,m in stock:
            yield role,m.copy().apply_translation([0,12,z])
        if z in (-23,-15,-1,13,23):
            yield 'heart',block(-.48,.48,.3,12,z-.45,z+.45)
        for s in (-1,1):
            x = 10*s
            yield 'red',block(x-.3,x+.3,.3,6.35,z-.3,z+.3)
            plate = block(x-.3,x+.3,-5.65,.2,-1,1)
            X,Y,_ = plate.vertices.T
            Y[Y>0] -= .55*(abs(X[Y>0])-.6)
            yield 'sill',plate.apply_translation([0,12,z])
            for j in range(11):
                a = j+.75
                # Raised alternating lozenges on both exposed faces of the rib.
                for face in (-1,1):
                    m = block(a,a+.8,.31,.69,-.05,.05)
                    X,Y,_ = m.vertices.T
                    Y[:] += (.21 if j%2 else -.21)*(X-a-.4)
                    yield 'bone' if j%2 else 'ink',pitch(m).apply_scale([s,1,1]).apply_translation([0,12,z+.35*face])
    for s in (-1,1):
        for k in range(1,12):
            for z in range(-23,23,2):
                m = block(k,k+.16,.62,.8,z+.3,z+1.7)
                yield 'runner',pitch(m).apply_scale([s,1,1]).apply_translation([0,12,0])
        for j in range(96):
            z = j*.5-24
            for k in range(24):
                a = .6+.48*k
                m = block(a,a+.48,.8,1+.05*(j%2),z,z+.5)
                color = ('reed','rush','gold')[(j*3+k+j//3)%3]
                yield 'red' if j in (0,95) else color,pitch(m).apply_scale([s,1,1]).apply_translation([0,12,0])
        for z in range(-15,23,2):
            for j in range(7):
                u = z+.3+.2*j
                for k in range(12):
                    if k in (5,6,7) and z%6==3:
                        continue
                    role = ('bone','ink','red','ink')[(abs(j-3)+k)%4]
                    yield role,block(10*s-.1,10*s+.1,.3+k*.5,.8+k*.5,u,u+.2)
            yield 'sill',block(10*s-.1,10*s+.1,6.3,6.35,z+.3,z+1.7)
        for j in range(12):
            yield 'mat',block(*sorted([s*4,s*9]),.3,.38,-14+3*j,-11.2+3*j)
    for z in (-15,23):
        for j in range(-20,20):
            a = j*.5
            if j in (-1,0):
                continue
            door = z<0 and -9<=j<-3
            window = z<0 and 4<=j<12
            m = block(max(-9.7,a),min(9.7,a+.5),5 if door or window else .3,12.2,z-.12,z+.12)
            x,y,_ = m.vertices.T
            y[y>10] -= .55*(abs(x[y>10])-.6).clip(min=0)
            if j in (-2,1):
                y[y>10] = 12
            yield 'red' if j%3 else 'heart',m
            if window:
                yield 'board',block(a,a+.5,.3,2,z-.12,z+.12)
                yield 'ink',block(a,a+.09,2,5,z-.1,z+.1)
    # Broad carved verge and freestanding pierced crest above the porch.
    for s in (-1,1):
        m = block(0,12.6,-.36,1.2,-24.36,-24)
        yield 'red',pitch(m).apply_scale([s,1,1]).apply_translation([0,12,0])
        for j in range(24):
            a = j*.5+.4
            m = block(a,a+.28,-.12,.92,-24.46,-24.36)
            m.vertices[:,0] += .22*m.vertices[:,1]*(-1)**j
            yield 'bone',pitch(m).apply_scale([s,1,1]).apply_translation([0,12,0])
    yield 'heart',cut_stock([-.8,-.5,.5,.8],[13.2,13.6,14.6,15,16,16.4],
                           [-24.36,-24],lambda i,j,k:i!=1 or j%2==0)


def members():
    yield 'ground',block(-50,50,-1,0,-60,30)
    yield 'sea',block(-52,52,-1.3,-.3,-72,-60)
    stock = list(hall())
    for role,m in stock:
        yield role,m.copy()
    for s in (-1,1):
        turn = rotation_matrix(s*pi/2,[0,1,0])
        for role,m in stock:
            yield role,m.copy().apply_scale(.62).apply_transform(turn).apply_translation([32*s,0,-40])
