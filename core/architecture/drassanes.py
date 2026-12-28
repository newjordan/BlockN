"""Barcelona royal shipyard fantasia: eight timber diaphragmed bays, metre Y up."""
from math import pi, cos, sin
from .kelantan import slope
from .kigumi import block
from .woolhall import cut_stock


def pendant():
    """Twin tusks driven from opposite faces, flat backs against tie soffit."""
    yield 'tie',cut_stock([-12.5,-.46,.46,12.5],[16,16.9],[-.51,-.32,.32,.51],
                          lambda i,j,k: i!=1 or k!=1)
    p = cut_stock([-.6,-.46,-.36,-.14,.14,.36,.46,.6],
                  [14.85,15.62,16,16.9,26],[-.6,-.32,.32,.6],
                  lambda i,j,k: j==3 or (k==1 and 0<i<6 and not (j==1 and i in (2,4))))
    for s in (-1,1):
        key = block(.25*s-.11,.25*s+.11,15.62,16,-1,1)
        for m in (key,p):
            x,y,z = m.vertices.T
            lip = (y==15.62)&(s*x>=.139)&(s*x<=.361)
            y[lip] += s*.18*z[lip]
        yield 'tusk',key
    yield 'pendant',p


def diaphragm():
    yield from pendant()
    for s in (-1,1):
        for d,h in ((12,16),(20,10)):
            x = s*d
            yield 'ishi',block(x-.85,x+.85,0,.8,-.85,.85)
            yield 'mast',block(x-.48,x+.48,.8,h,-.48,.48)
            for i in range(4):
                r = .52+.13*i
                yield 'capital',block(x-r,x+r,h-1+i*.25,h-.75+i*.25,-r,r)
        yield 'principal',slope(.6*s,12*s,25.45,16.9,-.34,.68,.55)
        yield 'strut',slope(.6*s,6*s,17.7,21.4,-.22,.44,.43)
        yield 'aisle',slope(12.48*s,20*s,13.76,10,-.36,.72,.54)
        # Bent ribs and individually cut spandrel studs under the tie.
        for i in range(24):
            a,b = .46+i*.461,.46+(i+1)*.461
            def spring(x):
                return 15.38-.061*(x-.46)**2
            yield 'rib',slope(a*s,b*s,spring(a),spring(b),-.31,.62,.62)
            if i>0:
                m = block(s*a-.09,s*a+.09,0,16,-.14,.14)
                x,y,_ = m.vertices.T
                y[y==0] = spring(abs(x[y==0]))+.62
                yield 'stud',m


def galley(stage):
    """Successive building stages: open floors, half planking, full sheer strake."""
    yield 'keel',block(-.21,.21,0,1,-30,30)
    for i in range(-30,31):
        yield "stem",block(-.21,.21,1,1.15+1.536*(i/30)**4,i-.1,i+.1)
    for s in (-1,1):
        for i in range(60):
            z = i-30
            for j in range(14):
                for role,a,b,t in [('frame',0,.23,-.19),('strake',0,1,.12)]:
                    if role=='strake' and j>=stage:
                        continue
                    m = block(min(0,t),max(0,t),j,j+1,z+a,z+b)
                    x,y,u = m.vertices.T
                    fullness = 1-.96*(u/30)**4
                    x[:] += s*(.21+3.72*fullness*(1-(1-y/14)**3))
                    if s<0:
                        x[:] -= t
                    y[:] = .8+y*.31+1.6*(1-fullness)
                    yield role,m


def members():
    yield 'sea',block(-32,32,-1,-.6,-58,38)
    yield 'quay',block(-24,24,-.6,0,-39,35)
    for z in range(-32,33,8):
        for role,m in diaphragm():
            yield role,m.apply_translation([0,0,z])
    for x,stage in [(-16,7),(0,14),(16,0)]:
        for role,m in galley(stage):
            if x:
                m.vertices[:,0] *= .75
            yield role,m.apply_translation([x,0,0])
    yield 'ridge',block(-.3,.3,26,26.9,-34,34)
    for s in (-1,1):
        for start,end,h,pitch,n in [(0,13,26.9,.75,32),(12,21,20.99,.5,22)]:
            for j in range(n):
                a = start+(end-start)*j/n
                b = start+(end-start)*(j+1)/n
                if j%4==1:
                    yield 'purlin',slope(a*s,(a+.26)*s,h-pitch*a-.45,h-pitch*(a+.26)-.45,-34,68,.27)
                for i in range(170):
                    yield 'kawara',slope(a*s,b*s,h-pitch*a,h-pitch*b,-34+i*.4,.4,.12)
            for z in range(-34,35):
                yield 'rafter',slope(start*s,end*s,h-pitch*start-.18,h-pitch*end-.18,z-.08,.16,.18)
        for d,h in [(12,14),(20,10)]:
            x = s*d
            yield 'plate',block(x-.31,x+.31,h,h+.43,-33,33)
        for i in range(8):
            z = -32+i*8
            for j in range(23):
                u = z+.5+j*.3
                yield 'louvre',block(20*s-.1,20*s+.1,6.5+1.6*sin(pi*j/22),10,u,u+.2)
                yield 'clerestory',block(12*s-.1,12*s+.1,14.43,16,u,u+.17)
        # Pierced wheel within the end truss, alternating Catalan red and gold rays.
        for i in range(48):
            a = 2*pi*i/48
            m = block(-.055,.055,.32,2.95,-.11,.11)
            x,y,z = m.vertices.copy().T
            m.vertices[:] = list(zip(x*cos(a)-y*sin(a),20.95+x*sin(a)+y*cos(a),z+s*33))
            yield ('gold' if i%2 else 'red'),m
            m = block(-1,1,2.95,3.21,-.15,.15)
            x,y,z = m.vertices.copy().T
            x *= y*.06554346
            m.vertices[:] = list(zip(x*cos(a)-y*sin(a),20.95+x*sin(a)+y*cos(a),z+s*33))
            yield 'rim',m
