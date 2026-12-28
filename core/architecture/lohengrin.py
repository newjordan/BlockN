"""Lohengrin: a descent from the winter garden into a cliff opera house."""
from math import cos, sin, pi
from .grammar import Bounds, paved_below
from .historic import Voids, oriented_profile
from .hesperides import CENTER

SIDES = (-1,1)
BAYS = range(47,78,6)


def theatre(c,X,Y,Z):
    def x(a):
        return X(CENTER+a)

    def bed(role,a,b,l,r,h,t,**tags):
        c.slab(role,x(a),x(b),Z(-r),Z(-l),Y(h),Y(t),**tags)

    def across(z,lo,top,axes,half,spring,sill=0,width=30):
        v = Voids(Y(lo))
        radius = min(X(half),Y(top)-Y(spring)-.4)
        for a in axes:
            v.arch(X(a),radius,Y(lo+sill),Y(spring),.33,f'cliff:{z}:{lo}:{a}','rib')
        c.run('tower','x',x(0),Z(-z),X(width),Y(lo),Y(top),Z(.8),v,grade='concept',opera=True)

    # Three orders of ravine arches and the shallower scenery storey.
    for z in range(44,81,6):
        for lo,top in ((-11,-2),(-2,7),(7,16.25)):
            across(z,lo,top,range(-12,13,6),2.22,lo+5)
        across(z,16.65,21.65,(-5,0,5),1.72,19.2,width=17 if z in (68,74) else 30)
    bed('terrace',-15,15,43.6,80.4,16.25,16.65)
    bed('pavement',-15,15,43.6,68,21.65,22.05)
    bed('pavement',-9,9,68,77,21.65,22.05,stage=True)
    bed('pavement',-15,15,77,80.4,21.65,22.05)
    bed('pavement',-2,2,40.4,43.6,27.05,27.45)
    for s in SIDES:
        for lo,top in ((-11,27.05),(27.45,28.45)):
            c.run('dress','z',Z(-42),x(s*1.75),Z(3.2),Y(lo),Y(top),X(.5),grade='concept')
        bed('pavement',*sorted((s*11,s*15)),68,77,21.65,22.05)
        for i in range(30):
            top = 22.05-.18*(i+1)
            for j in range(2):
                bed('stair',*sorted((s*(9+j),s*(10+j))),68+.3*i,68.3+.3*i,top-.16,top,
                    scene_step=(s,i,j))
            if i<29:
                c.run('tower','x',x(s*10),Z(-68.15-.3*i),X(2),Y(16.65),Y(top-.16),Z(.3),grade='concept')
        for a in (8.8,11.2):
            c.run('gold','z',Z(-72.5),x(s*a),Z(9),Y(22.05),Y(23),X(.36))
        # Lower and upper royal loggias, separated from the outer passage by seats.
        for lo,top in ((22.05,27.05),(27.45,32.45)):
            for a in (8,14.6):
                v = Voids(Y(lo))
                for z in BAYS:
                    v.arch(Z(62-z),min(Z(2.1),Y(top)-Y(lo+2.45)-.38),Y(lo+(1 if a>10 else 0)),
                           Y(lo+2.45),.32,f'box:{s}:{z}:{lo}:{a}','gold' if a==8 else 'rib')
                    if a==8 and z<68:
                        for j in (-1,1):
                            bed('gate',*sorted((s*9,s*10)),z+j*1.3-.5,z+j*1.3+.5,lo,lo+.48,
                                box_seat=(s,lo,z,j))
                            bed('gold',*sorted((s*9.8,s*10)),z+j*1.3-.5,z+j*1.3+.5,lo+.48,lo+1.1)
                c.run('hall','z',Z(-62),x(s*a),Z(36),Y(lo),Y(top),X(.8),v,opera=True)
            if lo>25:
                c.run('gold','z',Z(-64.5),x(s*8),Z(31),Y(lo),Y(lo+.96),X(.25))
            bed('dress',*sorted((s*7.6,s*15)),44,80,top,top+.4)
        # Flying proscenium shafts frame the stage.
        for a in (6.4,7.15):
            for h,t,r,role in ((22.05,23,.42,'gold'),(23,31,.31,'rib'),(31,32.85,.45,'gold')):
                c.ring(role,x(s*a),Z(-67),X(r),.15,Y(h),Y(t),grade='concept')
    for z in (44,80):
        across(z,22.05,27.05,(-11,-5,0,5,11),1.6,24.6,0 if z==80 else 1)
        across(z,27.05,32.85,(-11,-5,0,5,11),1.6,30,.4 if z==44 else 1)
    # Rear foyer and fifteen pairs of half-metre treads. Seats face increasing z.
    bed('pavement',-7.6,7.6,44.4,49,27.05,27.45)
    for a in range(-6,7,3):
        c.run('hall','z',Z(-46.7),x(a),Z(4.6),Y(22.05),Y(27.05),X(.6),grade='concept')
    for i in range(30):
        z,top = 49+i*.5,27.45-.18*(i+1)
        if i<29:
            c.run('tower','x',x(0),Z(-z-.25),X(15.2),Y(22.05),Y(top),Z(.5),grade='concept',rake=i)
        if not i%2:
            for s in SIDES:
                for j in range(6):
                    a = s*(1.65+j*.9)
                    bed('gate',a-.4,a+.4,z,z+.5,top,top+.44,stall=(s,i,j))
                    bed('gold',a-.4,a+.4,z,z+.12,top+.44,top+.88)
    # A stepped crimson scene wall with gilt pipes below the open lunette.
    for j in range(-10,11):
        a = .55*j
        h = 30.5-.39*abs(j)
        c.run('gate','x',x(a),Z(-79.25),X(.55),Y(22.05),Y(h),Z(.46),grade='concept')
        c.run('gold','x',x(a),Z(-78.91),X(.18),Y(23),Y(h+.36),Z(.22),grade='concept')
        bed('gold',a-.265,a+.265,78.72,79.54,h,h+.23,scene_pipe=j)
    # Thirty-one voussoirs per transverse ring. Alternate deep red ribs every bay.
    for i in range(72):
        for k in range(31):
            profile = []
            for j,out in ((k,0),(k,1),(k+1,1),(k+1,0)):
                t = pi*j/31
                profile.append((X((7.6+.8*out)*cos(t)),Y(32.85+(5.8 if out else 5)*sin(t))))
            c.mesh('rib' if i%12 in (0,11) else 'web',
                   oriented_profile(profile,Z(.5),'x',x(0),Z(-44.25-.5*i)),opera_vault=(i,k))


def intact(parts):
    q = [p.parameters for p in parts]
    if len({p['opening_id'] for p in q if p.get('opera') and p.get('keystone')})!=194:
        return False
    return all(len({p[tag] for p in q if tag in p})==count for tag,count in
               [('box_seat',32),('scene_step',120),('stall',180),('rake',29),('opera_vault',2232),('stage',1),('scene_pipe',21)])


def route():
    def lane(a,b,l,r,y):
        return Bounds((CENTER+a,y+12,l),(CENTER+b,y+14.1,r))
    yield lane(-.6,.6,38,49,27.45)
    for i in range(30):
        yield lane(-.75,.75,49+i*.5,49.5+i*.5,27.45-.18*(i+1))
    yield lane(-1,1,64,78,22.05)
    for s in SIDES:
        for y,z in ((27.45,47),(22.05,65)):
            yield lane(*sorted((0,s*12)),z-.36,z+.36,y)
            yield lane(12*s-.56,12*s+.56,46,78,y)
        yield lane(*sorted((9*s,12*s)),66.9,68,22.05)
        for i in range(30):
            yield lane(10*s-.7,10*s+.7,68+.3*i,68.3+.3*i,22.05-.18*(i+1))
        yield lane(*sorted((0,s*10.7)),77,79,16.65)
    yield lane(-.72,.72,45,78,16.65)


def clear(boxes):
    local = [b for b in boxes if b.high[2]>38 and b.high[1]>=28 and b.low[1]<42]
    for f in route():
        near = [b for b in local if b.high[2]>f.low[2] and b.low[2]<f.high[2]]
        if not paved_below(f,near) or any(f.intersects(b) for b in near):
            return False
    return True
