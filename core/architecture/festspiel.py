"""Festspielhaus: north axial stage, rising cavea and paired scenic flies."""
from math import sin, cos, pi, ceil
from .historic import Voids, oriented_profile
from .grammar import Bounds, paved_below

AXIS = -45 + 5.5*33/7
FLOOR = 22.05


def palace(c,X,Y,Z):
    c.PALETTE.update(basalt=(64,67,72,255),gold=(219,165,66,255),lapis=(44,72,124,255))
    def x(a):
        return X(AXIS+a)

    def bed(role,a,b,l,r,h,t,**tags):
        n = ceil((Y(t)-Y(h))/.72)
        for i in range(n):
            c.slab(role,x(min(a,b)),x(max(a,b)),Z(l),Z(r),Y(h+(t-h)*i/n),Y(h+(t-h)*(i+1)/n),**tags)

    def arcade(axis,u,z,w,n,h,t,r,spring,role='rib'):
        at,cross,f,d = (x(u),Z(z),X,Z(.8)) if axis=='x' else (Z(z),x(u),Z,X(.8))
        v = Voids(Y(h))
        for j in range(n):
            v.arch(f(w*((j+.5)/n-.5)),min(f(r),Y(t)-Y(spring)-.55),Y(h),Y(spring),.4,
                   f'fest:{axis}:{u}:{z}:{h}:{j}',role)
        if r>6:
            # Bond the spandrel into the abutment instead of balancing each
            # haunch on the narrow crescent immediately above the spring.
            bond = X(.55)
            v.specs[-1]['width'] += 2*bond
            c.ashlar('hall',(at,(Y(h)+Y(t))/2,cross),(X(w),Y(t)-Y(h),d),v.specs,'x','concept')
            _,half,level,ring,key,ink = v.arches[0]
            c.arch_head('hall','x',at,cross,d,half,level,ring,key,ink,spandrel_bond=bond,fest_arch=True)
            return
        c.run('tower' if h<22 else 'hall',axis,at,cross,f(w),Y(h),Y(t),d,v,
              grade='concept',fest_arch=True)

    # The fifth interval east of the west gable opens directly onto the bridge.
    bed('pavement',-2,2,11.6,30,21.65,FLOOR)
    for s in (-1,1):
        for h,t in ((-12,6),(6,21.65)):
            arcade('z',s*1.7,21,18,3,h,t,2.26,t-4.2)
        arcade('z',s*1.7,21,18,6,FLOOR,27,1,24.8)
        bed('dress',s*1.4,s*2,12,30,FLOOR,23)
    bed('roof',-2.2,2.2,12,30,27,27.5)
    for z in range(31,79,3):
        for h,t in ((-12,6),(6,21.65)):
            arcade('x',0,z,28,5,h,t,1.85 if z>=58 else 2.12,t-4.1)
    bed('pavement',-14,14,30,78,21.65,FLOOR)
    for z in (30.4,77.6):
        arcade('x',0,z,28,7,FLOOR,30,1.43,27)
        arcade('x',0,z,28,14,30,36,.55,34)
    for s in (-1,1):
        for h,t,n in ((FLOOR,30,7),(30,36,14)):
            arcade('z',13.6*s,44,28,n,h,t,9.8/n,t-2.8)
        bed('dress',13.3*s,14*s,33 if s==1 else 31,58,FLOOR,23)
    from .logen import build
    build(c,X,Y,Z,bed)
    # Two stair rises per bench. A level ambulatory bypasses the rake on both sides.
    for i in range(40):
        z = 54-.5*i
        h = FLOOR+.17*(i+1)
        bed('stair',-1,1,z-.5,z,FLOOR,h,fest_step=i)
        if i%2:
            for s in (-1,1):
                bed('terrace',s,s*10,z-.5,z+.5,FLOOR,h)
                for j in range(10):
                    u = s*(1.45+.9*j)
                    c.add('gate',(x(u),Y(h+.23),Z(z-.2)),(X(.83),Y(.46)-Y(0),Z(.55)),fest_seat=(s,i,j))
                    c.add('gold',(x(u),Y(h+.7),Z(z-.43)),(X(.83),Y(.48)-Y(0),Z(.12)))
    bed('dress',-10,10,33.6,34,FLOOR,30)
    # Close the south lunette in stepped ashlar below the first transverse rib.
    for i in range(-15,16):
        edge = (abs(i)+.5)*.8
        top = 36+5.48*(1-(edge/13.2)**2)**.5
        if top>36.1:
            bed('hall',i*.8-.4,i*.8+.4,30,30.8,36,top)
    # Segmented coffered barrel. The three receding rings frame one clear stage.
    for i in range(28):
        for j in range(39):
            profile = [(X((13.2+.8*d)*cos(k*pi/39)),Y(36+(6+d-.52*(not d and i%4==0))*sin(k*pi/39)))
                       for k,d in ((j,0),(j,1),(j+1,1),(j+1,0))]
            role = 'gold' if j==19 else 'rib' if i%4==0 else 'web'
            c.mesh(role,oriented_profile(profile,Z(1),'x',x(0),Z(30.5+i)),fest_shell=(i,j))
    for i in range(3):
        arcade('x',0,58.4+1.6*i,28,1,FLOOR,42,8-i*.6,30,'gold' if i!=1 else 'gate')
    bed('roof',-14,14,58,62,42,42.5)
    for s in (-1,1):
        for u in (9,13.6):
            for h,t in ((FLOOR,35),(35,48)):
                arcade('z',u*s,69.8,15.6,4,h,t,1.38,t-3)
        bed('roof',8.6*s,14*s,62,78,48,48.6)
        for z in (62.4,77.6):
            arcade('x',11.3*s,z,5.4,1,36 if z>70 else 42,48,1.8,45)
    # Independent diaphragms between drop planes carry the central roof flags.
    for z in (62.5,66,69.8,73.6,76.7):
        arcade('x',0,z,17.2,1,FLOOR,41,7.4,32.5)
    bed('roof',-8.6,8.6,62,78,41,41.6)
    arcade('x',0,77.6,17.2,5,36,41,1.16,38.6)
    # Each coloured border has two independent lines over paired sheaves.
    for i in range(4):
        z = 64+3.8*i
        h = 28+2*i
        bed('lapis' if i%2 else 'gate',-7,7,z-.15,z+.15,h,h+3,fest_drop=i)
        bed('gold',-7,7,z-.2,z+.2,h-.24,h)
        for s in (-1,1):
            # Weight guide standards carry the outboard end of the sheave girder.
            for u in (11.35,12.65):
                bed('framing',u*s-.15,u*s+.15,z-.2,z+.2,FLOOR,40)
            bed('framing',s*5.4,s*13.8,z-.2,z+.2,40,40.5)
            for u in (6.5,11.5):
                wheel = [(X(.5*cos(k*pi/12)),Y(39.5+.5*sin(k*pi/12))) for k in range(24)]
                c.mesh('gold',oriented_profile(wheel,Z(.24),'x',x(s*u),Z(z)),fest_wheel=(i,s,u))
            bed('press_iron',6.5*s,11.5*s,z-.06,z+.06,39.94,40.06,fest_line=(i,s,0))
            for j,(u,bottom) in enumerate(((6,h+3),(12,33-2*i))):
                bed('press_iron',u*s-.06,u*s+.06,z-.06,z+.06,bottom,39.5,fest_line=(i,s,j+1))
            bed('basalt',11.5*s,12.5*s,z-.5,z+.5,31-2*i,33-2*i,fest_weight=(i,s))


COUNTS = dict(fest_key=317,fest_seat=400,fest_shell=1092,fest_step=40,fest_wheel=16,
              fest_line=24,fest_weight=8,fest_drop=4)


def signature(p):
    q = p.parameters
    if q.get('fest_arch') and q.get('keystone'):
        return 'fest_key',q['opening_id']
    for tag in COUNTS:
        if tag in q:
            return tag,q[tag]


def intact(parts):
    groups = {k:set() for k in COUNTS}
    for p in parts:
        key = signature(p)
        if key:
            groups[key[0]].add(key[1])
    return all(len(groups[k])==n for k,n in COUNTS.items())


def route():
    def lane(a,b,l,r,h=34.05):
        return Bounds((AXIS+a,h,-r),(AXIS+b,h+2.05,-l))
    yield lane(-.45,.45,3,32.5)
    for z in (32,55):
        yield lane(-12,12,z,z+1)
    for s in (-1,1):
        yield lane(s*11.5-.5,s*11.5+.5,32,56)
    yield lane(-.6,.6,54,76)
    for i in range(40):
        yield lane(-.45,.45,53.5-.5*i,54-.5*i,34.05+.17*(i+1))


def clear(boxes):
    for f in route():
        near = [b for b in boxes if b.overlap(f,0)>0 and b.overlap(f,2)>0]
        if not paved_below(f,near) or any(b.intersects(f) for b in near):
            return False
    return True
