"""Brunnenstein: horse-yard reservoir, gravity leat and four-turn draw well."""
from math import pi, cos, sin
from .historic import sector_mesh, Voids
from .grammar import Bounds
from .panzerhof import check_routes

D = pi/24
SIDES = (-1,1)


def well(c,X,Y,N):
    def block(role,x,z,w,d,y,t,*tag):
        c.member(role,X(x-w/2),X(x+w/2),Y(y),Y(t),N(-z-d/2),N(-z+d/2),
                 **({'well':tag} if tag else {}))

    def flag(a,b,z,d,y,role='pavement'):
        c.slab(role,X(a),X(b),N(-d),N(-z),Y(y-.4),Y(y),module=1)

    # The reservoir is sunk between the two shoulders of the turning yard.
    c.core(X(596),X(608),0,Y(27),N(-139),N(-129),role='crag')
    flag(596,608,129,139,27.4)
    for a,b,z,d in [(596,608,129,133),(596,608,138,139),(596,597,133,138),(607,608,133,138)]:
        c.core(X(a),X(b),Y(27.4),Y(31),N(-d),N(-z),role='crag')
        flag(a,b,z,d,31.4)
    flag(597,607,133,138,30.8,'cannon')
    for z in (129.3,132.7,138.7):
        c.run('dress','x',X(602),N(-z),X(12),Y(31.4),Y(32.35),N(.6))
    for x in (596.5,607.5):
        c.run('tower','z',N(-135.5),X(x),N(5),Y(31.4),Y(32.35),X(1))
    # Two orders of arches; the short upper spans land on a continuous spandrel.
    for i in range(8):
        z=129.5+i
        for k,(base,top,n,r,spring) in enumerate(((0,18,2,3.8,13),(18,31,4,1.8,28))):
            v=Voids(Y(base))
            for j in range(n):
                v.arch(X((j+.5)*23/n-11.5),min(X(r),Y(top-spring-.6)),Y(base),Y(spring),X(.5),f'leat.{i}.{k}.{j}','rib')
            c.run('curtain','x',X(619.5),N(-z),X(23),Y(base),Y(top),N(1),v)
    flag(608,632.2,129,137,31.4)
    for x,z,length in ((609,129.3,2),(622,129.3,18),(619.5,136.7,23)):
        c.run("tower","x",X(x),N(-z),X(length),Y(31.4),Y(32.6),N(.6))
    for j in range(27):
        x=606.5+j
        h=32.4+j*.034
        if j:
            for k in range(3):
                block('tower',x,135.3,1,1.5,31.4+k*(h-31.4)/3,31.4+(k+1)*(h-31.4)/3,'bed',j,k)
        else:
            block('dress',x,135.3,1,1.5,h-.28,h,'bed',j)
        block('cannon',x,135.3,1,.9,h,h+.16,'flow',j)
        for s in SIDES:
            block('dress',x,135.3+.6*s,1,.3,h,h+.44,'lip',j,s)

    # Receiving launder carried over the guard by a pair of stone corbels.
    for j in range(4):
        x=633.4+.8*j
        h=33.32+.04*j
        block('dress',x,135.3,.8,1.5,h-.28,h,'chute',j)
        block('cannon',x,135.3,.8,.9,h,h+.16,'stream',j)
        for s in SIDES:
            block('dress',x,135.3+.6*s,.8,.3,h,h+.4,'curb',j,s)
    for j in range(2):
        for k in range(3):
            dy=(1.64+.04*j)/3
            block('dress',633.5+j,135.3,1,1.4,31.4+k*dy,31.4+(k+1)*dy,'corbel',j,k)
    block('dress',636.5,135.04,.6,1.38,33.2,33.48,'mouth')

    def radial(role,i,r,R,y,t,*tag):
        m=sector_mesh(0,0,r,R,i*D,(i+1)*D,y,t)
        u,v,w=m.vertices.T.copy()
        m.vertices[:]=list(zip(X(638+u),Y(v),N(-134+w)))
        c.mesh(role,m,**({'well':tag} if tag else {}))

    # Stagger the joints by half a sector. Leave a west portal above the top pad.
    c.ring('tower',X(638),N(-134),X(7.1),X(1.14),0,Y(.2))
    for j in range(70):
        y=.2+j*.6
        for i in range(48):
            if 52<=j<61 and 20<=i<28:
                continue
            if 55<=j<67 and i%6==0:
                continue
            radial('tower',i+.5*(j%2),5.96,7.1,y,y+.6)
    c.ring('dress',X(638),N(-134),X(7.45),X(1.02),Y(42.2),Y(43))
    c.ring('spire',X(638),N(-134),X(7.6),X(.32),Y(43),Y(47),grade="presentation",top_radius=X(.46))
    c.lathe('pinnacle',X(638),N(-134),[(Y(47),X(.55)),(Y(48),X(.06))])
    flag(632,644,128,140,2.6,'cannon')
    for k in range(5):
        y=2.6+k*7.2
        for i in range(20,68 if k<4 else 25):
            h=y+.18*max(0,i-27)
            for j in range(7):
                radial('stair',i,3.3+.4*j,3.7+.4*j,h-.38,h,'step',k,i,j)
            radial('dress',i,3.3,3.54,h,h+.94,'guard',k,i)
    # Axle bearings are carried by two piers rising from the well bed.
    for s in SIDES:
        for j in range(51):
            block('dress',638,134+2.88*s,1,.78,2.6+2*j/3,2.6+2*(j+1)/3,'pier',s,j)
    for i in range(4):
        block('press_iron',638,131.6+i*1.6,.44,1.6,36.5,36.94,'axle',i)
    # Spoked side hoops, footboards and a coaxial rope drum.
    for i in range(48):
        for j,(r,R,z,d) in enumerate(((.19 if i%6==0 else 2.47,2.72,-1.42,.2),
                                      (.19 if i%6==0 else 2.47,2.72,1.42,.2),
                                      (2.49,2.61,0,2.64),(.2 if i%8==0 else 1.1,1.25,0,.48))):
            m=sector_mesh(0,0,r,R,i*D,(i+1)*D,-d/2,d/2)
            u,v,w=m.vertices.T.copy()
            m.vertices[:]=list(zip(X(638+u),Y(36.72+w),N(-134-z-v)))
            c.mesh('framing' if j!=2 else 'casement',m,well=('wheel',i,j))
    for s in SIDES:
        x=638+s*1.25
        y=32.7 if s<0 else 2.38
        for i in range(16):
            dy=(36.72-y-1.5)/16
            block('press_iron',x,134,.09,.09,y+1.5+i*dy,y+1.5+(i+1)*dy,'rope',s,i)
        block('framing',x,134,1,1,y,y+.12,'bucket',s)
        for t in SIDES:
            block('casement',x+t*.45,134,.1,1,y+.12,y+1,'stave',s,t)
            block('casement',x,134+t*.45,.8,.1,y+.12,y+1,'end',s,t)
            block('press_iron',x+t*.45,134,.1,.1,y+1,y+1.5,'bail',s,t)
        block('press_iron',x,134,1,.1,y+1.46,y+1.54,'bar',s)


def mark(p):
    q=p.parameters
    if q.get('keystone') and str(q['opening_id']).startswith('leat.'):
        return ('arch',q['opening_id'])
    return q.get('well')


def intact(parts):
    tags=[t for p in parts if (t:=mark(p))]
    return len(tags)==len(set(tags))==48+160+23+1576+102+4+192+32+16


def routes():
    for i in range(35):
        yield Bounds((595+i,31.4,130.4),(596+i,34,131.9))
    yield Bounds((628,31.4,131),(629.7,34,134.5))
    yield Bounds((629,31.4,133.6),(633,34,134.4))
    for k in range(5):
        for i in range(20,68 if k<4 else 25):
            a=(i+.5)*D
            x,z=638+4.7*cos(a),134-4.7*sin(a)
            y=2.6+7.2*k+.18*max(0,i-27)
            yield Bounds((x-.08,y,z-.08),(x+.08,y+2.3,z+.08))


def faults(boxes):
    yield from check_routes([b for b in boxes if b.high[0]>594.9],routes)
