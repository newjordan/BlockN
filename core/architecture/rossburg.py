"""Rossburg: mounted switchback and an audience balcony over the stable block."""
from .grammar import Bounds
from .historic import Voids, oriented_profile
from .panzerhof import check_routes


BASE, DECK = 27.4, 35.4
SIDES = (-1, 1)


def palace(c, X, Y, N, roof):
    def floor(a,b,z,d,h):
        c.slab('pavement',X(a),X(b),N(-d),N(-z),Y(h-.4),Y(h),module=1)

    def wall(axis,m,u,length,h,t,depth,lights=(),role='hall'):
        A,B = (X,N) if axis=='x' else (N,X)
        v = Voids(Y(h))
        for center,r,sill,spring,key in lights:
            v.arch(A(center-m),min(A(r),Y(t-spring-.5)),Y(sill),Y(spring),A(.34),'ross.'+key,'rib')
        c.run(role,axis,A(m),B(u),A(length),Y(h),Y(t),B(depth),v)

    def block(role,x,z,y,w,d,h,*tag):
        c.member(role,X(x-w/2),X(x+w/2),Y(y),Y(y+h),N(-z-d/2),N(-z+d/2),ross=tag)

    # The lower gate passes directly under the upper turning yard.
    c.core(X(540),X(588),0,Y(27),N(-162),N(-126),role='crag')
    floor(540,548,126,162,BASE)
    floor(548,588,142,162,BASE)
    for z in (126.5,134,142,161.5):
        wall('x',544,-z,8,BASE,35,1,[ (544,2.6,BASE,31,f'court{z}') ] if z==142 else [])
    for x in (540.5,547.5):
        wall("z",-152,x,19,BASE,35,1,[(-152,2.6,BASE,31,f"porch{x}")])
    floor(540,548,126,162,DECK)
    wall('z',-144,540.3,36,DECK,36.7,.6)
    for z in (126.3,161.7):
        wall('x',544,-z,8,DECK,36.7,.6)
    wall('z',-138,547.7,8,DECK,36.7,.6)
    # Two opposite 1:10 grades. Each wedge bears on a level lift;
    # the outer curb follows the same rake rather than a staircase.
    for s in SIDES:
        z = 134+4*s
        for i in range(40):
            x = 548+i
            h = 31.4+s*(i-40)/10
            bottom = min(h,h+s*.1)-.4
            if bottom>27.001:
                c.core(X(x),X(x+1),Y(27),Y(bottom),N(-z-4),N(-z+4),role='crag')
            for j in range(8):
                profile = [(0,Y(bottom)),(X(1),Y(bottom)),(X(1),Y(h+.1*s)),(0,Y(h))]
                c.mesh('stair',oriented_profile(profile,N(1),'x',X(x),N(-z+3.5-j)),ross=('flag',s,i,j))
            for k in SIDES:
                profile = [(X(dx),Y(h+dx*.1*s+dy)) for dx,dy in ((0,0),(1,0),(1,1.3),(0,1.3))]
                c.mesh('tower',oriented_profile(profile,N(.5),'x',X(x),N(-z+3.75*k)))
    c.core(X(588),X(596),0,Y(31),N(-142),N(-126),role='crag')
    floor(588,596,126,142,31.4)
    for z,length in ((128,4),(137,10)):
        wall('z',-z,595.6,length,31.4,32.8,.8)
    for z in (126.4,141.6):
        wall('x',592,-z,8,31.4,32.8,.8)
        c.ring('tower',X(594),N(-z),X(1.9),X(.7),0,Y(36))
        c.ring('spire',X(594),N(-z),X(2),X(.32),Y(36),Y(44),top_radius=X(.45))

    # Transverse diaphragms leave the middle aisle clear between sixteen stalls.
    floor(548,588,142,162,DECK)
    for j in range(9):
        x = 548.5+4.875*j
        lights = [(-152,2.6,BASE,31,f'aisle{j}')] if j<8 else []
        wall('z',-152,x,20,BASE,35,1,lights)
    for s in SIDES:
        z = 152+9.5*s
        wall('x',568,-z,40,BASE,35,1,[(550.5+5*j,1,32,33,f'vent{s}.{j}') for j in range(8)])
        lights = []
        for j in range(8):
            x = 550.5+5*j
            block('dress',x,152+8*s,BASE,2.4,1.2,.85,'bed',s,j)
            for k in SIDES:
                block('dress',x,152+8*s+k*.5,28.25,2.4,.2,.28,'lip',s,j,k)
                block('gate',x+k*1.66,152+4*s,BASE,.68,.5,.8,'post',s,j,k)
            lights.append((x,1.9,37,44,f'light{s}.{j}'))
            wall('x',x,-z,.24,37,42,.55,role='dress')
            for k in SIDES:
                v = Voids(Y(42))
                v.arch(0,min(X(.78),Y(1)),Y(42),Y(43),X(.15),f'ross.fork{s}.{j}.{k}','rib')
                c.run('dress','x',X(x+k*.94),N(-z),X(1.88),Y(42),Y(44),N(.55),v)
        wall('x',568,-z,40,DECK,46.6,1,lights)
        for j in range(9):
            x = 548.5+4.875*j
            wall('x',x,-152-9.95*s,1,DECK,46.7,1.1,role='tower')
            c.lathe('pinnacle',X(x),N(-152-9.95*s),[(Y(46.7),X(.6)),(Y(47.9),X(.05))])
    for x in (548.5,587.5):
        lights = [(-152,2.9,DECK,40,'entry')] if x<550 else []
        lights.extend([(-152+4*j,1.3,43,44.5,f'end{x}.{j}') for j in range(-2,3)])
        wall('z',-152,x,20,DECK,46.6,1,lights)
    roof(548,588,-162,-142,46.6,48,hip=.17)

    # Four offsets of dressed corbels root the gallery in the east gable.
    for j in range(9):
        z = 144+2*j
        for k in range(4):
            block('dress',586.5-.8*k,z,37+.5*k,1.8,.8,.5,'bracket',j,k)
    floor(583,587,143,161,39.4)
    wall('z',-153.5,583.2,15,39.4,40.45,.4,role='dress')
    for j in range(7):
        for k in range(2):
            block('gate',585.4+k,148+j*1.8,39.4,.8,1.55,.45+.3*k,'seat',j,k)
    for i in range(20):
        block('stair',575.2+i*.4,144.5,35.2+i*.2,.4,2,.4,'rise',i)
        if i>1:
            wall('z',-144.5,575.2+i*.4,2,DECK,35.2+i*.2,.4)


def intact(parts):
    keys, tags = set(), set()
    for p in parts:
        q = p.parameters
        if 'ross' in q:
            tags.add(q['ross'])
        if q.get('keystone') and str(q['opening_id']).startswith('ross.'):
            keys.add(q['opening_id'])
    stalls = [(s,j) for s in SIDES for j in range(8)]
    return len(keys)==86 and tags == (
        {('flag',s,i,j) for s in SIDES for i in range(40) for j in range(8)} |
        {('bed',s,j) for s,j in stalls} |
        {(a,s,j,k) for s,j in stalls for k in SIDES for a in ('post','lip')} |
        {('bracket',j,k) for j in range(9) for k in range(4)} |
        {('seat',j,k) for j in range(7) for k in range(2)} |
        {('rise',i) for i in range(20)})


def routes():
    def lane(a,b,z,d,h):
        return Bounds((a,h,z),(b,h+3.6,d))
    yield lane(539,548,136.5,139.5,BASE)
    yield lane(542.5,545.5,137,154,BASE)
    yield lane(543,586,150.5,153.5,BASE)
    for j in range(8):
        yield lane(549.5+5*j,551.5+5*j,146,158,BASE)
    for s in SIDES:
        for i in range(40):
            x,z = 548+i,134+4*s
            yield lane(x,x+1,z-2,z+2,31.4+s*(i-40)/10+max(s,0)*.1)
    yield lane(588,592,128,140,31.4)
    yield lane(542,548,128,132,DECK)
    yield lane(542,546,130,154,DECK)
    yield lane(544,582,150,154,DECK)
    yield lane(550,574.99,143.6,160,DECK)
    for i in range(20):
        yield lane(575.01+.4*i,575.39+.4*i,143.7,145.3,35.6+i*.2)
    yield lane(583,586,143.7,145.3,39.4)
    yield lane(583.6,584.9,144,160,39.4)


def faults(boxes):
    yield from check_routes([b for b in boxes if b.high[0]>538.9],routes)
