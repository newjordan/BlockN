"""Wollhof: speculative cloth exchange continuing the Pfennig House toll street."""
from collections import Counter
from .grammar import Bounds, paved_below
from .historic import Voids


SIDES = (-1, 1)
BAYS = range(6)


def exchange(c, X, Y, N, roof):
    def h(y):
        return Y(y-8.8)

    def wall(x,z,w,d,y,t, arches=(), axis='x', role='hall'):
        along, cross, length, thick, scale = ((X(x),N(-z),X(w),N(d),X) if axis=='x'
                                             else (N(-z),X(x),N(d),X(w),N))
        holes = Voids(h(y))
        for off,r,sill,spring,ring,key,color in arches:
            holes.arch(scale(off),min(scale(r),h(r)),h(sill),h(spring),
                       min(scale(ring),h(ring)),key,color)
        c.run(role,axis,along,cross,length,h(y),h(t),thick,holes,wool=True)

    def floor(x,z,w,d,y,t,holes=()):
        c.slab('pavement',X(x-w/2),X(x+w/2),N(-z-d/2),N(-z+d/2),h(y),h(t),
               cutouts=[(X(a),X(b),N(-g),N(-f)) for a,b,f,g in holes])

    def stone(role,x,z,w,d,y,t,**tags):
        c.member(role,X(x-w/2),X(x+w/2),h(y),h(t),N(-z-d/2),N(-z+d/2),**tags)

    def barrel(label,left,z,n,d,r,y,t):
        for i in range(n):
            wall(left+.375+.75*i,z,.75,d,y,t,
                 [(0,r,y,y+.06,.48,f'{label}:{i}','firebrick' if i%5==0 else 'rib')],'z')

    floor(-48,39,24,26,0,.7)
    floor(-34,39,4,6,0,.7)
    # The narrow toll mouth widens into a six-bay unloading arcade.
    barrel('pack',-60,39,32,5,2,4.6,7.5)
    for i in range(6):
        wall(-36+(i+.5)*2/3,39,2/3,6,.7,7.5,[(0,1,.7,4,.48,f'neck:{i}','rib')],'z')
    roof(-60,-32,-41.5,-36.5,-1.3,2,overhang=0)
    for s in SIDES:
        z = 39+s*7.5
        wall(-48,39+s*2.5,24,1,.7,4.6,[(4*i-10,1.4,.7,3,.36,f'dock:{s}:{i}','dress') for i in BAYS])
        wall(-48,39+s*12.5,24,1,.7,5.6,[(4*i-10,1.12,1.8,4,.36,f'light:{s}:{i}','rib') for i in BAYS])
        wall(-48,39+s*2.75,24,.5,4.6,5.6)
        wall(-48,39+s*12.75,24,.5,5.6,10.8)
        barrel(f'cloth:{s}',-60,z,32,10,4.5,5.6,10.8)
        wall(-36.5,z,1,9,.7,5.6,[(j*2.6,.82,1.8,4,.32,f'end:{s}:{j}','dress') for j in (-1,0,1)],'z')
        if s==1:
            wall(-59.5,z,1,9,.7,5.6,axis='z')
        roof(-60,-36,-z-5.5,-z+5.5,2,9,hip=.12,overhang=0)
        # Stone ell tables: two trestles, ruled bed and alternating inset measures.
        for i in BAYS:
            x = -58+4*i
            for j in SIDES:
                stone('basalt',x+j,z+s*2.7,.42,1,.7,1.52)
            stone('dress',x,z+s*2.7,3,1.2,1.52,1.7,ell=(s,i))
            for j in range(12):
                stone('firebrick' if j%4 else 'basalt',x-1.375+.25*j,z+s*2.3,.25,.21,1.7,1.76)

    # The counting house bridges the street. Two opposing ranks of merchants
    # reach it via separate mural flights, leaving the cross street unobstructed.
    floor(-67,33,14,22,0,.7)
    for x in (-73.5,-60.5):
        wall(x,33,1,22,.7,7.5,[(-6,1.65,.7,4,.52,f'gate:{x}','firebrick')]+[
             (7-3*i,.52,5-1.4*i,6.2-1.4*i,.24,f'slit:{x}:{i}','dress') for i in range(4)],'z')
    for z in (22.5,43.5):
        wall(-67,z,12,1,.7,7.5)
    wall(-67,42.5,12,1,.7,7.5)
    wall(-67,36.5,12,1,.7,4.6,[(4*s,1.18,.7,3,.4,f'stair:{s}','rib') for s in SIDES])
    barrel('weigh',-73,39,16,6,2,4.6,7.5)
    wall(-67,23.5,12,1,.7,7.5,role='curtain')
    for s in SIDES:
        x = -67+4*s
        for i in range(40):
            z,y = 35.85-.3*i,.88+.18*i
            if i:
                wall(x,z,2.6,.3,.7,y-.18,role='curtain')
            for j in SIDES:
                stone('stair',x+j*.65,z,1.3,.3,y-.18,y,wool_step=(s,i,j))
        for b in SIDES:
            wall(x+b*1.6,30,.6,12,.7,7.5,axis='z')
            wall(x+b*1.6,30,.6,12,7.9,9,axis='z',role='dress')
    floor(-67,33,14,22,7.5,7.9,[(x-1.3,x+1.3,24,36) for x in (-71,-63)])
    for s in SIDES:
        wall(-67+6.5*s,33,1,22,7.9,14,[(4*i,1.18,9.2,12,.4,f'ledger:{s}:{i}','rib') for i in range(-2,3)],'z')
        wall(-67+6.75*s,33,.5,22,14,21,axis='z')
        wall(-67,33+10.5*s,12,1,7.9,21,[(2.4*i,.8,9,17-abs(i)*2,.32,f'crown:{s}:{i}','dress') for i in range(-2,3)])
        for i in range(3):
            x,z = -67+s*1.68,27+4*i
            for j in SIDES:
                stone('basalt',x,z+j,.8,.38,7.9,8.77)
            stone('dress',x,z,1,2.8,8.77,8.94,board=(s,i))
            for j in range(32):
                stone('basalt' if (j+j//4)%2 else 'light',x+.24*(j%4-1.5),z+.3*(j//4-3.5),.24,.3,8.94,9)
    for i in range(25):
        wall(-67,23.4+.8*i,13,.8,14,21,[(0,6,14,14.1,.55,f'account:{i}','rib')])
    roof(-74,-60,-44,-22,12.2,24,axis='z',hip=.17,overhang=0)


def intact(parts):
    keys = [f'{name}:{i}' for name,n in [('neck',6),('pack',32),('weigh',16),('account',25)] for i in range(n)]
    for s in SIDES:
        x = -67+6.5*s
        keys.extend([f'gate:{x}',f'stair:{s}']+[f'slit:{x}:{i}' for i in range(4)])
        for name,indices in [('dock',BAYS),('light',BAYS),('end',range(-1,2)),('cloth',range(32)),
                             ('ledger',range(-2,3)),('crown',range(-2,3))]:
            keys.extend(f'{name}:{s}:{i}' for i in indices)
    expected = Counter(('key',k) for k in keys)
    expected.update(('wool_step',s,i,j) for s in SIDES for i in range(40) for j in SIDES)
    expected.update((name,s,i) for name,n in [('ell',6),('board',3)] for s in SIDES for i in range(n))
    found = Counter()
    for p in parts:
        a = p.parameters
        if a.get('wool') and a.get('keystone'):
            found['key',a['opening_id']] += 1
        for name in ('wool_step','ell','board'):
            if name in a:
                found[(name,*a[name])] += 1
    return found == expected


def faults(boxes):
    boxes = [b for b in boxes if b.low[0]<-31 and b.high[2]>22]
    lanes = [('road',-74,-31,38.4,39.6,.7),('ledger',-67.5,-66.5,23.1,41,7.9),
             ('turn',-71.5,-62.5,23.1,24,7.9)]
    for s in SIDES:
        x,z = -67+4*s,39+s*7.5
        lanes.extend([(f'hall:{s}',-58.5,-37.5,z-.6,z+.6,.7),(f'entry:{s}',x-.5,x+.5,36,39,.7)])
        for i in BAYS:
            a = -58+4*i
            lanes.append((f'dock:{s}:{i}',a-.5,a+.5,min(39,z),max(39,z),.7))
        for i in range(40):
            f = 35.7-.3*i
            lanes.append((f'rise:{s}:{i}',x-.5,x+.5,f,f+.3,.88+.18*i))
    for name,a,b,f,g,y in lanes:
        lane = Bounds((a,y,f),(b,y+2.1,g))
        if not paved_below(lane,boxes) or any(lane.intersects(box) for box in boxes):
            yield name
