"""Kempenich high kitchen and the serving crossing over the river walk."""
from collections import Counter
from .historic import Voids
from .grammar import Bounds, paved_below


DECK = 13.38


def banquet(c, X, Y, N, roof):
    def h(y):
        return Y(y-8.8)

    def bed(role, a,b,f,g,y,t, holes=(), **tags):
        c.slab(role,X(a),X(b),N(-g),N(-f),h(y),h(t),
               cutouts=[(X(l),X(r),N(-v),N(-u)) for l,r,u,v in holes], **tags)

    def wall(x,z,w,d,y,t, arches=(), axis='x', role='hall'):
        along, cross, length, thick, scale = ((X(x),N(-z),X(w),N(d),X) if axis=='x'
                                             else (N(-z),X(x),N(d),X(w),N))
        voids = Voids(h(y))
        for off,r,sill,spring,ring,key,color in arches:
            voids.arch(scale(off),min(scale(r),h(r)),h(sill),h(spring),
                       min(scale(ring),h(ring)),key,color)
        c.run(role,axis,along,cross,length,h(y),h(t),thick,voids,banquet=True)

    # Two high relieving spans abut the river gallery. Its four cross flags
    # serve as the middle of the bridge, not a second floor inside the vault.
    bed('pavement',14.38,14.8,9.2,10.8,13.11,DECK)
    for i,(a,b,r) in enumerate([(14.8,18,1.12),(23,30,2.75)]):
        for j in range(5):
            wall((a+b)/2,8.4+.8*j,b-a,.8,0,13,
                 [(0,r,0,9,.36,f'rc:{i}:{j}','dress')],role='curtain')
        bed('pavement',a,b,8,12,13,DECK)
    for z in (8.32,11.68):
        wall(22.4,z,15.2,.64,DECK,16.8,[(2.5*i,.86,14.2,15.5,.25,f'view:{z}:{i}','rib')
                                        for i in (-2.5,-1.5,-.5,.5,1.5,2.5)])
    for i in range(24):
        wall(14.8+(i+.5)*15.2/24,10,15.2/24,4,16.8,18.65,
             [(0,1.36,16.8,16.86,.36,f'tray:{i}','rib' if i%4==0 else 'web')],'z')
    roof(14.8,30,-12,-8,9.85,12.4,axis='x',hip=.1,overhang=.08)

    # Cliff arcade, split at the well bay. Each shutter carries two arches.
    well = [(36,38,4,6)]
    for i in range(25):
        z = .4+.8*i
        if i in (5,6,7):
            continue
        wall(39,z,18,.8,0,13,[(x,3.32,0,8.95,.56,f'cliff:{i}:{x}','dress')
                               for x in (-4.5,4.5)],role='curtain')
    # Masonry cheeks bear the interrupted pier and isolate the water column.
    for a,b in [(30,36),(38,48)]:
        for i in range(b-a):
            wall(a+i+.5,5.2,1,2.4,0,13,axis='z',role='curtain')
    for z in (6.2,):
        wall(37,z,2,.4,0,13,role='basalt')
    bed('pavement',30,48,0,20,13,DECK,well)
    bed('basalt',35.5,38.5,3.5,6.5,DECK,14.18,well)
    bed('web',35.36,38.64,3.36,6.64,14.18,14.4,well)
    for x in (35.7,38.3):
        wall(x,5,.42,.5,14.4,16.6,role='dress')
    bed('light',35.4,38.6,4.88,5.12,16.22,16.43)
    for i in range(12):
        bed('sill',36.4+i*.1,36.5+i*.1,4.74,5.26,16.07,16.59)
    # Refectory-sized central barrel and two fenestrated ends.
    for z in (.5,19.5):
        wall(36,z,12,1,DECK,24.5,[(i*3,1,14.48,21.9-abs(i)*2.3,.37,f'end:{z}:{i}','rib')
                                  for i in (-1,0,1)])
        wall(45,z,6,1,DECK,19.5,[(0,1,14.48,17.5,.36,f'east:{z}','rib')])
    wall(30.5,10,1,18,DECK,18.5,[(i*3,.94,14.55 if i else DECK,16.6,.32,f'door:{i}','rib')
                                   for i in range(-2,3)],'z')
    wall(41.5,10,1,18,DECK,18.5,[(i*5,1.82,DECK,16.04,.42,f'cook:{i}','web')
                                   for i in (-1,0,1)],'z')
    for i in range(30):
        wall(36,1.3+i*.6,12,.6,18.5,24.5,
             [(0,5,18.5,18.56,.64,f'feast:{i}','rib' if i%5==0 else 'web')])
    roof(30,42,-20,0,15.7,23.4,axis='z',hip=.18)
    wall(47.5,10,1,18,DECK,19.5,[(0,1.22,14.5,17.55,.36,'vent','dress')],'z')
    for i in range(2):
        z=5+10*i
        bed('basalt',43,47,z-2,z+2,DECK,13.74)
        for v in (z-1.75,z+1.75):
            wall(45,v,4,.5,13.74,16.1,role='firebrick')
        # Hollow hood: four bonded leaves cantilever inward by a tenth
        # per lift. Continue the throat through the lower slate roof.
        for k in range(12):
            r=2-.1*k
            y=16.1+k*.23
            for j,s in enumerate((-1,1)):
                for side,(x,v,w,d) in enumerate([(45+s*(r-.2),z,.4,2*r),
                                                  (45,z+s*(r-.2),2*r-.8,.4)]):
                    for piece in range(4):
                        dx,dz = (w/4,d) if side else (w,d/4)
                        a = x-w/2 + (piece*dx if side else 0)
                        f = v-d/2 + (0 if side else piece*dz)
                        c.member('firebrick' if k%3 else 'dress',X(a),X(a+dx),h(y),h(y+.23),
                                 N(-f-dz),N(-f),hood=(i,k,j,side,piece))
        for s in (-1,1):
            wall(45+s*.7,z,.4,1.8,18.86,29,axis='z',role='firebrick')
            wall(45,z+s*.7,1,.4,18.86,29,role='firebrick')
        for y in (24,28.3,29):
            bed('dress',43.84,46.16,z-1.16,z+1.16,y,y+.26,[(44.5,45.5,z-.5,z+.5)])
    bed('roof',42,48,0,20,19.5,19.86,[(44.1,45.9,z-.9,z+.9) for z in (5,15)])
    for x in (33,39):
        for z in (13,16):
            wall(x,z,1,.54,DECK,14.2,role='dress')
        bed('web',x-.76,x+.76,12,17,14.2,14.43)


def intact(parts):
    keys = [f'rc:{i}:{j}' for i in range(2) for j in range(5)] + ['vent']
    keys += [f'view:{z}:{i}' for z in (8.32,11.68) for i in (-2.5,-1.5,-.5,.5,1.5,2.5)]
    keys += [f'cliff:{i}:{x}' for i in range(25) if i not in (5,6,7) for x in (-4.5,4.5)]
    for name,indices in [('tray',range(24)),('feast',range(30)),('cook',range(-1,2)),
                         ('door',range(-2,3)),('east',(.5,19.5)),('end:0.5',range(-1,2)),
                         ('end:19.5',range(-1,2))]:
        keys.extend(f'{name}:{i}' for i in indices)
    crowns=Counter(p.parameters['opening_id'] for p in parts if p.parameters.get('banquet')
                   and p.parameters.get('keystone'))
    leaves=Counter(tuple(p.parameters['hood']) for p in parts if 'hood' in p.parameters)
    return crowns==Counter(keys) and leaves==Counter((i,k,j,s,m) for i in range(2) for k in range(12)
                                                      for j in range(2) for s in range(2) for m in range(4))


def faults(boxes):
    boxes=[b for b in boxes if b.high[0]>11]
    for name,a,b,f,g in [('solar',12,13,7.5,10.5),('bridge',12,46,9.54,10.46),
                         ('well',34,35,4,10),('bench',35,37,10,18),('oven',42,42.96,4,16)]:
        lane=Bounds((a,DECK,f),(b,DECK+2.1,g))
        if not paved_below(lane,boxes) or any(lane.intersects(box) for box in boxes):
            yield name
    for name,x,z,r,y,t in [('shaft',37,5,.88,0,16),('north',45,5,.45,13.74,30),('south',45,15,.45,13.74,30)]:
        bore=Bounds((x-r,y,z-r),(x+r,t,z+r))
        if any(bore.intersects(box) for box in boxes):
            yield name
