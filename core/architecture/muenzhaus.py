"""Münzhaus: screw-press hall across the ravine from Silbergrat's die shops."""
from collections import Counter
from .grammar import Bounds, paved_below
from .historic import Voids

AXIS = 80.5
SIDES = (-1, 1)


def masonry(c, X, Y, N, tag):
    def h(y):
        return Y(y-8.8)

    def wall(x,z,w,d,y,t, arches=(), axis='x', role='hall'):
        along, cross, length, thick, scale = ((X(x),N(-AXIS-z),X(w),N(d),X) if axis=='x'
                                             else (N(-AXIS-z),X(x),N(d),X(w),N))
        holes = Voids(h(y))
        for off,r,sill,spring,ring,key in arches:
            holes.arch(scale(off),min(scale(r),h(r)),h(sill),h(spring),
                       min(scale(ring),h(ring)),key,'rib' if role=='hall' else 'dress')
        c.run(role,axis,along,cross,length,h(y),h(t),thick,holes,**{tag:True})

    def floor(x,z,w,d,y,t,holes=()):
        c.slab('pavement',X(x-w/2),X(x+w/2),N(-AXIS-z-d/2),N(-AXIS-z+d/2),h(y),h(t),
               cutouts=[(X(a),X(b),N(-AXIS-g),N(-AXIS-f)) for a,b,f,g in holes])

    def block(role,x,z,w,d,y,t,**tags):
        c.member(role,X(x-w/2),X(x+w/2),h(y),h(t),N(-AXIS-z-d/2),N(-AXIS-z+d/2),**tags)

    return wall, floor, block


def strike(c, X, Y, N, roof):
    wall, floor, block = masonry(c, X, Y, N, 'bullion')
    # Three flood openings run through all six longitudinal bridge slices.
    for i in range(6):
        wall(1,-2.5+i,24,1,0,12,[(8*j,3.18,0,8,.58,f'span:{i}:{j}')
                                   for j in (-1,0,1)],role='curtain')
    floor(1,0,24,6,12,12.4)
    for s in SIDES:
        wall(1,s*2.7,24,.6,12.4,13.5,role='dress')
        for j in range(12):
            wall(2*j-10,s*2.7,1,.6,13.5,14.3,role='curtain')

    # Perpendicular tunnels through the crag; the high barrel spans between
    # the two open assay loggias and rests on their continuous upper friezes.
    for i in range(32):
        wall(26,-12.59375+i*.8125,26,.8125,0,12,
             [(j*8,3.25,0,7.8,.6,f'crag:{i}:{j}') for j in (-1,0,1)],role='curtain')
    floor(26,0,26,26,12,12.4)
    for i in range(32):
        wall(14.375+.75*i,0,.75,13,24,31,[(0,6,24,24.1,.6,f'crown:{i}')],'z')
    roof(13,39,-AXIS-6.5,-AXIS+6.5,22.2,34,hip=.13,overhang=0)
    for s in SIDES:
        wall(26+s*12.5,0,1,26,12.4,26,
             [(0,1.65,12.4,17,.5,f'portal:{s}')]+
             [(3*j,.97,20,24-abs(j)*.6,.4,f'end:{s}:{j}') for j in range(-3,4)],'z')
        wall(26+s*12.5,0,1,13,26,31,axis='z')
        wall(26,s*6,24,1,12.4,24,[(4*j-10,1.35,12.4,17,.46,f'aisle:{s}:{j}')
                                    for j in range(6)]+[(4*j-10,1.23,20.6,22,.4,f'eye:{s}:{j}') for j in range(6)])
        wall(26,s*12.5,24,1,12.4,26,[(4*j-10,1,14+7*k,17+6*k,.42,f'sash:{s}:{j}:{k}')
                                      for j in range(6) for k in range(2)])
        roof(13,39,-AXIS-s*9.75-3.25,-AXIS-s*9.75+3.25,17.2,24,hip=.15,overhang=0)
        floor(26,s*9.25,24,5.5,19.2,19.6,[(18,30,10*s-1,10*s+1)])
        for i in range(40):
            x,y = 18.15+.3*i,12.58+.18*i
            if i:
                wall(x,s*10,.3,2,12.4,y-.18,axis='z',role='curtain')
            for j in SIDES:
                block('stair',x,s*10+j*.5,.3,1,y-.18,y,assay=(s,i,j))
        for j in SIDES:
            wall(24,s*10+j*1.22,12,.44,12.4,19.2,role='dress')
            wall(24,s*10+j*1.22,12,.44,19.6,20.7,role='dress')
        # Touchstone benches and graded gold streaks at the head of each stair.
        for i in range(3):
            a=32.1+2.4*i
            for j in SIDES:
                block('dress',a+j*.65,s*10,.32,1,19.6,20.45)
            block('basalt',a,s*10,2,1,20.45,20.61,touch=(s,i))
            for j in range(9):
                block('firebrick',a+.19*(j-4),s*10,.06,.2+.07*j,20.61,20.65)

        # Opposed screw presses: socket, die pair, guided ram, threaded spindle,
        # crosshead and counterweighted fly bar. One ram is shown raised.
        x,z=26+5*s,2.6*s
        def piece(name,role,dx,w,d,y,t):
            if w>3:
                for j in SIDES:
                    block(role,x+dx+j*w/4,z,w/2,d,y,t,press=(s,name,j))
            elif t-y>3:
                for j in SIDES:
                    mid=(t+y)/2
                    block(role,x+dx,z,w,d,y if j<0 else mid,mid if j<0 else t,press=(s,name,j))
            else:
                block(role,x+dx,z,w,d,y,t,press=(s,name))
        piece('bed','basalt',0,4,2,12.4,12.96)
        piece('anvil','dress',0,1.5,1.5,12.96,13.65)
        piece('die','press_iron',0,.64,.64,13.65,13.9)
        r=13.94 if s==1 else 14.7
        piece('punch','press_iron',0,.64,.64,r,r+.28)
        piece('ram','firebrick',0,1.12,1.12,r+.28,r+.8)
        for j in SIDES:
            piece(f'post:{j}','dress',1.44*j,.64,1,12.96,17)
            piece(f'weight:{j}','basalt',2.55*j,.72,.8,r+5,r+5.8)
        piece('lintel','basalt',0,3.92,1.28,17,17.72)
        for k,(a,b) in enumerate([(r+.8,17),(17.72,r+5.22)]):
            piece(f'screw:{k}','press_iron',0,.38,.38,a,b)
            for i in range(8):
                y=a+(b-a)*i/8
                piece(f'thread:{k}:{i}','firebrick',0,.52,.52,y,y+(b-a)/16)
        piece('bar','press_iron',0,4.38,.34,r+5.22,r+5.58)


def signature(p):
    a=p.parameters
    if a.get('bullion') and a.get('keystone'):
        return 'key',a['opening_id']
    for name in ('assay','press','touch'):
        if name in a:
            return name,*a[name]


def intact(parts):
    keys=[f'{name}:{i}:{j}' for name,n in [('span',6),('crag',32)] for i in range(n) for j in (-1,0,1)]
    keys.extend(f'crown:{i}' for i in range(32))
    for s in SIDES:
        keys.append(f'portal:{s}')
        keys.extend(f'end:{s}:{j}' for j in range(-3,4))
        keys.extend(f'{name}:{s}:{j}' for name in ('aisle','eye') for j in range(6))
        keys.extend(f'sash:{s}:{j}:{k}' for j in range(6) for k in range(2))
    expected=Counter(('key',k) for k in keys)
    expected.update(('assay',s,i,j) for s in SIDES for i in range(40) for j in SIDES)
    expected.update(('touch',s,i) for s in SIDES for i in range(3))
    names='bed anvil die punch ram post:-1 post:1 weight:-1 weight:1 lintel screw:0 screw:1 bar'.split()
    names.extend(f'thread:{k}:{i}' for k in range(2) for i in range(8))
    for n in names:
        if n in ('bed','lintel','bar','post:-1','post:1'):
            expected.update(('press',s,n,j) for s in SIDES for j in SIDES)
        else:
            expected.update(('press',s,n) for s in SIDES)
    return Counter(k for p in parts if (k:=signature(p)))==expected


def faults(boxes):
    boxes=[b for b in boxes if b.high[0]>-17 and b.high[2]>67 and b.high[1]>=12.39]
    lanes=[('bullion',-16,37,-.55,.55,12.4)]
    for s in SIDES:
        lanes.extend([(f'entry:{s}',15.5,16.5,0,10.5,12.4),(f'foot:{s}',16,18,9.5,10.5,12.4),
                      (f'head:{s}',30,31,7,10.5,19.6),(f'gallery:{s}',15,37,7,8,19.6),
                      (f'press:{s}',25.5,26.5,0,5,12.4)])
        lanes.extend((f'rise:{s}:{i}',18+.3*i,18.3+.3*i,9.5,10.5,12.58+.18*i) for i in range(40))
    for name,a,b,f,g,y in lanes:
        if ':-1' in name:
            f,g=-g,-f
        lane=Bounds((a,y,AXIS+f),(b,y+2.1,AXIS+g))
        if not paved_below(lane,boxes) or any(lane.intersects(box) for box in boxes):
            yield name
