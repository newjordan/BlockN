"""Mosel wine palace: let the hill do the pumping."""
from collections import Counter
from math import pi
from .muenzhaus import AXIS, SIDES, masonry
from .historic import hull, sector_mesh
from .grammar import Bounds, paved_below


def vintage(c, X, Y, N, roof):
    wall, floor, block = masonry(c, X, Y, N, 'wine')
    for i in range(6):
        wall(49,i-2.5,20,1,0,12,[(j*5,3.8,0,7,.56,f'vine:{i}:{j}') for j in SIDES],role='curtain')
    floor(49,0,20,6,12,12.4)
    for s in SIDES:
        wall(49,2.7*s,20,.6,12.4,13.5,role='dress')
        # Stepped vineyard retaining courses rise to the cellar flank.
        for j in range(5):
            z = (20-2*j)*s
            for side in SIDES:
                wall(72,z+.5*side,26,1,0,1+j,role='crag')
            for i in range(16):
                x = 60+1.6*i
                block('casement',x,z,.14,.14,1+j,2.5+j)
                for k in SIDES:
                    block('terrace',x+.4*k,z,.66,.55,1.65+j,2.3+j)
                    block('framing',x+.36*k,z,.23,.24,1.35+j,1.65+j)

    for k in range(3):
        y = .4+6*k
        cuts = []
        if k:
            s = 2*k-3
            cuts.append((63,73.88,9*s-1,9*s+1))
            # Through-floor chutes; the two penetrations are staggered in X.
            a = 64 if k==2 else 73
            cuts.extend((a,a+4,2*j-.55,2*j+.55) for j in SIDES)
            for i in range(34):
                x,t = 63.16+.32*i,y-6*(i+1)/35
                block('stair',x,9*s,.32,2,t-.17,t,vintage=('step',s,i))
            for j in SIDES:
                wall(68.44,9*s+1.18*j,10.88,.36,y-6,y-.4,role='curtain')
                wall(68.44,9*s+1.18*j,10.88,.36,y,y+1,role='dress')
        floor(72,0,26,22,y-.4,y,cuts)
        top = y+5.6 if k<2 else 21
        for s in SIDES:
            ends = [(0,1.6,y,16.7,.5,'door' if s<0 else 'hawk-door')] if k==2 else []
            ends += [(4*j,1,y+1,y+3,.38,f'end:{k}:{s}:{j}') for j in (-2,-1,1,2)]
            wall(72+s*12.5,0,1,22,y,top,ends,'z')
            for z,kind in [(6.5,'arcade'),(10.5,'light')]:
                open_air = k==2 or z==6.5
                wall(72,z*s,24,1,y,top,[(4*j-10,1.42 if open_air else .72,
                     y if open_air else y+2,y+(5.7 if k==2 else 3.2),.43,
                     f'{kind}:{k}:{s}:{j}') for j in range(6)])
            if k==2:
                for j in range(1,6):
                    x=62+4*j
                    for dx in SIDES:
                        block('dress',x+.85*dx,s*4.4,.35,1,y,y+.86)
                    block('casement',x,s*4.4,2.6,1.25,y+.86,y+1)
                    for dx in range(-2,3):
                        block('pinnacle',x+.45*dx,s*4.4,.09,.09,y+1,y+1.15)
                        block('pinnacle',x+.45*dx,s*4.4,.2,.2,y+1.15,y+1.31)
                continue
            for j in range(5):
                x = 65+3.6*j
                for dx in SIDES:
                    block('basalt',x+.78*dx,s*4.5,.38,2,y,y+.6)
                # Revolve a bulging profile around the horizontal bung axis.
                for i in range(16):
                    for m,(a,b,r,R) in enumerate([(-1.22,-1,1.18,1.18),(-1,0,1.18,1.34),
                                                  (0,1,1.34,1.18),(1,1.22,1.18,1.18)]):
                        mesh=sector_mesh(0,0,r-.15 if m in (1,2) else .01,r,i*pi/8,(i+1)*pi/8,a,b,R-.15 if m in (1,2) else .01,R)
                        u,v,w=mesh.vertices.T.copy()
                        mesh.vertices[:]=list(zip(X(x+u),Y(y+1.76+w-8.8),N(v-AXIS-s*4.5)))
                        mesh.invert()
                        c.mesh('press_iron' if m in (0,3) else 'casement',mesh,
                               vintage=('cask',k,s,j,i,m))
                block('pinnacle',x,3.12*s,.18,.32,y+1.2,y+1.38)

    for i in range(30):
        wall(60.4+.8*i,0,.8,14,21,28.6,[(0,6.35,21,21.1,.6,f'vault:{i}')],'z')
    for s in SIDES:
        wall(72+12.5*s,0,1,14,21,28.6,[(0,2,22,24,.58,f'rose:{s}')],'z')
        roof(59,85,-AXIS-8.75*s-2.25,-AXIS-8.75*s+2.25,12.2,17,hip=.15,overhang=0)
    roof(59,85,-AXIS-7,-AXIS+7,19.8,30,hip=.16,overhang=0)

    for s in SIDES:
        # Constant fall; each lining block bears directly on its predecessor's seam.
        for i in range(16):
            for j in (-1,0,1):
                z=2*s+.38*j
                d=.08 if j else .30
                mesh=hull([(X(64+i+a),Y(13.6-.7*(i+a)+h-8.8),N(-AXIS-z+b))
                           for a in (0,1) for b in (-d,d)
                           for h in ((-.18,.32) if j else (-.18,0))])
                c.mesh('dress' if j else 'firebrick',mesh,vintage=('chute',s,i,j))
        for i,base in [(0,6.4),(4,6.4),(8,6.4),(13,.4),(15,.4)]:
            wall(64.5+i,2*s,.6,.92,base,13.42-.7*(i+.8),role='dress')
        for j in SIDES:
            block('dress',81,2*s+j*.74,2,.2,.4,2.1)
            block('dress',81+.9*j,2*s,.2,1.28,.4,2.1)
        floor(81,2*s,1.6,1.28,1.52,1.75)


def signature(p):
    a=p.parameters
    if a.get('wine') and a.get('keystone'):
        return 'key',a['opening_id']
    return a.get('vintage')


def intact(parts):
    keys=['door','hawk-door']+[f'vine:{i}:{j}' for i in range(6) for j in SIDES]+[f'vault:{i}' for i in range(30)]
    expected=Counter()
    for s in SIDES:
        keys.append(f'rose:{s}')
        for k in range(3):
            keys.extend(f'end:{k}:{s}:{j}' for j in (-2,-1,1,2))
            keys.extend(f'{n}:{k}:{s}:{j}' for n in ('arcade','light') for j in range(6))
        expected.update(('step',s,i) for i in range(34))
        expected.update(('chute',s,i,j) for i in range(16) for j in (-1,0,1))
        expected.update(('cask',k,s,j,i,m) for k in range(2) for j in range(5)
                        for i in range(16) for m in range(4))
    expected.update(('key',x) for x in keys)
    return Counter(k for p in parts if (k:=signature(p)))==expected


def faults(boxes):
    boxes=[b for b in boxes if b.high[0]>36 and b.high[2]>69]
    lanes=[('road',36,83,-.55,.55,12.4)]
    for s in SIDES:
        y=9.4+3*s
        lanes.extend([(f'entry:{s}',61.5,62.5,0,9.5,y),(f'foot:{s}',61.5,63,8.5,9.5,y),
                      (f'exit:{s}',73.88,82.5,8.5,9.5,y-6),(f'cross:{s}',82.3,82.9,0,9.5,y-6),
                      (f'cellar:{s}',61,83,-.55,.55,y-6)])
        lanes.extend((f'step:{s}:{i}',63+.32*i,63.32+.32*i,8.5,9.5,y-6*(i+1)/35) for i in range(34))
    for name,a,b,f,g,y in lanes:
        if ':-1' in name:
            f,g=-g,-f
        lane=Bounds((a,y,AXIS+f),(b,y+2.1,AXIS+g))
        if not paved_below(lane,boxes) or any(lane.intersects(box) for box in boxes):
            yield name
