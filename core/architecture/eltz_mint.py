"""Silbergrat: hypothetical cliff mint rising from the Pfennig House."""
from collections import Counter
from .historic import Voids
from .grammar import Bounds, paved_below


def mint(c, X, Y, N, roof):
    def h(y):
        return Y(y-8.8)

    def wall(x,z,w,d,y,t, arches=(), axis='x', role='hall'):
        along, cross, length, thick, scale = ((X(x),N(-z),X(w),N(d),X) if axis=='x'
                                             else (N(-z),X(x),N(d),X(w),N))
        voids = Voids(h(y))
        for off,r,sill,spring,ring,key in arches:
            voids.arch(scale(off),min(scale(r),h(r)),h(sill),h(spring),
                       min(scale(ring),h(ring)),key,'rib' if key.startswith('die') else 'firebrick')
        c.run(role,axis,along,cross,length,h(y),h(t),thick,voids,silver=True)

    def bed(role,x,z,w,d,y,t,**tags):
        nx, nz = (3, 2 if d==2 else 1) if 'silver_rise' in tags else ((2,2) if w==1.34 else (1,1))
        if not tags:
            c.slab(role,X(x-w/2),X(x+w/2),N(-z-d/2),N(-z+d/2),h(y),h(t))
            return
        for i in range(nx):
            for j in range(nz):
                a, f = x-w/2+i*w/nx, z-d/2+j*d/nz
                c.member(role,X(a),X(a+w/nx),h(y),h(t),N(-f-d/nz),N(-f),**tags)

    # Twin flood arches under a stepped bridge with solid parapets.
    for i in range(6):
        wall(-22.5+.6*i,61,.6,14,0,6.72,
             [(s*3.5,2.65,0,3.3,.5,f'river:{s}:{i}') for s in (-1,1)],'z','curtain')
    for i in range(32):
        z,d = (55,2) if not i else (67,2) if i==31 else (56+(i-.5)/3,1/3)
        y = 7+.18*min(i,30)
        if i:
            for j in range(2 if d==2 else 1):
                wall(-21,z+j-.5 if d==2 else z,3.6,min(1,d),6.72,y-.28,role='curtain')
        bed('stair',-21,z,3.6,d,y-.28,y,silver_rise=i)
        for s in (-1,1):
            wall(-21+s*1.56,z,.48,d,y,y+1.1,axis='z',role='dress')

    # Continuous transverse tunnel pair cut through the cliff plinth.
    for i in range(30):
        wall(-31+(2*i+1)/3,81,2/3,26,0,12,
             [(6*s,3.5,0,7.5,.6,f'rock:{s}:{i}') for s in (-1,1)],'z','curtain')
    bed('pavement',-21,81,20,26,12,12.4)
    wall(-21,68.5,20,1,12.4,23,[(0,1.2,12.4,16,.45,'gate')]+
         [(i*2.6,.85,13.5,20.7-abs(abs(i)-2)*1.8,.32,f'glass:{i}') for i in (-3,-2,-1,1,2,3)])
    # Corbelled head over the turning vestibule.
    for i in range(6):
        wall(-21,72.85-.3*i,1,.3+.6*i,14.6+.4*i,15+.4*i,axis='z',role='dress')
    wall(-21,71,1,4,17,17.6,axis='z',role='dress')
    wall(-21,81,1,16,12.4,17.6,[(i*4-2,1.48,12.4,15.2,.38,f'cross:{i}') for i in range(-2,2)],'z')
    for s in (-1,1):
        x = -21+4.75*s
        wall(-21+9.5*s,79,1,20,12.4,17.6,
             [(i*3-1.5 if s==1 else i*3,.91,12.4 if s==1 and i==0 else 13.6,16,.36,f'light:{s}:{i}') for i in range(-2,3)],'z')
        wall(-21+9.75*s,79,.5,20,17.6,23,axis='z')
        for i in range(32):
            wall(x,69+(i+.5)*.625,9.5,.625,17.6,23,[(0,4.25,17.6,17.68,.58,f'die:{s}:{i}')])
        roof(x-4.75,x+4.75,-90,-68,14.2,21,axis='z',hip=.18,overhang=0)
        # Paired anvil lines: socket stone, collar, neck and striking face.
        for j in range(5):
            for side in (-1,1):
                a,z = x+2.48*side,73+j*3
                for k,(role,w,d,y,t) in enumerate([('basalt',1.34,1.4,12.4,12.68),
                        ('dress',1,1,12.68,13.25),('light',.5,.5,13.25,13.47),('pinnacle',.72,.6,13.47,13.61)]):
                    bed(role,a,z,w,d,y,t,die_block=(s,j,side,k))
        # The furnace mouth passes through the end gable into a refractory
        # box outside the roof. Five projecting courses draw down the throat.
        wall(x+s*.25,89.5,10,1,12.4,23,[(-s*.25,1,12.92,14.5,.48,f'mouth:{s}')]+[
             (b*2.55,.78,14,18.7,.36,f'end:{s}:{b}') for b in (-1,1)])
        bed('basalt',x,91.5,4,5,12.4,12.92)
        for b in (-1,1):
            wall(x+b*1.7,91.7,.6,3.4,12.92,16,axis='z',role='firebrick')
        wall(x,93.7,4,.6,12.92,16,role='firebrick')
        for i in range(5):
            r,y = 2-.16*i,16+.32*i
            for b in (-1,1):
                bed('dress',x+b*(r-.3),92,.6,2*r,y,y+.32)
                bed('firebrick',x,92+b*(r-.3),2*r-1.2,.6,y,y+.32)
        for b in (-1,1):
            wall(x+b*.9,92,.6,2.4,17.6,31,axis='z',role='firebrick')
            wall(x,92+b*.9,1.2,.6,17.6,31,role='firebrick')
            for y in (25,29,31):
                bed('dress',x+b*1.05,92,.9,3,y,y+.34)
                bed('dress',x,92+b*1.05,1.2,.9,y,y+.34)


def intact(parts):
    keys = ['gate']+[f'cross:{i}' for i in range(-2,2)]+[f'glass:{i}' for i in (-3,-2,-1,1,2,3)]
    for s in (-1,1):
        keys.append(f'mouth:{s}')
        for name,indices in [('river',range(6)),('rock',range(30)),('die',range(32)),
                             ('light',range(-2,3)),('end',(-1,1))]:
            keys.extend(f'{name}:{s}:{i}' for i in indices)
    return (Counter(p.parameters['opening_id'] for p in parts if p.parameters.get('silver') and
                    p.parameters.get('keystone')) == Counter(keys) and
            Counter(p.parameters['silver_rise'] for p in parts if 'silver_rise' in p.parameters) ==
            Counter({i: 6 if i in (0,31) else 3 for i in range(32)}) and
            Counter(tuple(p.parameters['die_block']) for p in parts if 'die_block' in p.parameters) ==
            Counter({(s,j,b,k): 4 if k==0 else 1 for s in (-1,1) for j in range(5)
                     for b in (-1,1) for k in range(4)}))


def faults(boxes):
    boxes = [b for b in boxes if b.high[2]>51 and b.low[0]<-10]
    lanes = [('exchange',-21.5,-20.5,51.5,56,7),('gate',-21.5,-20.5,66,71,12.4),
             ('cross',-26.25,-15.75,70.5,71.5,12.4)]
    for i in range(30):
        lanes.append((f'rise:{i}',-21.5,-20.5,56+i/3,56+(i+1)/3,7.18+.18*i))
    for s in (-1,1):
        x = -21+4.75*s
        lanes.append((f'hall:{s}',x-.6,x+.6,71,89,12.4))
        for name,low,high in [('fire',(x-.5,13,88),(x+.5,14.4,92)),
                              ('smoke',(x-.5,13,91.5),(x+.5,32,92.5))]:
            bore=Bounds(low,high)
            if any(bore.intersects(b) for b in boxes):
                yield f'{name}:{s}'
    for name,a,b,f,g,y in lanes:
        lane=Bounds((a,y,f),(b,y+2.1,g))
        if not paved_below(lane,boxes) or any(lane.intersects(box) for box in boxes):
            yield name
