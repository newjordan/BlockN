"""Sitos: Byzantine customs granary with gravity feed from the balance court."""
import numpy as np
from .coursed import arc_x
from .grammar import Bounds, paved_below


BINS = (-14, -18, -22, -26, -30)


def granary(c):
    z = c.z0-c.narthex-c.outer

    def stone(x,v,w,d,a,b,part,role='pier'):
        c.ashlar(role,(x,(a+b)/2,z+v),(w,b-a,d),store=part)

    # Quay flush with the mole's cross landing. Leave the first bay free
    # for turning uphill; the other five have independent transverse stores.
    stone(17,-20,18,24,0,3.7,'wharf','platform')
    c.slab('floor',8,26,z-32,z-8,3.7,3.9,1,store='quay')
    for i in range(6):
        v = -10-4*i
        for s in (-1,1):
            for x in (8.3,11.7):
                stone(x,v+s*1.8,.6,.4,3.9,5.6,"impost")
            c.arch("window_arch","x",10,z+v+s*1.8,1.4,5.6,.6,f"sitos.cross.{i}.{s}",.4)
        for j in range(4):
            c.arch('window_arch','z',z+v,8.5+j,1.6,7.6,.4,f'sitos.port.{i}.{j}',1)
    # Longitudinal passage through the impost walls, perpendicular to cells.
    for i,v in enumerate(BINS):
        for s in (-1,1):
            stone(19,v+s*1.8,14,.4,3.9,7.6,'party')
        stone(25.6,v,.8,3.2,3.9,7.6,'back')
        for j in range(14):
            if j != 8:
                c.arch('window_arch','z',z+v,12.5+j,1.6,7.6,.4,f'sitos.bin.{i}.{j}',1)
            else:
                # Two haunches with vertical throats; adjoining full rings
                # act as headers either side of the metre-wide loading eye.
                for l,r in [(-2,-.5),(.5,2)]:
                    c.coursed('haunch','z',z+v,20.5,1,l,r,7.6,9.6,
                              lower=lambda u: 7.6+arc_x(1.6,u),store='throat')
        # Open-topped cistern of dry goods; inspection aisle along one cheek.
        for x in (17.2,23.8):
            stone(x,v+.45,.4,2.3,3.9,5.5,'bin')
        for t in (-.55,1.45):
            stone(20.5,v+t,6.2,.3,3.9,5.5,'bin')
        for s in (-1,1):
            stone(20.5+s*.65,v,.3,1.6,9.9,10.7,'curb','cornice')
            stone(20.5,v+s*.65,1,.3,9.9,10.7,'curb','cornice')
        # Weigher's stone bench with a raised central fulcrum and scale pans.
        v -= .35  # offset the bench to leave a pass beside the hatch
        stone(16,v,.8,2,9.9,10.7,'bench')
        stone(16,v,.24,.24,10.7,12,'fulcrum','column_shaft')
        c.add('tie_beam',(16,12.07,z+v),(.16,.14,1.8),store='balance')
        for s in (-1,1):
            c.add('tie_beam',(16,11.65,z+v+s*.75),(.05,.7,.05),store='chain')
            c.add('capital',(16,11.25,z+v+s*.75),(.55,.1,.5),store='pan')
    holes = [(20,21,z+v-.5,z+v+.5) for v in BINS]
    c.slab('floor',8,26,z-32,z-12,9.6,9.9,1,cutouts=holes,store='gallery')
    c.slab('floor',8,12,z-12,z-8,9.6,9.9,1,store='gallery')
    stone(24,-10,4,4,3.9,9.6,'landing')
    c.slab('floor',22,26,z-12,z-8,9.6,9.9,1,store='gallery')
    for i in range(32):
        x = 12+(i+.5)*10/32
        h = 3.9+(i+1)*6/32
        stone(x,-10,10/32,4,3.9,h-.15,'stair')
        for j in range(4):
            c.add('floor',(x,h-.075,z-11.5+j),(10/32,.15,1),store='rise',course=i)
        stone(x,-8.2,10/32,.4,h,h+.9,'rail')
    # Crenellated skyline and a vaulted canopy over the balances.
    for x in (8.3,25.7):
        stone(x,-20,.6,24,9.9,10.8,'rail')
        for j in range(15):
            stone(x,-31.2+1.6*j,.6,.9,10.8,11.8,'merlon')
    stone(17,-31.7,16.8,.6,9.9,10.8,'rail')
    for x in (13.3,18.7):
        for i,v in enumerate(BINS):
            for s in (-1,1):
                stone(x,v+1.8*s,.6,.4,9.9,12.5,'post')
            c.arch('window_arch','z',z+v,x,1.6,12.5,.4,f'sitos.scale.{x}.{i}',.6)
    c.barrel('x',16,z-32,z-12,2.4,.6,spring=14.5,store='canopy')


def faults(c, boxes):
    z = (c.z0-c.narthex-c.outer-c.z1-c.rb)/2
    lanes = [(7,12,-10,-9.2,3.9), (9.6,10.4,-30,-9.5,3.9),
             (22,24.5,-10.4,-9.6,9.9), (23,24,-30,-10,9.9),
             (14,15,-30,-13,9.9)]
    for i in range(32):
        lanes.append((12+i*10/32,12+(i+1)*10/32,-10.4,-9.6,3.9+(i+1)*6/32))
    for v in BINS:
        lanes.extend([(10,24.7,v-1.5,v-.8,3.9),(14,24,v+.88,v+1.6,9.9)])
    lo, hi = np.asarray(boxes).transpose(1,0,2)
    for a,b,u,v,y in lanes:
        lane = Bounds((a,y,z+u),(b,y+2,z+v))
        ids = np.where(((lo<lane.high)&(hi>np.array(lane.low)-1e-5)).all(1))[0]
        near = [Bounds(lo[i],hi[i]) for i in ids]
        if any(lane.intersects(p) for p in near) or not paved_below(lane,near):
            yield lane
    for v in BINS:
        drop = Bounds((20.1,3.91,z+v-.3),(20.9,11,z+v+.3))
        if ((lo<drop.high)&(hi>drop.low)).all(1).any():
            yield drop
