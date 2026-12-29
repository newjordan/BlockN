"""python -m scripts.narita_gion_plates [--reload]"""
import sys
import numpy as np
from core.architecture.narita_gion import members
from .nara_tokae_plates import rotate_groups
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(role,m) in enumerate(members()):
            if role=='axletree':
                start,pivot = i,m.bounds.mean(0)
            if role=='socket':
                groups.append((start,i,pivot))
            yield role,m
    export(path,stream,emission={'lamp':[1,.44,.08]})
    rotate_groups(path,groups,'Four wheel steering',swing=np.pi/12)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(road='b49a80',ramp='a28a74',terrace='938977',lamp='ffbb53',gold='f4b62d',
                  mast='b93619',rail='ca3824',masu='edaa38',brocade='176369',hashira='ae3117',
                  wheel='863622',tyre='302427',fork='d36828',cotter='ffd22a',counterkey='ffb522',axletree='359393',
                  thrust='843029',kingpin='f3b55e',socket='225150',hijiki='aa2615')
    path = OUT/'narita_gion.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.45,.63,-1],[0,9,47],96,None),
             ('interior',[.48,.3,-1],[0,16,82],36,None),
             ('section',[1,0,0],[8,7,0],16,None),
             ('joinery',[.64,.6,-1],[8,1.18,-2],5,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (z>71)&(y>4.99)&(y<23.4)&~np.isin(roles,['kawara','taruki','fascia'])&((tri[:,:,2].max(1)>82)|(y<14.5))
        if i==2:
            return (abs(z)<4.6)&(x>3)&(tri[:,:,0].min(1)<8.01)&(roles!='road')
        if i==3:
            keep = (abs(x-8)<2.1)&(abs(z+2)<1)&np.isin(roles,['axletree','fork','cotter','counterkey','thrust','kingpin'])
            tri[roles=='fork',:,1] += .67
            tri[np.isin(roles,['thrust','kingpin']),:,1] += .9
            tri[roles=='counterkey',:,2] += .92
            tri[roles=='cotter',:,2] -= .92
            return keep
        return np.ones(len(x),bool)
    compare('narita_gion',tri,rgb,views,filters)


if __name__=='__main__':
    main()
