"""python -m scripts.kumamoto_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kumamoto import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(char='423937',soot='262631',bed='b45026',lance='edaa5b',
                  walk='cb8746',apron='332e30',leaf='eca14c',strap='272633',pale='966446')
    path = OUT/'kumamoto.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[-.41,.36,-1],[12,13,0],65,None),
             ('interior',[.66,1,.7],[5.6,8,-12],8,None),
             ('section',[0,0,-1],[13,13,0],61,(2,-.2)),
             ('joinery',[1,.65,-.55],[6.58,7.65,-10.1],4.9,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (x>4)&(x<7)&(np.isin(roles,['bed','lance','walk','runner','leaf','strap','ledger','apron']) | ((x<5)&(z<-8.2)&np.isin(roles,['char','pale','plate'])))
        if i==3:
            tri[roles=='lance',:,1] += .56
            return np.isin(roles,['bed','lance'])&(x>6)
        return np.ones(len(tri),bool)
    compare('kumamoto',tri,rgb,views,filters)


if __name__=='__main__':
    main()
