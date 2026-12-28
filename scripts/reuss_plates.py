"""python -m scripts.reuss_plates [--reload]"""
import sys
import numpy as np
from core.architecture import reuss
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(heel='de8338',toe='a94822',oak='ffce40',bolt='273343',
                  shake='59697a',larch='737f8a',hanger='843427',strut='bb6936',
                  wainscot='d09253',lattice='95401c',rafter='ddad69',tie='b06339')
    path = OUT/'reuss.glb'
    if '--reload' not in sys.argv:
        export(path,reuss.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[1.42,.64,-1],[0,2,0],108,None),
             ('interior',[1,.43,-.68],[4,2,0],15,(2,-3)),
             ('section',[0,0,-1],[0,2,0],57,(2,0)),
             ('joinery',[.48,.57,-1],[3,13.65,-5.4],4.9,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (x<13)&(~np.isin(roles,['larch','shake']))
        if i==3:
            keep = (x>0)&(x<6)&(z<0)&np.isin(roles,['heel','toe','oak'])
            tri[keep&(roles=='toe'),:,1] += .96
            tri[keep&(roles=='heel'),:,1] -= .96
            tri[keep&(roles=='oak'),:,2] -= .5
            return keep
        return np.ones(len(tri),bool)
    compare('reuss',tri,rgb,views,filters)


if __name__=='__main__':
    main()
