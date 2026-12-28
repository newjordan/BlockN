"""python -m scripts.akashi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.akashi import members, POLE
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(court='617f77',hashira='bb4023',stellar='ffb02c',solar='da4224',lunar='42aba8',
                  rail='c93623',moon='fff0bb',cap='de5936',bed='418f85',collar='ffc340',
                  journal='844523',standard='c5915b',keta='a74a27',fascia='db7629')
    path = OUT/'akashi.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.22,.65,-1],[0,21,0],118,None),
             ('interior',[.18,.38,-1],[0,4,0],25,None),
             ('section',[0,0,-1],[0,45,0],36,None),
             ('joinery',[1,.58,-.7],[7.4,0,0],3.7,None)]
    x,y,z = tri.mean(1).T
    center = (abs(x)<12)&(abs(z)<12)

    def filters(i):
        if i==1:
            return center&((roles=='ishi')|((y>=0)&(y<7.8)&(z>-.77)&~np.isin(roles,['kawara','taruki','fascia'])))
        if i==2:
            return center&(y>=32)&((z>-.8)|(y>=48))
        if i==3:
            keep = center&(x>3)&(y>50)&np.isin(roles,['cap','bed','standard','collar','journal'])
            tri[keep] = (tri[keep]-[0,55,0])@POLE[:3,:3]
            tri[keep&(roles=='cap'),:,1] += .85
            tri[keep&(roles=='bed'),:,1] -= .54
            tri[keep&(roles=='standard'),:,1] -= .85
            tri[keep&(roles=='collar'),:,0] += np.sign(tri[keep&(roles=='collar'),:,0]-7.4)*.48
            return keep
        return np.ones(len(tri),bool)
    compare('akashi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
