"""python -m scripts.osaka_seri_plates [--reload]"""
import sys
import numpy as np
from core.architecture.osaka_seri import fixed, groups
from .inuyama_tsuru_plates import export_rig
from .tenshukaku_plates import COLORS, OUT, compare, reload


def build(path):
    COLORS.update(court='35334c',lacquer='202437',tiger='ffbf34',water='136575',
                  screw='ffb64c',tap='b52e19',shoe='743115',hub='913121',walk='be7543',
                  lantern='ff751c',ivory='ffecce',red='d53726',jade='177876',maple='edbc79')
    export_rig(path,fixed,groups)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    path = OUT/'osaka_seri.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.39,.58,-1],[0,14,-31],135,None),
             ('interior',[-.37,.33,-1],[4.5,4,-52],15,(2,-55)),
             ('section',[.09,.12,-1],[4.5,3.5,-52],9,(2,-52)),
             ('joinery',[.68,.54,-1],[6.15,2.4,-52],4.8,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x-4.5)<7)&(abs(z+52)<9)&(y<8)
        if i==2:
            return (abs(x-4.5)<3.1)&(abs(z+52)<3)&(roles!='water')
        if i==3:
            keep = (abs(x-6.15)<.6)&(abs(z+52)<1)&np.isin(roles,['screw','cap','tap','shoe'])
            tri[keep&(roles=='shoe'),:,2] += np.sign(z[keep&(roles=='shoe'),None]+52)*.73
            return keep&((roles!='tap')|(z>-52))
        return np.ones(len(x),bool)
    compare('osaka_seri',tri,rgb,views,filters)


if __name__=='__main__':
    main()
