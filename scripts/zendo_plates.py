"""python -m scripts.zendo_plates [--reload]"""
import sys
import numpy as np
from core.architecture.zendo import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(igusa='ecd099',heri='314946',cushion='302634',fork='cb582b',ear='c09b49',
                  pin='ffe599',bronze='7bad90',boss='efbc54',indigo='344660',jade='3fd8b3',
                  scale='ffd651',gold='f8c367',eye='ff4433',masu='d48653',hijiki='ac4126')
    path = OUT/'zendo.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.44,.32,-1],[0,9,0],70,None),
             ('interior',[.15,-1,-.32],[0,8,0],21,None),
             ('section',[0,.28,-1],[0,9,0],60,(2,-9)),
             ('joinery',[.7,.23,-1],[1.25,6.55,-8],2.2,None)]
    def filters(i):
        if i==1:
            return tri[:,:,1].min(1)>3
        if i==3:
            tri[roles=='pin',:,2] -= .46
            tri[(roles=="fork") & (tri[:,:,2].max(1)<-8),:,2] -= .4
            return np.isin(roles,['fork','pin','ear','bronze'])
        return np.ones(len(tri),bool)
    compare('zendo',tri,rgb,views,filters)


if __name__=='__main__':
    main()
