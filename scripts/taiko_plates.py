"""python -m scripts.taiko_plates [--reload]"""
import sys
import numpy as np
from core.architecture.taiko import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(rock="655d50",rail="b73723",needle="843b23",picket="d38a4c",
                  standard="bf3521",bearer="cb8037",dog="ffcc55",rim="461e18",
                  hide="fff0c5",shell="961c13",boss="efac26",lace="ffa331")
    path = OUT/'taiko.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.38,.44,-1],[0,19,0],78,None),
             ('interior',[-.47,.48,-1],[22,19.6,0],7,None),
             ('section',[0,0,-1],[0,19,0],74,(2,0)),
             ('joinery',[.55,.58,-1],[23.66,18.65,-.82],2.35,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return ((roles=='board')|((x>18)&(abs(z)<2.4)))&(y<21.14)&(y>17.85)&~np.isin(roles,['plaster','renji','sill','lintel'])
        if i==3:
            keep = (x>22)&(z<0)&np.isin(roles,['standard','dog','bearer'])
            tri[roles=='dog',:,1] += .65
            tri[roles=='standard',:,0] -= .53
            return keep
        return np.ones(len(tri),bool)
    compare('taiko',tri,rgb,views,filters)


if __name__=='__main__':
    main()
