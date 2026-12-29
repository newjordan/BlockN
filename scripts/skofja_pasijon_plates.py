"""python -m scripts.skofja_pasijon_plates [--reload]"""
import sys
import numpy as np
from core.architecture.skofja_pasijon import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(post="9e4324",tie="d68947",tusk="ffbf25",flower="ffb744",rack="bd6030",mast="74331f",gableboard="952c1c",rail="cc3e24",kawara="455b70",stage="934526",pale="e1984e")
    path = OUT/"skofja_pasijon.glb"
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.55,.55,-1],[0,17,0],96,None),
             ('interior',[1,.18,-.24],[0,3,24],13,(0,1)),
             ('section',[-1,0,0],[24,22,24],51,(0,24)),
             ('joinery',[.8,.6,-1],[0,5,21],3.9,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (z>18)&(abs(x)<16)&~np.isin(roles,["pale","rail"])
        if i==2:
            return (x>15)&(z>13)
        if i==3:
            keep = (abs(tri[:,:,0]).max(1)<1)&(z>19)&(z<25)&np.isin(roles,['post','tie','tusk'])
            tri[keep&(roles=='post')] += [1.16,0,0]
            tri[keep&(roles=='tusk')] += [-.77,.35,0]
            return keep
        return np.ones(len(tri),bool)
    compare('skofja_pasijon',tri,rgb,views,filters)


if __name__=='__main__':
    main()
