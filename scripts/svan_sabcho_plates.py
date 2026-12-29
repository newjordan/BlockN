"""python -m scripts.svan_sabcho_plates [--reload]"""
import sys
import numpy as np
from core.architecture.svan_sabcho import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(fork="ce6b32", blade="f2ab50", drift="00cdbd", gold="ffc158", red="ad3523", blue="235367", snow="e8eef6", ice="acbfd3",seat="c98242",post="955429")
    name = 'svan_sabcho'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [("exterior",[-.52,.46,-1],[0,15,0],98,None),
             ("interior",[-.52,.55,-1],[1,6,8],45,None),
             ("section",[0,0,-1],[0,20,0],78,(2,0)),
             ("joinery",[.7,.64,-1],[21,14,-16],5,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==3:
            keep = (tri[:,:,1].max(1)<14.21)&((tri[:,:,1].min(1)<14.19)|(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])[:,1]>0))&(z<0)&(x>0)&np.isin(r,["fork","blade","drift"])
            tri[r=="blade",:,0] += 1.8
            tri[r=="drift",:,1] += 1.65
            return keep
        if i==1:
            return (y<13)&(z>-8)&(tri[:,:,2].min(1)>-9)&~np.isin(r,["snow","ice","rafter"])
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
