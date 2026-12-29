"""python -m scripts.orkney_thing_plates [--reload]"""
import sys
import numpy as np
from core.architecture.orkney_thing import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(mast="ce793e",floor="d04422",tusk="15cbb5",keel="f6b557",leg="e49043",
                  rib="ce7839",pine="ebb965",tar="29384a",sea="387078",light="ffdd83",
                  gold="ffb533",red="a93121",stave="693528")
    name = "orkney_thing"
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members,emission={'light':[1,.54,.12]})
    tri,rgb,r = reload(path)
    views = [('exterior',[-.28,1.2,-1],[0,8,0],112,None),
             ('interior',[.18,.15,-1],[0,8,32],22,None),
             ('section',[0,0,-1],[0,8,32],22,None),
             ('joinery',[.72,.68,-1],[0,15.35,31.5],6.4,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==3:
            tri[r=='floor',:,1] -= .85
            tri[r=='floor',:,2] -= 1.45
            tri[r=='tusk',:,1] += .55
            tri[r=='tusk',:,2] += np.sign(x[r=='tusk',None])*.95
            # At shared end planes keep only this billet's outward faces.
            u,v,w = tri.transpose(1,0,2)
            nz = np.cross(v-u,w-u)[:,2]
            local = (abs(z-32)<1)|((abs(z-32)==1)&((z-32)*nz>0))
            return local & (abs(x)<2) & np.isin(r,['floor','tusk','keel'])
        if i==2:
            return (abs(z-32)<1.01)&(abs(x)<10)
        if i==1:
            return (z>21.99)&(abs(x)<10)
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
