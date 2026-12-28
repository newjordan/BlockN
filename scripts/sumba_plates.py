"""python -m scripts.sumba_plates [--reload]"""
import sys
import numpy as np
from core.architecture.sumba import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(fork="a44e28",warp="42968c",weft="e59038",drift="ffe43a",tusk="f33920",
                  reed="ae733e",straw="c7914f",honey="e0ab63",ivory="ffe6ab",ochre="d04622",
                  coal="38242a",bamboo="b17942",crest="42271c",finial="ffcb75")
    path = OUT/"sumba.glb"
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.42,.52,-1],[0,9,0],69,None),
             ('interior',[.45,.52,-1],[0,4,14],18,None),
             ('section',[0,0,-1],[0,12,14],29,None),
             ('joinery',[.62,.57,-1],[-2.5,7.95,11.5],4.7,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<8)&(z>5)&(z<22)&(y<9)&~np.isin(roles,[
                'reed','straw','honey','rib','ivory','ochre','coal','bamboo','renji'])
        if i==2:
            return (abs(x)<9)&(tri[:,:,2].min(1)<22.1)&(tri[:,:,2].max(1)>11.4)
        if i==3:
            keep = ((abs(x+2.5)<2)&(abs(z-11.5)<2) | ((roles=="warp")&(abs(z-11.5)<.3)) | ((roles=="weft")&(abs(x+2.5)<.3)))&np.isin(roles,['fork','warp','weft','drift','tusk'])
            for role,delta in [('warp',[0,.7,0]),('weft',[0,1.3,0]),
                               ('drift',[0,.7,-1.1]),('tusk',[-1.1,1.3,0])]:
                tri[keep&(roles==role)] += delta
            return keep
        return np.ones(len(tri),bool)
    compare('sumba',tri,rgb,views,filters)


if __name__=='__main__':
    main()
