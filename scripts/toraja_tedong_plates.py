"""python -m scripts.toraja_tedong_plates [--reload]"""
import sys
import numpy as np
from core.architecture.toraja_tedong import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(mast="662320",yoke="e54b19",wedge="10c3b2",ivory="ffdf99",terrace="716048",
                  reed="946639",straw="b98246",honey="a36a33",red="cc3311",gold="ffc532",panel="392022",lacquer="e33c1b",ochre="ffbe42")
    name = 'toraja_tedong'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    views = [('exterior',[.36,.49,-1],[0,9,-10],160,None),
             ('interior',[.65,.63,-1],[0,13,0],24,None),
             ('section',[-1,0,0],[0,15,0],34,(0,0)),
             ('joinery',[.83,.58,-1],[0,16.28,-13],6.1,None)]

    def filters(i):
        if i==3:
            mask = (z<-11)&(abs(x)<3)&((r=='mast')|((((r=="ivory")&(y>16.07)&(y<16.81))|((r!="ivory")&(abs(y-16.28)<.34)))&np.isin(r,['yoke','wedge','ivory'])))
            tri[np.isin(r,['yoke','ivory','wedge']),:,2] -= 1.65
            tri[r=='wedge',:,1] += .94
            return mask
        if i==2:
            return abs(x)<9
        if i==1:
            return (abs(x)<8)&(z>-7)&(y<19)&~np.isin(r,['reed','straw','honey','purlin','rafter','red','gold'])&~((x>3.7)&(r=='wall'))
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
