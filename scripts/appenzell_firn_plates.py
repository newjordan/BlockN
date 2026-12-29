"""python -m scripts.appenzell_firn_plates [--reload]"""
import sys
import numpy as np
from core.architecture.appenzell_firn import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(heart="994521",sap="df9950",butterfly="ffc72e",red="bd1620",cream="fff8de",
                  ice="afcde4",snow="fffafa",frost="d4e3ed",seat="e7ad5e",terrace="ab6038",
                  brass="ffb624",strap="762b19",stage="dc9354",heartwood="884323")
    name = 'appenzell_firn'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.48,.52,1],[0,12,-9],102,None),
             ('interior',[.19,.28,1],[0,13,-24],41,None),
             ('section',[-1,0,0],[0,14,-9],74,(0,0)),
             ('joinery',[1,.64,.32],[.9,2.38,-39.9],5.4,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            keep = np.isin(r,['heart','sap','butterfly'])&(abs(x)<.6)&(z<-38)&(y<3.72)
            tri[r=='heart',:,2] += .48
            tri[r=='sap',:,2] -= .48
            tri[r=='butterfly',:,0] += 2.8
            return keep
        if i==1:
            return (z<-9)&(abs(x)<25)
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
