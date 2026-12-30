"""python -m scripts.petajavesi_holvi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.petajavesi_holvi import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(heart='b45226',sap='ffbe61',spring='984321',gold='ffcc48',jade='589b90',
                  copper='41948a',slate='2a595e',log='a85734',pine='be7444',rib='de944f',
                  cream='ffe5a9',honey='edb674',lamina='912e12',boss='ffc847',jamb='c77c3b')
    name = 'petajavesi_holvi'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    views = [('exterior',[1,.51,-.55],[0,19,0],85,None),
             ('interior',[.2,-1,-.33],[0,26,0],30,None),
             ('section',[0,0,-1],[0,27,0],62,None),
             ('joinery',[-1,.9,-.28],[8,25,8],12,None)]

    def filters(i):
        if i==3:
            mask = (x>0)&(z>0)&np.isin(r,['heart','sap'])
            parity = (r[mask]=='heart').astype(int)
            course = parity+2*np.rint(((y[mask]-21.3)/.6-parity)/2)
            tri[mask,:,1] += course[:,None]*1.05
            return mask
        if i==2:
            return (z>0)&(z<11)&(abs(x)<26)
        if i==1:
            return (y>=20)&~np.isin(r,['rib','jade','kawara','post','log','pine'])
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
