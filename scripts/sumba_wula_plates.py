"""python -m scripts.sumba_wula_plates [--reload]"""
import sys
import numpy as np
from core.architecture.sumba_wula import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(trunk='8a4022',warp='c8571e',weft='994327',cane='ffce52',rib='aa602f',ring='602417',red='ac321a',ivory='fff2cb',coal='271c26',reed='ad733a',rush='bd8344',straw='c88e48',ground='75844e',mat='efbb63',screen='cf9c65')
    name = 'sumba_wula'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.38,.66,-1],[0,10,-18],98,None),
             ('interior',[.34,.54,-1],[0,6,0],22,(2,-4)),
             ('section',[0,0,-1],[0,15,0],34,(2,0)),
             ('joinery',[.62,.58,-1],[3,10.6,-3],3.8,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        center = (abs(x)<12)&(abs(z)<12)&(r!='ground')
        if i==3:
            tri[r=='weft',:,1] += .55
            tri[r=='cane',:,0] += 1.1
            return center&(x>0)&(z<0)&np.isin(r,['trunk','warp','weft','cane'])
        if i==2:
            return center
        if i==1:
            return center&(y<13)&~np.isin(r,['rush','reed','straw','rib','ring'])
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
