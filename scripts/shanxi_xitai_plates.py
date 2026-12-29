"""python -m scripts.shanxi_xitai_plates [--reload]"""
import sys
import numpy as np
from core.architecture.shanxi_xitai import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(red='c33821',rock='978879',foot='716458',gold='ffca50',jade='239882',
                  silk='ff4211',tile='db8631',glaze='ffb62a',needle='ec9843',shore='c65826',
                  wedge='1affdf',rafter='eaab67',pad='d8c1aa')
    name = 'shanxi_xitai'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    views = [('exterior',[.47,.26,-1],[0,36,-4],101,None),
             ('interior',[.55,.48,-1],[0,39,-4],18,None),
             ('section',[1,0,0],[0,35,-3],25,None),
             ('joinery',[1,.55,-.8],[0,34.1,-7],4.4,None)]
    def filters(i):
        if i==3:
            mask = np.isin(r,['needle','shore','wedge'])&(abs(x)<1)&(y>20)&(y<36)
            tri[r=='wedge',:,0] -= 1.05
            tri[r=='shore',:,1] -= 1.45
            return mask
        if i==2:
            return ((tri[:,:,0].min(1)<.7)&(tri[:,:,0].max(1)>-.7) | ((r=="rock")&(x==2)))&(y>24)&(y<48)
        if i==1:
            return (y>33)&(z>-9)&(r!="rafter")&(tri[:,:,1].max(1)<44)&(abs(x)<12)
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
