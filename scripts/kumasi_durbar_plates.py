"""python -m scripts.kumasi_durbar_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kumasi_durbar import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(jaw='c94d1d',stem='f3ae53',bar='16586c',strut='f28730',rib='ad541a',
                  straw='ffda83',ochre='b45815',honey='ed9528',lake='087a84',red='bc1724',
                  gold='ffc332',ebony='311529',cream='ffefbd',earth='ad6142',seat='fdcb79')
    COLORS.update({'tile_'+k:COLORS[k] for k in ('red','lake','ebony','straw','ochre','honey')},boss='bf2617')
    name = 'kumasi_durbar'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.35,.74,-1],[0,5,0],115,None),
             ('interior',[.46,.27,-1],[0,13,8],29,None),
             ('section',[0,0,-1],[0,10,12],42,None),
             ('joinery',[.85,.56,1],[0,16.2,0],6,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            tri[r=='jaw',:,2] += np.sign(z[r=='jaw',None])*1.26
            tri[r=='bar'] += [1.7,0,0]
            return np.isin(r,['jaw','bar','stem'])&(abs(x)<2)&(abs(z)<2)
        if i==1:
            return (z>-5)&(abs(x)<18)&(z<19)&~np.char.startswith(r.astype(str),'tile_')
        if i==2:
            return (abs(z-12)<1.25)&(abs(x)<18)
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
