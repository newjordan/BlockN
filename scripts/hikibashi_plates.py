"""python -m scripts.hikibashi_plates [--reload]"""
import sys
import numpy as np
from core.architecture import hikibashi
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(crag='695e57',terrace='aa9985',river='348497',runner='f1a244',jaw='b64221',
                  sole='75361d',lockbolt='ffcf32',plank='da934e',web='c34a23',baluster='d92d13',bent='942e17')
    path = OUT/'hikibashi.glb'
    if '--reload' not in sys.argv:
        export(path,hikibashi.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.32,.43,-1],[0,9,14],107,None),
             ('interior',[.7,.19,-1],[0,4,0],22,None),
             ('section',[.04,.08,-1],[0,1,0],54,(2,0)),
             ('joinery',[.55,.46,-1],[18,0,0],7,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return ((tri[:,:,2].min(1)>-3.01)|np.isin(roles,["cross","plank"]))&(z<4)&(y<8.6)&(abs(x)<14)
        if i==2:
            return z<4
        if i==3:
            keep = np.isin(roles,['runner','jaw','sole','lockbolt'])&(abs(z+3)<1.1)&(x>0)
            tri[:,:,2] += 3
            tri[roles=='jaw',:,2] += np.sign(z[roles=='jaw',None]+3)*.92
            tri[roles=="runner",:,1] += 1.1
            tri[roles=="jaw",:,1] -= .4
            tri[roles=='sole',:,1] -= .7
            tri[roles=='lockbolt',:,2] -= 2.5
            return keep
        return np.ones(len(tri),bool)
    compare('hikibashi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
