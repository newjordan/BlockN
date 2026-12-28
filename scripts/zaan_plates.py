"""python -m scripts.zaan_plates [--reload]"""
import sys
import numpy as np
from core.architecture.zaan import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(head='904825',stock='d99a50',peg='ffbd19',green='176050',tile='be5736',
                  rust='db7950',reed='aa8051',red='bf3218',linen='ffecbb',lath='fff3cb',
                  blade='566778',tooth='bacacf',log='ce8e45',deck='a36a47',mast='854321')
    path = OUT/'zaan.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.56,.32,-1],[0,21,0],80,None),
             ('interior',[-1,.48,-.74],[22,4,0],16,None),
             ('section',[-1,0,0],[0,24,0],53,None),
             ('joinery',[1,.27,-.54],[0,30,-10],8,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (x>16)&(x<31)&~np.isin(roles,['tile','rust','green','rafter','ridge'])&(z>-6)
        if i==2:
            return ((x>=0)&(x<10)&(z>-7.6)&~np.isin(roles,['tile','rust','rafter']))|np.isin(roles,['shaft','head','peg','stock','whip','linen','red','lath'])&(z<-7.6)|(roles=='shaft')
        if i==3:
            keep = np.isin(roles,['stock','head','peg'])
            mat = np.array([[np.cos(.57),-np.sin(.57),0],[np.sin(.57),np.cos(.57),0],[0,0,1]])
            local = (tri[keep]-[0,30,-11])@mat
            local[:,:,:2] = np.clip(local[:,:,:2],-2.4,2.4)
            pins = roles[keep]=='peg'
            for axis,mask in enumerate([local[:,:,2].mean(1)>2,local[:,:,2].mean(1)<2]):
                local[pins&mask,:,axis] += 1.65
            tri[keep] = local@mat.T+[0,30,-11]
            return keep
        return np.ones(len(tri),bool)
    compare('zaan',tri,rgb,views,filters)


if __name__=='__main__':
    main()
