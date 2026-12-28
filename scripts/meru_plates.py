"""python -m scripts.meru_plates"""
import numpy as np
from core.architecture.meru import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(lap='dd6836',peg='21c599',gold='ffbd39',gilt='efa935',
                  brick='ad4a31',teak='a54b23',water='50afae',screen='993421',
                  ijuk='353237',thatch='393739',fibre='464341',fringe='282832',rafter='b47947')
    path = OUT/'meru.glb'
    export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[-.55,.55,-1],[0,13,0],71,None),
             ('interior',[-.6,.42,-1],[0,5,0],13,(2,-3)),
             ('section',[-1,0,0],[0,21,0],47,(0,0)),
             ('joinery',[-.46,1,-1],[0,8.35,0],7.1,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<9)&(z<9)&(y<9.1)
        if i==2:
            return (x<9)&(abs(z)<10)
        if i==3:
            keep = (y>=8)&(y<8.7)&np.isin(roles,['lap','peg'])
            tri[keep&(roles=='peg'),:,1] += .94
            # Reload emits one contiguous triangle group per identical rail.
            mask = keep&(roles=='lap')
            rails = tri[mask].reshape(4,-1,3,3)
            centers = (rails.min((1,2))+rails.max((1,2)))/2
            rails += (centers*[.24,0,.24])[:,None,None,:]
            tri[mask] = rails.reshape(-1,3,3)
            return keep
        return np.ones(len(tri),bool)
    compare('meru',tri,rgb,views,filters)


if __name__=='__main__':
    main()
