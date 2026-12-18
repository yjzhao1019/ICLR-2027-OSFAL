"""Parameter-free training intervention on the model's actual retrieval CLS."""
from contextlib import contextmanager

import torch
import torch.nn.functional as F


@contextmanager
def retrieval_mode(model):
    states = [(module,module.training) for module in model.modules()]
    try:
        model.eval()
        yield
    finally:
        for module, state in states:
            module.training = state


def correlation(a,b):
    a,b=a-a.mean(),b-b.mean()
    denominator=a.norm()*b.norm()
    return float((a*b).sum()/denominator) if denominator>1e-10 else None


def identity_evidence_forward(model, pack):
    device=next(model.parameters()).device
    images=pack['images'].to(device)
    cameras=pack['cameras'].to(device)
    def extract(x,c):
        return F.normalize(model(x,camids=c,mode=pack['modality']+1).float(),dim=1)
    with retrieval_mode(model), torch.autocast(device_type='cuda',enabled=False):
        with torch.no_grad():
            ref=torch.cat([extract(images[i:i+32],cameras[i:i+32]) for i in range(0,len(images),32)])
            anchor=images[0]
            h,w=anchor.shape[-2:]
            if h%4 or w%4:
                raise ValueError('evidence input must divide into a 4x4 grid')
            boxes=[(r*h//4,(r+1)*h//4,c*w//4,(c+1)*w//4) for r in range(4) for c in range(4)]
            variants=anchor[None].repeat(32,1,1,1)
            generator=torch.Generator().manual_seed(pack['noise_seed'])
            for fill in range(2):
                for k,(y0,y1,x0,x1) in enumerate(boxes):
                    region=variants[fill*16+k,:,y0:y1,x0:x1]
                    if fill==0:
                        region.zero_()
                    else:
                        region.copy_((torch.rand(region.shape,generator=generator)*2-1).to(device))
            masked=extract(variants,cameras[:1].repeat(32))
            delta=(ref[:1]-masked).reshape(2,16,-1)
            components, references=[],[]
            offset=17
            for relation,count in enumerate(pack['negative_counts']):
                positive=ref[1+8*relation:9+8*relation]
                candidate=ref[offset:offset+count]
                order=(candidate@ref[0]).argsort(descending=True)[:8]
                order=torch.cat((order[::2],order[1::2]))
                negative=candidate[order]
                references.append((positive,negative))
                a,b=delta@positive.T,delta@negative.T
                components.append((a,b))
                offset+=count
            pooled=torch.stack([a.reshape(2,16,2,4).mean(-1)-b.reshape(2,16,2,4).mean(-1) for a,b in components])
            guided=int((pooled[0,0,:,0]-pooled[1,0,:,0]).argmax())
            useful=int(pooled[1,0,:,0].argmax())
            selected=pack['random_region'] if pack['mode']=='random' else guided
            stats={k:pack[k] for k in ('epoch','iteration','rank','pid','modality','view','audit','same_camera_differs')}
            stats.update({'mode':pack['mode'],'selected_region':selected,'guided_region':guided,
                          'reference_images':len(images),'area_fraction':1/16,
                          'cross_fill_corr':correlation(pooled[1,0,:,1],pooled[1,1,:,1])})
            for fill,name in enumerate(('gray','noise')):
                a,b=components[1][0][fill],components[1][1][fill]
                pairs=[correlation(a[:,i]-b[:,i],a[:,i+4]-b[:,i+4]) for i in range(4)]
                pairs=[value for value in pairs if value is not None]
                single=sum(pairs)/len(pairs) if pairs else None
                pooled_corr=correlation(pooled[1,fill,:,0],pooled[1,fill,:,1])
                same,cross=pooled[0,fill,:,1],pooled[1,fill,:,1]
                stats.update({f'{name}_pooled_corr':pooled_corr,
                              f'{name}_single_corr':single,
                              f'{name}_corr_gain':pooled_corr-single if single is not None and pooled_corr is not None else None,
                              f'{name}_useful_advantage':float(cross[useful]-cross.mean()),
                              f'{name}_target_advantage':float((same-cross)[guided]-(same-cross).mean()),
                              f'{name}_target_cross_effect':float(cross[guided])})
            positive,negative=references[1]
            # Group A selects the region; disjoint group B supplies the loss.
            positive,negative=positive[4:].detach(),negative[4:].detach()
            clean_margins=(ref[0]@positive.T)[:,None]-(ref[0]@negative.T)[None,:]
            stats['clean_pair_accuracy']=float((clean_margins>0).float().mean())
            stats['clean_margin']=float(clean_margins.mean())
        if pack['supervise']:
            # Re-forward just the selected input WITH gradients. No patch/CLS
            # replacement and no reference-feature gradient or injection.
            current=extract(variants[selected:selected+1].detach(),cameras[:1])
            margins=(current@positive.T)[:,:,None]-(current@negative.T)[:,None,:]
            loss=F.relu(pack['margin']-margins).mean()
            if current.requires_grad:
                current.register_hook(lambda grad: stats.update(cls_gradient_norm=float(grad.float().norm())))
            stats['masked_pair_accuracy']=float((margins.detach()>0).float().mean())
        else:
            loss=images.new_zeros(())
            margins=(masked[selected]@positive.T)[:,None]-(masked[selected]@negative.T)[None,:]
            stats['masked_pair_accuracy']=float((margins>0).float().mean())
        stats['loss']=float(loss.detach())
        stats['supervised']=pack['supervise']
    return loss,stats
