"""Local CTC inference for compatible 25 fps, 88x88 visual speech models."""
import json
import re
import numpy as np

def prefixes(logs, width):
    # State holds log probabilities of paths ending in blank and nonblank.
    neg=-float('inf')
    beam={(): (0.,neg)}
    for row in logs:
        choices=np.argpartition(row,-min(12,len(row)))[-12:]
        new={}
        for prefix,(blank,nonblank) in beam.items():
            total=np.logaddexp(blank,nonblank)
            a,b=new.get(prefix,(neg,neg))
            a=np.logaddexp(a,total+row[0])
            if prefix:
                b=np.logaddexp(b,nonblank+row[prefix[-1]])
            new[prefix]=(a,b)
            for tok in choices:
                if tok==0 or tok==len(row)-1 or row[tok]<-13:
                    continue
                base=blank if prefix and tok==prefix[-1] else total
                key=prefix+(int(tok),)
                a,b=new.get(key,(neg,neg))
                new[key]=(a,np.logaddexp(b,base+row[tok]))
        beam=dict(sorted(new.items(),key=lambda kv:np.logaddexp(*kv[1]),reverse=True)[:width])
    return list(beam)

def decode(v,root,args,alignment,emit):
    import onnxruntime as ort
    options=ort.SessionOptions()
    options.intra_op_num_threads=3
    options.inter_op_num_threads=1
    sess=ort.InferenceSession(str(root/'lipread_ctc.int8.onnx'),options,providers=['CPUExecutionProvider'])
    tokens=json.loads((root/'tokens.json').read_text())
    if not isinstance(tokens,list) or len(tokens)<3 or tokens[0]!='<blank>':
        raise ValueError('Expected indexed token list with blank at 0')
    def join(ids):
        return ''.join(tokens[i] for i in ids).replace('▁',' ').strip()
    def infer(seq):
        x=(seq.astype('float32')/255.-.421)/.165
        scores=sess.run(['log_probs'],{'video':x[None,None]})[0]
        if scores.shape!=(len(seq),len(tokens)) or not np.isfinite(scores).all():
            raise ValueError('Unexpected CTC output')
        ids=scores.argmax(1)
        bounds=np.r_[0,np.flatnonzero(np.diff(ids))+1,len(ids)]
        events=[]
        for l,r in zip(bounds,bounds[1:]):
            k=int(ids[l])
            if 0<k<len(tokens)-1:
                i=int(l+scores[l:r,k].argmax())
                top=np.argsort(-scores[i])[:4]
                events.append([i,k,round(float(np.exp(scores[i,k])),3),
                               [tokens[j] for j in top if 0<j<len(tokens)-1 and j!=k]])
        texts=[join(e[1] for e in events)]
        texts.extend(join(h) for h in prefixes(scores,args.beam))
        return (events,list(dict.fromkeys(texts))[:4])
    def counts(pair):
        return [len(re.findall(r"[^\W_]+(?:['’][^\W_]+)*",s)) for s in pair[1]]
    views=[v,v[:,:,::-1].copy()]
    full=[infer(view) for view in views]
    first=full[0][0]
    if args.cuts is not None:
        cuts=[round(t*25) for t in args.cuts]
    else:
        cuts=[]
        for a,b in zip(first,first[1:]):
            c=(a[0]+b[0])//2
            if b[0]-a[0]>=23 and c-(cuts or [0])[-1]>=20 and len(v)-c>=20:
                cuts.append(c)
    edges=[0,*cuts,len(v)]
    if min(np.diff(edges))<8:
        raise SystemExit('Each interval needs at least 8 frames')
    regions=[(l,r,[infer(z[l:r]) for z in views] if cuts else full) for l,r in zip(edges,edges[1:])]
    emit('counts',language=args.language,alignment=alignment,unit='space-delimited words',
         whole=[counts(p) for p in full],segments=[dict(seconds=[l/25,r/25],
         lengths=[counts(p) for p in pairs]) for l,r,pairs in regions])
    for l,r,pairs in regions:
        events=[]
        for i,k,prob,other in first:
            if l<=i<r:
                matches=[e for e in full[1][0] if abs(e[0]-i)<=3 and e[1]==k]
                agree=any(min(prob,e[2])>=.5 for e in matches)
                events.append(dict(t=i/25,piece=tokens[k],support=prob,alternatives=other,stable=agree))
        emit('positions',seconds=[l/25,r/25],events=events,local=[pair[1] for pair in pairs])
    emit('whole',views=[p[1] for p in full])
