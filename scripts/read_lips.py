#!/usr/bin/env python3
"""Language-neutral visual tracking, with local visual speech backends."""
import argparse
from contextlib import ExitStack
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('video', type=Path)
parser.add_argument('--language','--lang', default='auto', help='Any language tag. auto tracks motion; zh-en or en-zh selects mixed speech.')
parser.add_argument('--mixed-backend', choices=['auto','cocovsr','dual'], default='auto',
                    help='Mixed speech: local CoCoVSR if configured, or compare zh and en separately')
parser.add_argument('--cocovsr-home', type=Path, default=os.getenv('COCOVSR_HOME') or None,
                    help='Trusted local CoCoVSR root containing src and checkpoints')
parser.add_argument('--ctc-dir', type=Path, help='Compatible local visual CTC model and tokens directory')
parser.add_argument('--alignment',choices=['mesh','blaze'],default=None)
parser.add_argument('--runtime', type=Path, default=os.getenv('CNVSRC_HOME') or
                    Path.home()/'.local/share/lip-reading')
parser.add_argument('--start', type=float, default=0)
parser.add_argument('--duration', type=float, help='seconds, up to 30 per window')
parser.add_argument('--crop', help='W:H:X:Y for one face, in original display pixels')
parser.add_argument('--cuts', type=float, nargs='+', help='optional internal boundaries, seconds relative to window')
parser.add_argument('--beam', type=int, default=16)
parser.add_argument('--motion-only', action='store_true')
args = parser.parse_args()
language=args.language.strip().lower().replace('_','-')
if not language:
    parser.error('Use a language tag or auto')
src = args.video.expanduser().resolve()
rt = args.runtime.expanduser().resolve()
modeldir=args.ctc_dir.expanduser().resolve() if args.ctc_dir else None
mixed=language in {'zh-en','en-zh'} and not modeldir
if not mixed and args.mixed_backend!='auto':
    parser.error('--mixed-backend requires --language zh-en or en-zh without --ctc-dir')
if modeldir is None and not mixed and re.fullmatch(r'[a-z0-9]+(?:-[a-z0-9]+)*',language):
    for code in dict.fromkeys([language,language.split('-')[0]]):
        candidate=rt/'模型'/code
        if (candidate/'tokens.json').is_file() and (candidate/'lipread_ctc.int8.onnx').is_file():
            modeldir=candidate
            break
mandarin=language in {'zh','cmn','zh-cn','zh-hans','zh-hant','zh-tw','zh-hans-cn','mandarin','普通话','中文'}
if language in {'english','英语','英文'} and not modeldir:
    modeldir=rt/'模型/en'
if modeldir and not args.alignment:
    args.alignment='blaze'
if not src.is_file():
    parser.error('Input must be a local video file')
if args.crop and not re.fullmatch(r'[1-9]\d*:[1-9]\d*:\d+:\d+', args.crop):
    parser.error('Expected W:H:X:Y')
if not 0 <= args.start < float('inf') or (args.duration is not None and not 0 < args.duration <= 30):
    parser.error('Choose a nonnegative start and 0 < duration <= 30 seconds')
if not 1 <= args.beam <= 64:
    parser.error('Beam must be in 1..64')
if not shutil.which('ffmpeg'):
    parser.error('Local FFmpeg unavailable')
py = rt/'.venv/bin/python'
if not py.is_file() or not (rt/'vendor/preparation/20words_mean_face.npy').is_file():
    parser.error('CNVSRC runtime missing. Set CNVSRC_HOME or supply --runtime')
if Path(sys.prefix).resolve() != (rt/'.venv').resolve():
    os.execv(str(py), [str(py), '-IB', str(Path(__file__).resolve()), *sys.argv[1:]])
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', MPLBACKEND='Agg',
                  MPLCONFIGDIR=str(rt/'.cache'), PYTHONDONTWRITEBYTECODE='1')
import cv2
import mediapipe as mp
import numpy as np

FPS = 25
def emit(stage, **values):
    print(json.dumps(dict(stage=stage, **values), ensure_ascii=False), flush=True)

def frames():
    # Disable audio, text and metadata. Pipe only RGB pixels, never persist source frames.
    filters = (['crop='+args.crop] if args.crop else []) + [
        'fps=25','scale=min(720\\,iw):min(720\\,ih):force_original_aspect_ratio=decrease']
    cmd = ['ffmpeg','-nostdin','-v','error','-protocol_whitelist','file,pipe',
           '-ss',str(args.start),'-i',str(src),'-map','0:V:0','-an','-sn','-dn',
           '-map_metadata','-1','-t',str(args.duration or 30.08),'-vf',','.join(filters),
           '-vcodec','ppm','-pix_fmt','rgb24','-f','image2pipe','-']
    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as p:
        try:
            while True:
                head = p.stdout.readline()
                if not head:
                    break
                if head.strip() != b'P6':
                    raise ValueError('Expected RGB stream')
                w,h = map(int,p.stdout.readline().split())
                if p.stdout.readline().strip()!=b'255':
                    raise ValueError('Unexpected bit depth')
                yield np.frombuffer(p.stdout.read(w*h*3),np.uint8).reshape(h,w,3)
        finally:
            p.stdout.close()
            if sys.exc_info()[0] is not None:
                p.terminate()
        if p.wait():
            raise SystemExit('Failed to decode the requested video window')

def track():
    ids=[197,2,33,133,362,263,61,291,61,40,37,0,267,270,291,321,314,17,84,91,78,81,13,311,308,402,14,178]
    gray, marks, blaze_marks = [], [], []
    limit=500 if (modeldir or mixed) and not args.motion_only else 750
    with ExitStack() as stack:
        mesh=stack.enter_context(mp.solutions.face_mesh.FaceMesh(max_num_faces=2,
            refine_landmarks=True,min_detection_confidence=.55))
        detector=None
        if args.alignment=='blaze' and not args.motion_only:
            detector=stack.enter_context(mp.solutions.face_detection.FaceDetection(
                model_selection=0,min_detection_confidence=.4))
        for image in frames():
            if len(gray) == limit:
                raise SystemExit(f'More than {limit/FPS:g} s. Run consecutive --start / --duration windows.')
            faces=mesh.process(image).multi_face_landmarks or []
            if len(faces)>1:
                raise SystemExit('Multiple faces. Use --crop for the intended speaker.')
            if detector is not None:
                ds=detector.process(image).detections or []
                if len(ds)==1:
                    blaze_marks.append([[p.x*image.shape[1],p.y*image.shape[0]]
                        for p in ds[0].location_data.relative_keypoints[:4]])
                else:
                    blaze_marks.append(np.full((4,2),np.nan))
            gray.append(cv2.cvtColor(image,cv2.COLOR_RGB2GRAY))
            if faces:
                p=faces[0].landmark
                marks.append([[p[i].x*image.shape[1],p[i].y*image.shape[0]] for i in ids])
            else:
                marks.append(np.full((len(ids),2),np.nan))
    if len(gray)<8:
        raise SystemExit('Too few frames to decode')
    m=np.asarray(marks)
    good=np.isfinite(m[:,0,0])
    gaps=np.diff(np.r_[-1,np.flatnonzero(good),len(good)])-1
    if good.mean()<.85 or gaps.max()>5:
        raise SystemExit(f'Face lost in {sum(~good)} frames. Select a continuous single-face interval.')
    for col in m.reshape(len(m),-1).T:
        col[~good]=np.interp(np.flatnonzero(~good),np.flatnonzero(good),col[good])
    width=np.linalg.norm(m[:,6]-m[:,7],axis=1)
    opening=np.linalg.norm(m[:,22]-m[:,26],axis=1)/np.maximum(1,width)
    a=np.convolve(np.pad(opening,1,mode='edge'),[.2,.6,.2],mode='valid')
    peaks=[i for i in range(1,len(a)-1) if a[i-1]<a[i]>=a[i+1] and
           a[i]-max(a[max(0,i-4):i].min(), a[i+1:i+5].min())>.025]
    emit('motion',frames=len(m),fps=FPS,interpolated=int(sum(~good)),start=args.start,
         median_mouth_px=round(float(np.median(width)),1),opening_peaks_s=[i/FPS for i in peaks])
    if args.motion_only or (not mixed and not modeldir and not mandarin):
        if not args.motion_only:
            emit('visual_only',language=language,reason='No single model selected. Compare language candidates or supply a matching local backend.')
        return
    reference=np.load(rt/'vendor/preparation/20words_mean_face.npy',allow_pickle=False)
    ref=reference[[28,33,36,39,42,45,48,54]]
    use_blaze=False
    if args.alignment=='blaze':
        pts=np.asarray(blaze_marks)
        valid=np.isfinite(pts[:,0,0])
        if valid.mean()>=.85 and np.diff(np.r_[-1,np.flatnonzero(valid),len(valid)]).max()<=6:
            for col in pts.reshape(len(pts),-1).T:
                col[~valid]=np.interp(np.flatnonzero(~valid),np.flatnonzero(valid),col[valid])
            m=pts
            use_blaze=True
            ref=np.array([reference[i:j].mean(0) for i,j in [(36,42),(42,48),(31,36),(48,68)]])
        else:
            print('Unreliable BlazeFace tracking. Using mesh alignment.',file=sys.stderr)
    side=96 if mixed else 88
    out=[]
    for i,im in enumerate(gray):
        r=min(6,i,len(gray)-1-i)
        s=m[i-r:i+r+1].mean(0)
        s+=m[i].mean(0)-s.mean(0)
        M=cv2.estimateAffinePartial2D(s[:8],ref,method=cv2.LMEDS)[0]
        if M is None:
            raise SystemExit('Unstable landmark alignment')
        M[:,2]=side//2-M[:,:2]@(s[3] if use_blaze else s[8:].mean(0))
        out.append(cv2.warpAffine(im,M,(side,side)))
    return np.array(out),('blaze' if use_blaze else 'mesh')

def run(v,emit=emit):
    import torch
    import yaml
    sys.path.insert(0,str(rt/'vendor'))
    from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E
    from espnet.nets.batch_beam_search import BatchBeamSearch
    torch.set_num_threads(4)
    conf=yaml.safe_load((rt/'vendor/conf/test_cnvsrc-single.yaml').read_text())['model']['visual_backbone']
    conf.update(ddim=conf['adim'],dheads=conf['aheads'])
    tokens=['<blank>']+[s.split()[0] for s in (rt/'vendor/datamodule/char_units.txt').read_text().splitlines()]+['<eos>']
    model=E2E(len(tokens),argparse.Namespace(**conf))
    state=torch.load(rt/'模型/model.pth',map_location='cpu',weights_only=True)
    model.load_state_dict(state,strict=True)
    del state
    model.eval()
    def text(ids):
        return ''.join(tokens[i] if len(tokens[i])==1 else '□' for i in ids if 0<i<len(tokens)-1)
    def infer(seq):
        x=(torch.from_numpy(seq).float()/255.-.421)/.165
        z=model.encoder(x[None,:,None,:,:],None)[0].squeeze(0)
        prob=model.ctc.log_softmax(z).exp().numpy()
        ids=prob.argmax(1)
        # Keep a single frame of maximum support for each consecutive nonblank run.
        ends=np.r_[0,np.flatnonzero(np.diff(ids))+1,len(ids)]
        events=[]
        for l,r in zip(ends,ends[1:]):
            k=ids[l]
            if 0<k<len(tokens)-1:
                i=int(l+prob[l:r,k].argmax())
                events.append((i,text([k]),float(prob[i,k])))
        if not events:
            return [],[]
        beam=BatchBeamSearch(beam_size=args.beam,vocab_size=len(tokens),scorers=model.scorers(),
            weights={'decoder':.7,'ctc':.3},sos=len(tokens)-1,eos=len(tokens)-1,
            token_list=tokens,pre_beam_score_key='decoder')
        beam.eval()
        return events,[text(h.yseq.tolist()) for h in beam(z)[:3]]
    with torch.inference_mode():
        views=[v,v[:,:,::-1].copy()]
        full=[infer(view) for view in views]
        events=full[0][0]
        if not events:
            raise SystemExit('No stable speech events. Do not infer a sentence from silence.')
        if args.cuts is not None:
            cuts=[round(c*FPS) for c in args.cuts]
        else:
            cuts=[]
            for left,right in zip(events,events[1:]):
                mid=(left[0]+right[0])//2
                if right[0]-left[0]>=18 and mid-(cuts or [0])[-1]>=16 and len(v)-mid>=16:
                    cuts.append(mid)
        edges=[0,*cuts,len(v)]
        if min(np.diff(edges))<8:
            raise SystemExit('Check cuts. Each interval needs at least 8 frames.')
        regions=[]
        for l,r in zip(edges,edges[1:]):
            passes=[infer(view[l:r]) for view in views] if cuts else full
            regions.append((l,r,passes))
        def counts(pair):
            return [len(pair[0]),len(pair[1][0]) if pair[1] else 0]
        emit('counts',whole=[counts(p) for p in full],
             segments=[dict(seconds=[l/FPS,r/FPS],lengths=[counts(p) for p in passes])
                       for l,r,passes in regions])
        def report(pair):
            return dict(ctc=''.join(e[1] for e in pair[0]),candidates=pair[1])
        for l,r,passes in regions:
            rows=[]
            for i,c,score in events:
                if not l<=i<r:
                    continue
                mirrors=[e for e in full[1][0] if abs(e[0]-i)<=2]
                other=min(mirrors,key=lambda e:abs(e[0]-i),default=None)
                stable=bool(other and c==other[1] and min(score,other[2])>=.60)
                rows.append([i,round(i/FPS,2),c,other[1] if other else '',stable])
            emit('positions',seconds=[l/FPS,r/FPS],events=rows,
                 partial=''.join(c if ok else '□' for _,_,c,_,ok in rows),
                 local=[report(p) for p in passes])
        emit('whole',views=[report(p) for p in full])

if __name__=='__main__':
    video=track()
    if video is not None:
        crops,alignment=video
        sys.path.insert(0,str(Path(__file__).resolve().parent))
        if mixed:
            from mixed import decode_mixed
            args.cuts = args.cuts or []  # Keep both models on the same window.
            decode_mixed(crops,rt,args,language,alignment,run,emit)
        elif modeldir:
            from visual_ctc import decode
            decode(crops,modeldir,args,alignment,emit)
        else:
            run(crops)
