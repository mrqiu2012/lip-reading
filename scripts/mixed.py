"""Offline code-switching: CoCoVSR, or time-aligned monolingual evidence."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys

REQUIRED = (
    'src/inference/inference.py', 'checkpoints/model.pth',
    'checkpoints/feature_extractor.pth', 'checkpoints/decoder_lora_best.pt',
    'checkpoints/multilingual/vocab.json', 'checkpoints/multilingual/merges.txt',
)


def mixed_lengths(text):
    # Count surface units, not subwords. Keep digits separate until normalized.
    return dict(hanzi=len(re.findall(r'[\u3400-\u4dbf\u4e00-\u9fff]', text)),
                words=len(re.findall(r"[A-Za-z]+(?:['’][A-Za-z]+)*", text)),
                numbers=len(re.findall(r'\d+(?:[.,]\d+)*', text)))


def joint(video, args, language, edges, alignment):
    if not args.cocovsr_home:
        raise ValueError('Set COCOVSR_HOME or --cocovsr-home to enable CoCoVSR')
    root = args.cocovsr_home.expanduser().resolve()
    missing = [name for name in REQUIRED if not (root/name).is_file()]
    if missing:
        raise ValueError('Missing CoCoVSR files: ' + ', '.join(missing))
    py = os.getenv('COCOVSR_PYTHON') or sys.executable
    cmd = [py, '-IB', str(Path(__file__).resolve()), str(root), language,
           str(args.beam), json.dumps(edges)]
    # Only aligned grayscale pixels cross the process boundary. No file names,
    # labeled manifest, audio, or old predictions are passed to the backend.
    result = subprocess.run(cmd, input=video.tobytes(), stdout=subprocess.PIPE)
    if result.returncode:
        raise RuntimeError('CoCoVSR worker failed; check stderr, dependencies and checkpoints')
    pairs = json.loads(result.stdout)
    spans = list(zip(edges, edges[1:]))
    if len(pairs) != len(spans) + 1 or any(
            len(pair) != 2 or not all(isinstance(s, str) for s in pair) for pair in pairs):
        raise ValueError('Unexpected CoCoVSR response')
    if not any(s.strip() for pair in pairs for s in pair):
        raise ValueError('No CoCoVSR speech hypotheses')
    def lengths(pair):
        return [mixed_lengths(s) for s in pair]
    regions = [([l/25, r/25], pair) for (l, r), pair in zip(spans, pairs[1:])]
    return [
        dict(stage='counts', backend='cocovsr', language=language, alignment=alignment,
             whole=lengths(pairs[0]), segments=[dict(seconds=t, lengths=lengths(p)) for t,p in regions]),
        *(dict(stage='segment', backend='cocovsr', seconds=t, views=p) for t,p in regions),
        dict(stage='whole', backend='cocovsr', views=pairs[0]),
    ]


def decode_mixed(video, rt, args, language, alignment, run_zh, emit):
    from visual_ctc import decode
    cuts = args.cuts or []
    if any(not (0 < c < len(video)/25) for c in cuts):
        raise SystemExit('Cuts must be inside the selected window')
    edges = [0, *(round(c*25) for c in cuts), len(video)]
    if min(r-l for l,r in zip(edges, edges[1:])) < 8:
        raise SystemExit('Each interval needs at least 8 frames')
    if args.mixed_backend != 'dual':
        try:
            rows = joint(video, args, language, edges, alignment)
        except (OSError, ValueError, RuntimeError) as exc:
            if args.mixed_backend == 'cocovsr':
                raise SystemExit(str(exc)) from exc
            emit('fallback', requested='cocovsr', selected='dual', reason=str(exc))
        else:
            for row in rows:
                emit(**row)
            return

    # Same pixels and explicit boundaries in both passes. Do not rank raw
    # scores across different tokenizers or fabricate a bilingual transcript.
    from argparse import Namespace
    crops = video[:,4:92,4:92].copy()
    evidence = []
    for lang in ('zh','en'):
        rows = []
        def collect(stage, **row):
            row.update(backend='dual', language=lang, alignment=alignment)
            rows.append(dict(stage=stage, **row))
        try:
            if lang == 'zh':
                if not (rt/'模型/model.pth').is_file():
                    raise FileNotFoundError('Missing Mandarin model.pth')
                run_zh(crops, collect)
            else:
                folder = rt/'模型/en'
                if not all((folder/p).is_file() for p in ('tokens.json','lipread_ctc.int8.onnx')):
                    raise FileNotFoundError('Missing English ONNX model or vocabulary')
                decode(crops, folder, Namespace(**{**vars(args), 'language':'en'}), alignment, collect)
        except (Exception, SystemExit) as exc:
            emit('unavailable', backend='dual', language=lang, reason=str(exc))
        else:
            evidence.extend(rows)
    if not evidence:
        emit('visual_only', language=language, reason='Neither local decoder succeeded')
        return
    # Show both length estimates before exposing any words.
    order = {'counts':0, 'positions':1, 'whole':2}
    for row in sorted(evidence, key=lambda r:(order[r['stage']], r.get('seconds', [0])[0])):
        emit(**row)


def worker(root, language, beam, edges):
    """CoCoVSR upstream API at 0b7e731. Runs in its own interpreter."""
    import numpy as np
    import torch
    sys.path.insert(0, str(root))
    ckpt = root/'checkpoints'
    sys.argv = [__file__, '--device', os.getenv('COCOVSR_DEVICE', 'cpu'),
                '--ckpt_path', str(ckpt/'model.pth'),
                '--visual_encoder_ckpt_path', str(ckpt/'feature_extractor.pth'),
                '--lora_ckpt_path', str(ckpt/'decoder_lora_best.pt'),
                '--encoder_adapter_mode', 'shared', '--decoder_adapter_mode', 'shared',
                '--decoder_languages', 'zh,en', '--beam_size', beam, '--lang_id', '*']
    from src.inference import inference as api
    # Upstream forward_pass reads the module-level args from its CLI.
    api.args = config = api.load_args()
    device = torch.device(config.device)
    model = api.load_model_on_device(config, device)
    data = np.frombuffer(sys.stdin.buffer.read(), dtype=np.uint8).reshape(edges[-1],96,96)
    def predict(frames):
        tensor = torch.from_numpy(frames.copy()).to(device=device, dtype=torch.float32)
        tensor = (tensor/255)[None,None].repeat(1,3,1,1,1)
        mask = torch.ones(1,1,len(frames), dtype=torch.long, device=device)
        feats = api.maybe_encode_visual_src(model, tensor, mask)
        return api.run_cached(feats, model, device, config, lang_hint=language)[1]
    def views(frames):
        return [predict(frames), predict(frames[:,:,::-1])]
    with torch.inference_mode():
        whole = views(data)
        return [whole] + ([whole] if len(edges)==2 else
                          [views(data[l:r]) for l,r in zip(edges, edges[1:])])


if __name__ == '__main__':
    from contextlib import redirect_stdout
    with redirect_stdout(sys.stderr):
        results = worker(Path(sys.argv[1]), sys.argv[2], sys.argv[3], json.loads(sys.argv[4]))
    print(json.dumps(results, ensure_ascii=False))
