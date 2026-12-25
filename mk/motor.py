"""Motor do /svc2 (versao 'mk'): a voz e gerada inteira a partir de uma referencia longa da pessoa.
- referencia: ate 30 s da voz de referencia, escolhidos na mesma regiao de notas de cada trecho da musica (trechos de 25 s, emenda de 1,5 s)
- gerador: base treinada em portugues (checkpoint no R2 privado)
- tocador final que recebe a NOTA da melodia (sem tremido)
- volume de cada frase segue o do cantor (nivelado)"""
import os, sys, glob, time, argparse, pathlib, subprocess, numpy as np, soundfile as sf, librosa, torch, torchaudio
REPO = os.environ.get("MK_REPO", "/app/YingMusic-SVC"); HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO); sys.path.insert(0, HERE)
import my_inference as MI
import modules.rmvpe as _R
from modules.audio import mel_spectrogram
from nsf_hifigan.models import load_model as _nsf_load
def _tlac(self, salience, thred=0.05):                 # versao vetorizada (a original tem laco python por quadro)
    c = np.argmax(salience, axis=1); sal = np.pad(salience, ((0, 0), (4, 4))); idx = (c + 4)[:, None] + np.arange(-4, 5)[None]
    ts = np.take_along_axis(sal, idx, 1); cm = self.cents_mapping[idx]; d = (ts * cm).sum(1) / np.maximum(ts.sum(1), 1e-9); d[sal.max(1) <= thred] = 0; return d
_R.RMVPE.to_local_average_cents = _tlac
SR, HOP = 44100, 512; FPS = SR / HOP
BASE_KEY = os.environ.get("MK_BASE_KEY", "lab-mk25/modelos/base_pt_p2000.pth"); BASE_LOCAL = os.environ.get("MK_BASE_LOCAL", "/app/checkpoints/mk_base.pth")
NSF_DIR = os.environ.get("MK_NSF_DIR", "/app/nsf")
st = lambda f: 12 * np.log2(np.maximum(f, 1) / 440) + 69

def baixa_base():
    if os.path.exists(BASE_LOCAL) and os.path.getsize(BASE_LOCAL) > 1e8: return BASE_LOCAL
    import boto3; from botocore.config import Config
    c = boto3.client("s3", endpoint_url=os.environ["R2_ENDPOINT"], aws_access_key_id=os.environ["R2_ACCESS_KEY"], aws_secret_access_key=os.environ["R2_SECRET_KEY"],
                     region_name="auto", config=Config(signature_version="s3v4"))
    os.makedirs(os.path.dirname(BASE_LOCAL), exist_ok=True); tmp = BASE_LOCAL + ".part"
    c.download_file(os.environ.get("R2_PRIVATE_BUCKET", "mv-studio-privado"), BASE_KEY, tmp); os.replace(tmp, BASE_LOCAL); return BASE_LOCAL

class NSF:                                              # tocador que recebe a nota (fonte harmonica na nota exata + desenho do som)
    def __init__(s, dev):
        s.dev = dev; s.g, _ = _nsf_load(pathlib.Path(glob.glob(f"{NSF_DIR}/*/model.ckpt")[0])); s.g = s.g.to(dev).eval()
    def melB(s, w): return mel_spectrogram(w, 2048, 128, SR, HOP, 2048, 40, 16000)
    @staticmethod
    def quadros(f0_100, n0, n):
        t = (np.arange(n0, n0 + n) * HOP + HOP / 2) / SR * 100; i = np.clip(np.round(t).astype(int), 0, len(f0_100) - 1); v = f0_100[i] > 1
        tv = np.where(f0_100 > 1)[0]
        if len(tv) == 0: return np.zeros(n, np.float32)
        return np.where(v, np.exp(np.interp(t, tv, np.log(f0_100[tv]))), 0).astype(np.float32)
    @torch.no_grad()
    def __call__(s, mB, f0): return s.g(mB.float(), torch.from_numpy(f0).float().to(s.dev)[None]).squeeze().cpu().numpy()

def nivela(y, g, W=0.4, H=441):                        # volume de cada frase segue o do cantor (o balanco fino < 0,4 s fica do motor)
    n = min(len(y), len(g)); e = lambda x: 20 * np.log10(librosa.feature.rms(y=x[:n], frame_length=1764, hop_length=H)[0] + 1e-5)
    ey, eg = e(y), e(g); ok = (eg > eg.max() - 35) & (ey > ey.max() - 45); k = max(1, int(W * 100))
    wv = np.convolve(ok.astype(float), np.ones(k), "same"); sv = np.convolve(np.where(ok, eg - ey, 0), np.ones(k), "same"); val = wv > k * 0.3
    if not val.any(): return y
    d = np.where(val, sv / np.maximum(wv, 1e-9), np.nan); idx = np.arange(len(d)); d = np.interp(idx, idx[val], d[val]); d -= np.median(d[val])
    d = np.clip(np.convolve(d, np.ones(5) / 5, "same"), -10, 10); z = y * 10 ** (np.interp(np.arange(len(y)) / H, idx, d) / 20)
    return (z * np.sqrt(np.mean(y ** 2) / max(np.mean(z ** 2), 1e-12))).astype(np.float32)

class Motor:
    def __init__(s, steps=50, cfg=1.2, pre_s=30.0):
        s.dev = torch.device("cuda"); s.steps, s.cfg, s.pre_s = steps, cfg, pre_s
        a = argparse.Namespace(checkpoint=baixa_base(), config=f"{REPO}/configs/YingMusic-SVC.yml", cuda=s.dev, fp16=True, diffusion_steps=steps, length_adjust=1.0,
                               inference_cfg_rate=cfg, f0_condition=True, semi_tone_shift=0, output="/tmp/mk_out", expname="mk")
        cwd = os.getcwd(); os.chdir(REPO)
        try: s.model, s.sem, s.f0fn, s.voc, s.camp, s.to_mel, _ = MI.load_models_api(a, device=s.dev)
        finally: os.chdir(cwd)
        s.nsf = NSF(s.dev)
    def r16(s, y): return torchaudio.functional.resample(torch.from_numpy(y).float().to(s.dev)[None], SR, 16000)
    def conteudo(s, w16):
        if w16.size(-1) <= 16000 * 30: return s.sem(w16)
        L, buf, t = [], None, 0
        while t < w16.size(-1):
            ch = w16[:, t:t + 16000 * 30] if buf is None else torch.cat([buf, w16[:, t:t + 16000 * 25]], -1)
            S = s.sem(ch); L.append(S if t == 0 else S[:, 250:]); buf = ch[:, -16000 * 5:]
            t += 16000 * 30 if t == 0 else ch.size(-1) - 16000 * 5
        return torch.cat(L, 1)
    def estilo(s, w16):
        f = torchaudio.compliance.kaldi.fbank(w16, num_mel_bins=80, dither=0, sample_frequency=16000); f = f - f.mean(0, keepdim=True); return s.camp(f[None])
    def janelas(s, ys):                                 # janelas de 5 s da referencia, com o histograma de notas
        W = []
        for i, y in enumerate(ys):
            f = s.f0fn(s.r16(y)[0], thred=0.03)
            for t0 in np.arange(0, max(len(y) / SR - 5, 0) + 1e-9, 2.5):
                seg = f[int(t0 * 100): int((t0 + 5) * 100)]; vv = seg[seg > 1]
                if len(seg) == 0 or len(vv) < 0.5 * len(seg): continue
                h = np.histogram(st(vv), bins=np.arange(30, 91))[0].astype(float); W.append((i, t0, float(np.median(st(vv))), h / h.sum()))
        return W
    def prefixo(s, ys, W, fch):
        if not W: y = np.concatenate(ys)[: int(s.pre_s * SR)]; return y
        vv = fch[fch > 1]; need = np.histogram(st(vv), bins=np.arange(30, 91))[0].astype(float) if len(vv) else np.ones(60)
        need = np.convolve(need / max(need.sum(), 1), [.25, .5, .25], "same"); usados, tot, parts = set(), 0.0, []; md = np.median(st(vv)) if len(vv) else 60
        while tot < s.pre_s and len(usados) < len(W):
            best = max((k for k in range(len(W)) if k not in usados), key=lambda k: float(np.minimum(W[k][3], need).sum()) - 0.15 * abs(W[k][2] - md) / 12)
            usados.add(best); i, t0 = W[best][:2]; y = ys[i][int(t0 * SR): int((t0 + 5) * SR)].copy(); n = int(0.02 * SR); y[:n] *= np.linspace(0, 1, n); y[-n:] *= np.linspace(1, 0, n)
            parts.append(y); tot += 5; need = np.maximum(need - 0.5 * W[best][3] * need.sum(), 0); need = need / max(need.sum(), 1e-9) if need.sum() > 1e-6 else np.ones(60) / 60
        return np.concatenate(parts)
    @torch.no_grad()
    def converte(s, src, ref_ys, seg_s=25.0, ov_s=1.5, progresso=None):
        torch.manual_seed(25); W = s.janelas(ref_ys)
        w16 = s.r16(src); S = s.conteudo(w16); f0np = s.f0fn(w16[0], thred=0.03); F0 = torch.from_numpy(f0np).to(s.dev)[None]
        mel = s.to_mel(torch.from_numpy(src).float().to(s.dev)[None]); T = mel.size(2); C = int(seg_s * FPS); O = int(ov_s * FPS)
        out = np.zeros(T * HOP + 4 * HOP, np.float32); wsum = np.zeros_like(out); a0 = 0; nch = int(np.ceil(max(T - O, 1) / (C - O)))
        k_ch = 0
        while a0 < T:
            b0 = min(T, a0 + C); fch = f0np[int(a0 / FPS * 100): int(b0 / FPS * 100)]
            pre = s.prefixo(ref_ys, W, fch); p16 = s.r16(pre); m2 = s.to_mel(torch.from_numpy(pre).float().to(s.dev)[None]); s2 = s.estilo(p16)
            So = s.sem(p16) if p16.size(-1) <= 16000 * 30 else s.conteudo(p16); Fo = torch.from_numpy(s.f0fn(p16[0], thred=0.03)).to(s.dev)[None]
            cond, _, _, _, _, sr_ = s.model.length_regulator(S, ylens=torch.LongTensor([T]).to(s.dev), n_quantizers=3, f0=F0, style=s2, return_style_residual=True)
            pc, _, _, _, _, sp = s.model.length_regulator(So, ylens=torch.LongTensor([m2.size(2)]).to(s.dev), n_quantizers=3, f0=Fo, style=s2, return_style_residual=True)
            cc = torch.cat([pc, cond[:, a0:b0]], 1); ss = torch.cat([sp, sr_[:, a0:b0]], 1)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                vc = s.model.cfm.inference(cc, torch.LongTensor([cc.size(1)]).to(s.dev), m2, s2, None, s.steps, inference_cfg_rate=s.cfg, style_r=ss)[:, :, m2.size(-1):]
            mA = vc.float(); mB = s.nsf.melB(s.voc(mA).reshape(1, -1).clamp(-1, 1))[:, :, : mA.size(2)]
            w = s.nsf(mB, s.nsf.quadros(f0np, a0, mB.size(2))); n = len(w); fade = np.ones(n, np.float32); k = O * HOP
            if a0 > 0: fade[:k] = np.sin(np.linspace(0, np.pi / 2, k)) ** 2
            if b0 < T: fade[-k:] = np.cos(np.linspace(0, np.pi / 2, k)) ** 2
            s0 = a0 * HOP; e = min(len(out), s0 + n); out[s0:e] += (w * fade)[: e - s0]; wsum[s0:e] += fade[: e - s0]
            k_ch += 1
            if progresso: progresso(k_ch, nch)
            if b0 >= T: break
            a0 = b0 - O
        y = (out / np.maximum(wsum, 1e-3))[: len(src)]
        return nivela(y, src)

def separa(path, outdir):                              # lead / vozes de apoio / instrumental (separador do proprio YingMusic)
    sep = f"{REPO}/accom_separation"; ck = (glob.glob("/app/checkpoints/hf_cache/models--GiantAILab--YingMusic-SVC/snapshots/*/bs_roformer.ckpt") + [None])[0]
    if ck is None:
        from huggingface_hub import hf_hub_download; ck = hf_hub_download("GiantAILab/YingMusic-SVC", "bs_roformer.ckpt", cache_dir="/app/checkpoints/hf_cache")
    stage = os.path.join(outdir, "_stage"); os.makedirs(stage, exist_ok=True); inp = os.path.join(stage, "musica.wav")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", path, "-ar", str(SR), "-ac", "2", inp], check=True)
    r = subprocess.run(["python", "inference.py", "--model_type", "bs_roformer", "--config_path", f"{sep}/ckpt/bs_roformer/config_bd_roformer.yaml", "--start_check_point", ck,
                        "--input_folder", stage, "--store_dir", outdir, "--extract_other"], cwd=sep, capture_output=True, text=True, timeout=900,
                       env={**os.environ, "PYTHONWARNINGS": "ignore", "PYTHONPATH": f"{HERE}/stubs:{sep}:{os.environ.get('PYTHONPATH', '')}"})
    if r.returncode != 0: raise RuntimeError("separacao falhou: " + (r.stderr or "")[-800:])
    st_ = {}
    for lab in ("vocals", "backing_vocal", "instrumental"):
        for c in (f"{outdir}/musica_{lab}.wav", f"{outdir}/musica_{lab}.flac", f"{outdir}/musica/{lab}.wav"):
            if os.path.exists(c): st_[lab] = c; break
    if "vocals" not in st_:
        prod = [os.path.relpath(os.path.join(a, f), outdir) for a, _, fs in os.walk(outdir) for f in fs]; raise RuntimeError(f"separacao sem vocal: {prod[:10]}")
    return st_
