# Run as a NEW cell right after the "clone + voices + patches" cell (cell 2).
# Why: the current piper-sample-generator imports the old `piper_train` package at load time
# (not installable on Python 3.13), and the old .pt voice needs it for real. We stub the import
# and use the ONNX build of the same LibriTTS voice instead.
import os, site, textwrap, requests

sp = site.getsitepackages()[0]
os.makedirs(f'{sp}/piper_train/vits', exist_ok=True)
open(f'{sp}/piper_train/__init__.py', 'w').write('')
open(f'{sp}/piper_train/vits/__init__.py', 'w').write('')
open(f'{sp}/piper_train/vits/commons.py', 'w').write('# stub: only the legacy .pt voice path needs this\n')

# Make /content/openwakeword importable from SUBPROCESSES (train.py is run as a subprocess;
# the editable install fails on Python 3.13 because speexdsp-ns has no wheel).
open(f'{sp}/openwakeword_local.pth', 'w').write('/content/openwakeword\n')

VOICES_DIR = '/content/piper-voices'
os.makedirs(VOICES_DIR, exist_ok=True)
base = 'https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_US/libritts_r/medium/'
for fn in ['en_US-libritts_r-medium.onnx', 'en_US-libritts_r-medium.onnx.json']:
    dst = f'{VOICES_DIR}/{fn}'
    if not os.path.exists(dst) or os.path.getsize(dst) < 1000:
        r = requests.get(base + fn, timeout=300); r.raise_for_status()
        open(dst, 'wb').write(r.content)
    print(f'ok {fn}: {os.path.getsize(dst)/1e6:.1f} MB')

VOICE = f'{VOICES_DIR}/en_US-libritts_r-medium.onnx'
shim = textwrap.dedent(f'''
    from piper_sample_generator.__main__ import generate_samples_onnx as _gen_onnx

    _VOICES = [{VOICE!r}]

    def generate_samples(*, text, max_samples, output_dir, file_names=None,
                         noise_scales=None, noise_scale_ws=None, length_scales=None,
                         model=None, **kwargs):
        shared = dict(text=text, max_samples=max_samples, output_dir=output_dir)
        if file_names is not None: shared["file_names"] = file_names
        if noise_scales: shared["noise_scales"] = noise_scales
        if noise_scale_ws: shared["noise_scale_ws"] = noise_scale_ws
        if length_scales: shared["length_scales"] = length_scales
        return _gen_onnx(model=_VOICES, **shared, **kwargs)
''')
# train.py imports generate_samples from the piper-sample-generator path in the config,
# the notebook also copies one into openwakeword: write BOTH.
for p in ['/content/piper-sample-generator/generate_samples.py',
          '/content/openwakeword/openwakeword/generate_samples.py']:
    open(p, 'w').write(shim)
    print('wrote', p)
VOICE_MODELS = [VOICE]   # the pre-flight cell checks this variable
