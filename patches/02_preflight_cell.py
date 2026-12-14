# Replacement for the "pre-flight" cell (cell 3): drops the stale piper_phonemize import,
# checks the shim, and fails early if there is no GPU.
import os, importlib, torch

mods = ['torch','torchinfo','torchmetrics','scipy','numpy','tqdm','yaml','mutagen','pronouncing',
        'torchaudio','audiomentations','torch_audiomentations','speechbrain','acoustics','onnx',
        'onnxruntime','soundfile','requests','huggingface_hub','piper','piper_sample_generator','openwakeword']
bad = []
for m in mods:
    try: importlib.import_module(m)
    except Exception as e: bad.append((m, str(e))); print('IMPORT FAIL', m, e)

from openwakeword.data import generate_adversarial_texts, augment_clips, mmap_batch_generator
from openwakeword.utils import compute_features_from_generator, AudioFeatures
from openwakeword.generate_samples import generate_samples   # the ONNX shim from patch 00
print('openwakeword + shim import OK')

assert torch.cuda.is_available(), 'No GPU: Runtime > Change runtime type > T4 GPU, re-run from cell 0'
assert not bad, bad
print('Pre-flight PASSED')
