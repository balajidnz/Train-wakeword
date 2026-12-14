# Replacement for the "install deps" cell (cell 1). The piper-phonemize install is removed:
# the current Piper (piper1-gpl) embeds espeak-ng in the piper-tts wheel, and piper-phonemize
# has no wheels for Colab's Python 3.13. Keep the `!` lines: this is a notebook cell.
assert '_STEP_0_OK' in dir(), 'Run cell 0 (Config) first!'

!apt-get install -y -qq cmake espeak-ng espeak-ng-data libespeak-ng-dev libsndfile1 pkg-config build-essential ffmpeg unzip 2>&1 | tail -3
!pip install -q webrtcvad mutagen==1.47.0 torchinfo torchmetrics pyyaml tqdm datasets soundfile audiomentations torch_audiomentations pronouncing onnxruntime onnx speechbrain acoustics scipy requests huggingface_hub
!pip install -q --no-deps piper-tts
!pip install -q piper-sample-generator

import torch, torchinfo, torchmetrics, scipy, numpy, yaml, mutagen, pronouncing
import torchaudio, audiomentations, torch_audiomentations, speechbrain, acoustics
import onnx, onnxruntime, soundfile, requests
from piper import PiperVoice
import piper_sample_generator
print('All deps import cleanly.')
_STEP_1_OK = True
