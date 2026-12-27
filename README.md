# Train-wakeword

Train a custom [openWakeWord](https://github.com/dscripka/openWakeWord) wake word on **Google Colab in December 2026**, when the official notebook no longer runs. This repo collects the fixes that got a working model out the other end ("hello bhumi" → `models/hello_bhumi.onnx`).

Colab now runs **Python 3.13**. The dependency chain behind the stock notebooks breaks on it in four places, all documented below with the cell to paste in.

## TL;DR (use the working notebook)

[`train_wakeword.ipynb`](train_wakeword.ipynb) is the notebook **as it actually ran**: all fixes below are already applied to its cells, and the saved outputs show a successful run. Open it in Colab: <https://colab.research.google.com/github/balajidnz/Train-wakeword/blob/main/train_wakeword.ipynb>

1. **Runtime → Change runtime type → T4 GPU** *before* you start. Without a GPU, training takes hours and the pre-flight check fails. Changing the runtime later resets the session.
2. In the config cell, set your phrase(s) and model name, for example:
   ```python
   TARGET_PHRASE = ['hello bhumi', 'hello boo mee', 'hello boomi']
   MODEL_NAME    = 'hello_bhumi'
   ```
   Give several phonetic spellings: the TTS voices read a made-up word differently, and it teaches the model the real sound. Avoid loose variants of common words (more false triggers).
3. Run all cells in order. Expect roughly 75-90 minutes on a T4. Download the `.onnx` / `.tflite` at the end, before the session ends.

### Applying the fixes to a different notebook

If you start from the upstream notebook instead, add these cells (files in [`patches/`](patches/)):

| Where | File | Fixes |
|---|---|---|
| Replace the install cell | [`03_install_cell_without_piper_phonemize.py`](patches/03_install_cell_without_piper_phonemize.py) | Issue 1 |
| New cell after the clone/voices cell | [`00_after_install_stub_piper_train_and_onnx_voice.py`](patches/00_after_install_stub_piper_train_and_onnx_voice.py) | Issues 2, 3, 4 |
| Replace the pre-flight cell | [`02_preflight_cell.py`](patches/02_preflight_cell.py) | Issue 1 (stale check) + GPU check |
| New cell before the config + generate-clips cell | [`01_before_generate_clips_phonemizer_model.py`](patches/01_before_generate_clips_phonemizer_model.py) | Issue 5 |

> **Note:** the patch files were written from the fixes applied during one successful run (Dec 2026) and saved separately afterwards. The notebook is the tested artifact; the patch files were not re-run from scratch. If a cell misbehaves, open an issue with the traceback.

## Issues we hit, and why

### 1. `ModuleNotFoundError: No module named 'piper_phonemize'`
`piper-phonemize` has no wheel for Python 3.13 (`No matching distribution found`, even `piper-phonemize-cross`; source builds fail too). **It isn't needed any more**: Piper development moved to [OHF-Voice/piper1-gpl](https://github.com/OHF-Voice/piper1-gpl), which embeds espeak-ng in the `piper-tts` wheel, and the current `piper-sample-generator` is built on it. Fix: don't install it, and remove `from piper_phonemize import ...` from the install/pre-flight verification imports.

### 2. `ModuleNotFoundError: No module named 'piper_train'` (and `piper_train.vits.models`)
`piper_sample_generator.__main__` imports `piper_train.vits.commons` at load time, even for the ONNX path; its `try/except ImportError` fallback does nothing. The old `.pt` LibriTTS voice also unpickles classes from `piper_train` for real. Fix: stub `piper_train.vits.commons` (the ONNX path never uses it) and use the **ONNX build of the same voice** (`en_US-libritts_r-medium.onnx`, 904 speakers) from `rhasspy/piper-voices`.

### 3. The shim is read from *two* places
`train.py` loads `generate_samples` from the `piper_sample_generator_path` in the YAML config (`/content/piper-sample-generator/generate_samples.py`), not only from `openwakeword/generate_samples.py`. If you patch only one, you keep getting the old `.pt` code path. Patch **both** (patch 00 writes both).

### 4. `ModuleNotFoundError: No module named 'openwakeword'` when `train.py` runs
`pip install -e openwakeword` fails because `speexdsp-ns` (optional noise suppression, only needed at inference) has no Python 3.13 wheel. The notebook cells still import it via `sys.path`, but `train.py --generate_clips` runs in a **subprocess**, which doesn't inherit that. Fix: add a `.pth` file in site-packages pointing at `/content/openwakeword`.

### 5. `_pickle.UnpicklingError: invalid load key, '<'` on negative-clip generation
Words not in the CMU dictionary (like "bhumi") go through DeepPhonemizer. openWakeWord downloads `en_us_cmudict_forward.pt` from `public-asai-dl-models.s3.eu-central-1.amazonaws.com`, which now returns **HTTP 403**, and saves the HTML error page as the model file (hence `'<'`). Fix: delete that file and fetch the same checkpoint from a Hugging Face mirror (`mostafaashahin/Phone-aid`, Space, `models/d_phonemizer/en_us_cmudict_forward.pt`, ~66.7 MB). Verify it starts with `PK` and loads; "bhumi" should phonemize as `B UW M IY`. You can't verify provenance beyond that, so compare against the original release if that matters to you.

### 6. The model fires on a lone "hello" (false positives on part of the phrase)
The first model scored **0.80-1.00 on just "hello"**, as high as the real phrase, because nothing in training taught it that "hello" alone is wrong. `custom_negative_phrases` in the config cell fixes this, but it is easy to get wrong:
- the list is used **as written**, one entry = one spoken clip, so a single `'hello'` is ~1 clip out of ~2000 and changes nothing. Repeat the phrases (`* 40`) so they are a visible share of the negatives;
- clip generation is **skipped if the clip folders already exist**, so after changing the list delete `negative_train`, `negative_test` and the `.npy` feature files (or start a fresh session), otherwise the old negatives are reused.

Measured after retraining with the notebook's default list: lone "hello" 0.13-0.15, lone "bhumi" 0.08, the real phrase 0.41-1.00 (about 1 in 5 attempts from far away or spoken softly still missed at 0.13-0.25). The shipped model is this retrained one.

### Smaller notes
- No GPU: `CUDA: False` → training is on CPU and very slow. Choose the T4 runtime *first*; changing it resets the session.
- `CUDAExecutionProvider is not available` for onnxruntime during clip generation: the voice model runs on CPU. It still finishes; `pip install onnxruntime-gpu` + restart if you want it faster.
- `enable_nested_tensor` warning from `dp/model/model.py`: harmless.
- Newer PyTorch needs `weights_only=False` when loading the DeepPhonemizer checkpoint (the notebook patches this with `sed`).

## Repo contents

- `train_wakeword.ipynb`: working Colab notebook (derived from pafernanr's, MIT; see credits)
- `patches/`: the fixes as standalone cells
- `models/`: trained `hello_bhumi.onnx` (the retrained one with the negative phrases; the earlier `.tflite` was from the first run and was removed. Export a new one from the notebook's last cell if you need TFLite)

## Using the model

[`models/`](models/) has the trained "hello bhumi" model in both formats. For a personal voice assistant (Bhumi) it goes in `~/.bhumi/models/hello_bhumi.onnx`. With openWakeWord directly:

```python
from openwakeword.model import Model
m = Model(wakeword_models=["models/hello_bhumi.onnx"])
scores = m.predict(audio_frame_int16)   # 80 ms frames at 16 kHz
```

Thresholds around 0.4–0.5 are a sensible starting point; tune against your own mic and room. Synthetic-only training generalises imperfectly, so record some real samples of your own voice if you need better recall.

## Credits / references

- [**dscripka/openWakeWord**](https://github.com/dscripka/openWakeWord): the wake-word framework and original training notebook.
- [**pafernanr/openwakeword-colab-2026**](https://github.com/pafernanr/openwakeword-colab-2026) (MIT): the community rebuild of the notebook this started from; itself a fork of [alfiedennen/openwakeword-colab-2026](https://github.com/alfiedennen/openwakeword-colab-2026). Found via the Home Assistant forum thread [Colab notebooks to train your custom openWakeWord or microWakeWord](https://community.home-assistant.io/t/colab-notebooks-to-train-your-custom-openwakeword-or-microwakeword/1026635).
- [**rhasspy/piper-sample-generator**](https://github.com/rhasspy/piper-sample-generator) and [**OHF-Voice/piper1-gpl**](https://github.com/OHF-Voice/piper1-gpl): synthetic speech generation (the `piper-phonemize` deprecation notice is on the old [rhasspy/piper](https://github.com/rhasspy/piper) repo).
- [**as-ideas/DeepPhonemizer**](https://github.com/as-ideas/DeepPhonemizer): grapheme-to-phoneme model for out-of-dictionary words; checkpoint mirrored at [mostafaashahin/Phone-aid](https://huggingface.co/spaces/mostafaashahin/Phone-aid/tree/main/models/d_phonemizer).
- Training data credited by the notebook: [ACAV100M](https://acav100m.github.io/), [MIT environmental impulse responses](https://huggingface.co/datasets/davidscripka/MIT_environmental_impulse_responses), [FMA](https://github.com/mdeff/fma).

Code in this repo: MIT. Upstream projects keep their own licenses.
