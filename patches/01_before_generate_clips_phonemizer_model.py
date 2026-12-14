# Run as a NEW cell before the "build config + generate clips" cell (cell 6).
# Why: the official DeepPhonemizer model URL (public-asai-dl-models S3 bucket) now returns 403,
# and openWakeWord saves that error page as the model file ("invalid load key '<'").
# Out-of-dictionary words (like "bhumi") need this model. Use a Hugging Face mirror instead.
import os, shutil
from huggingface_hub import hf_hub_download

dst_dir = '/content/openwakeword/openwakeword/resources'
dst = f'{dst_dir}/en_us_cmudict_forward.pt'
os.makedirs(dst_dir, exist_ok=True)
if os.path.exists(dst):
    os.remove(dst)   # remove the saved 403 page

p = hf_hub_download(repo_id='mostafaashahin/Phone-aid', repo_type='space',
                    filename='models/d_phonemizer/en_us_cmudict_forward.pt')
shutil.copy(p, dst)

size, head = os.path.getsize(dst), open(dst, 'rb').read(4)
print(f'size: {size/1e6:.1f} MB, first bytes: {head!r}')      # expect ~66.7 MB, b'PK\x03\x04'
assert size > 10_000_000 and head[:1] != b'<', 'not a valid model file'

# Note: don't import `dp` here. deep-phonemizer is installed and patched (torch.load weights_only)
# by the config + generate-clips cell that runs next; that cell verifies the model really loads.
