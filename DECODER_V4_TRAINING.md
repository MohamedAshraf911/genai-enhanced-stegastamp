# StegaStamp decoder trained on recompressed images

The inference model is `models/decoder_v4_attack_adapted/saved_model.pb`. It is a TensorFlow SavedModel tracked with Git LFS. Its size is 217,101,928 bytes and its SHA-256 is `4dd42ec8abac7903b030c89aadcd8cf8a3e7aecedd2440f921f6807b23f6341a`. The `.pb` contains the trained parameters as constants. The directory is the path to give `decode_image.py`.

## Load and test the export

From the repository root on Windows, with Python 3.11, Git LFS, and this branch checked out:

```powershell
git lfs pull --include='models/decoder_v4_attack_adapted/saved_model.pb'
py -3.11 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements-windows-lock.txt

$decoder = '.\models\decoder_v4_attack_adapted'
$cover = '.\results\baseline_smoke_1000\000000021167_original.png'
$smoke = Join-Path ([System.IO.Path]::GetTempPath()) ('stega-v4-' + [guid]::NewGuid())
& $py .\encode_image.py $decoder --image $cover --save_dir $smoke --secret Hello --strength 1.0
& $py .\decode_image.py $decoder --image (Join-Path $smoke '000000021167_original_hidden.png')
```

The decoder should print `Hello`. The exported model contains the original encoder and the adapted decoder. For comparative tests, embed at strength `1.0` with the same original encoder and use the same saved image for every decoder. Adaptive embedding strength is a separate experiment.

## How we trained it

1. We started from the community StegaStamp SavedModel from the [ytfrdfiw mirror](https://github.com/ytfrdfiw/StegaStamp/tree/master/saved_models). The [baseline checksums and provenance](reproducibility/decoder_v4/base_model.json) identify the copy used. The original model's training-data provenance is unknown.
2. We used 120 COCO `val2017` covers from the project's 500-image subset. There were 80 training covers, 20 validation covers, and 20 covers withheld from v4 training and selection. The seed was `4162026`. For each cover we embedded three distinct seven-character alphanumeric messages with BCH error correction and strength `1.0`. All versions of one cover stayed in its assigned group. See the [split manifest](reproducibility/decoder_v4/training_split_v3.json) and [experiment settings](configs/decoder_attack_v4.json).
3. We recompressed the already-watermarked PNGs using `VAEWMAttacker` from [WatermarkAttacker at commit `2637dd2`](https://github.com/xuandongzhao/watermarkattacker/tree/2637dd2c3b84a3037dd3940b401090e8bcebe1f6), with CompressAI 1.2.8 and `bmshj2018-factorized`. The attacker resizes to 512 × 512. The decoder reads the recompressed output resized back to 400 × 400 using Pillow bicubic. The pilot tested compression qualities 1, 3, and 5. The chosen quality was 1 because its original-decoder bit accuracy on the training pilot was closest to 95%. See the [quality selection record](reproducibility/decoder_v4/attack_selection.json).
4. At each update, the attack-trained decoder saw one watermarked PNG and its recompressed copy with the same target bits. The clean-only control saw two copies of the clean PNG, using the same initial weights, example order, and training settings. The loss was binary cross-entropy over the 100 target bits, averaged over both images. Adam used a learning rate of `0.00001` and gradient norm clipping at `1.0`. The decoder and its alignment component were trainable. All 32 encoder parameter tensors were checked bit-for-bit before and after training.
5. Both runs used 400 updates and validated every 100 updates, starting with update 0. Selection required at least the original complete-message recovery on clean validation images. Among eligible checkpoints, we ranked by complete recovery on recompressed validation images, then by raw packet-bit accuracy. Both runs selected update 300. The adapted run took 211.65 seconds including validation, using TensorFlow 2.15.1 on the Windows CPU. The recompressed images were generated separately with CUDA PyTorch 2.5.1 on the GTX 1660 Ti. See the [training log](reproducibility/decoder_v4/training.csv) and [validation results](reproducibility/decoder_v4/validation.json).

## Reproduce the pilot

The committed scripts come from the original v4 training revision (`6da1636` in the research checkout). Start from the repository root and reuse the `.venv` setup above. For the separate attacker environment, the tested Windows setup used Python 3.11.18, `uv`, NVIDIA CUDA support, and the Microsoft C++ build tools for the CompressAI wheel.

```powershell
py -3.11 -m venv .venv-attacker
$attackPy = '.\.venv-attacker\Scripts\python.exe'
uv pip install --python $attackPy torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
& $py scripts/cache_compressai_source.py
uv build --wheel --out-dir .cache/wheels --python $py .cache/compressai-source/compressai-1.2.8
uv pip install --python $attackPy .cache/wheels/compressai-1.2.8-cp311-cp311-win_amd64.whl -r requirements-attacker-v4.txt

& $py scripts/fetch_pretrained.py
& $py scripts/fetch_coco_subset.py
New-Item -ItemType Directory -Path experiments -Force | Out-Null
Copy-Item -LiteralPath 'reproducibility/decoder_v4/training_split_v3.json' -Destination 'experiments/training_split_v3.json'
& $py scripts/fetch_watermark_attacker.py
& $py scripts/fetch_vae_weights.py
& $py scripts/prepare_decoder_attack.py
& $py scripts/run_decoder_attack_v4.py
```

The archived split retains the original filenames, groups, and image SHA-256 checksums. Its image-folder path is relative to the repository root. The runner generates pilot recompressions, selects quality, prepares the full training and validation pairs, and runs both training jobs. It freezes the checkpoint choices before generating the withheld recompressions and scoring the models. New inference exports go under `saved_models/`, and the resumable training checkpoints go under `checkpoints/`.

## What the experiment showed

Each condition below contains 60 messages and 5,760 scored packet bits, after excluding the four fixed trailing padding bits per model prediction. Counts are wrong bits before BCH correction.

| Withheld condition | Original | Clean-only training | Attack-trained |
|---|---:|---:|---:|
| Clean watermarked PNG | 9 | 5 | 5 |
| Learned recompression, quality 1 | 54 | 24 | 20 |
| Learned recompression, quality 3 | 24 | 12 | 9 |
| Learned recompression, quality 5 | 17 | 5 | 4 |

Every decoder recovered all 60 complete messages in each condition after correction. Attack training gave a small additional reduction in raw errors over clean-only training. This pilot used one seed, 20 withheld covers, and one learned compressor. See the [full held-out summary](reproducibility/decoder_v4/holdout_summary.json).
