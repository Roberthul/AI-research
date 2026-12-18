# Error-guided sampling pilot

Should a model revisit a badly classified digit more often? A high loss might signal a useful example, or someone might have labeled a 7 as a 2. This pilot checks how the sampler behaves in both settings.

## Run locally

Use Python 3.12 with a native arm64 interpreter on Apple Silicon. From this directory run

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.16.0 torchvision==0.29.2 numpy
python -m unittest -v
python pilot.py --synthetic --steps 3
python pilot.py
```

The last command downloads MNIST into data/. The script uses MPS when available and CPU otherwise. The pilot was checked on Linux CPU. Results may differ across devices.

## Read the output

Each row covers 20 updates of 128 draws with replacement. Compare unique_examples with total_draws to see how often images repeat. corrupted_draws counts every draw of a relabeled image, including repeats. All clean rows should show zero.

* U draws uniformly.
* P mixes 20% uniform probability with 80% proportional to cached cross-entropy plus 0.001.
* C samples as in P and scales each loss by 1/(N pᵢ) before averaging. This corrects the expected raw gradient. Adam can still follow a different trajectory.

Every cached loss starts at 1. Repeated indices keep their maximum current loss. Each policy starts from the same network weights (seed 11) and sampling seed (12). A fixed split (2026) reserves 10,000 of the original training images for later validation. The noisy runs share 5,000 changed labels (seed 13) among 50,000 training images.

## Scope

This is an implementation check. It does not measure learning speed or evaluate the test set. The planned study uses five paired seeds, 1,000 updates per run and validation accuracy every 50 updates. Pilot runs are excluded from that analysis.
