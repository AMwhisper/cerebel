# transformer_dp

Diffusion Policy with a Transformer denoiser and a modality-agnostic observation interface, for Cerebel.

```
transformer_dp/
  obs_encoder.py     ModalitySpec + tokenizers (lowdim / image / set) -> Z_obs, padding mask
  denoiser.py        encoder (obs self-attn) + decoder (action self-attn, cross-attn to obs)
  noise_scheduler.py cosine DDPM schedule for training, DDIM sampler for inference
  policy.py          TransformerDiffusionPolicy (compute_loss / predict_action), EMA, AdamW groups
  normalizer.py      per-key min-max to [-1, 1], saved in state_dict
  pusht_dataset.py   pusht_cchi_v7_replay.zarr loader with episode-edge padding
train_pusht.py       training loop (warm-up + cosine LR, EMA, grad clip, optional env eval)
tests/test_smoke.py  synthetic tests
```

## Quick start

```bash
conda activate cerebel
pip install torch "zarr<3" numpy
python tests/test_smoke.py
python train_pusht.py --zarr data/pusht/pusht_cchi_v7_replay.zarr --obs image,agent_pos --amp
python train_pusht.py --zarr data/pusht/pusht_cchi_v7_replay.zarr --obs keypoint,agent_pos
# env evaluation: put the diffusion_policy repo on PYTHONPATH and add --eval_every 50
```

## Adding a sensor

```python
specs.append(ModalitySpec("tactile", "lowdim", (16,), n_tokens=4))   # 4 tokens per frame
```
Leave the key out of `obs` (or pass `valid={"tactile": bool_tensor}`) when a robot or sample lacks it.
