```bash
uv run python -c "import sys; print(sys.version)"
```

### prepare data
```bash
uv run python scripts/clip_named_npz_to_10s.py \
  --input-dir bfm/data/data/npz \
  --output-dir bfm/data/named_roban_lafan_10s

uv run python scripts/inspect_named_npz.py /home/zhangqiqi/Downloads/BFM-Zeros-manager-based/bfm/data/named_roban_lafan_10s/aiming1_subject1_0000.npz --preview
```


### generate usd
```bash
#generate usd
ACCEPT_EULA=Y uv run python scripts/generate_robot_usd.py \
  --source mjcf \
  --asset-path bfm/data/robots/roban_s22/xml/biped_s17.xml \
  --usd-dir bfm/data/robots/roban_s22 \
  --usd-file-name biped_s17.usd \
  --force \
  --clean-existing


ACCEPT_EULA=Y uv run python scripts/generate_robot_usd.py \
  --source urdf \
  --asset-path bfm/data/robots/roban_s22/urdf/biped_s17.urdf \
  --usd-dir bfm/data/robots/roban_s22 \
  --usd-file-name biped_s17.usd \
  --force \
  --clean-existing

#check dop and cody pos
ACCEPT_EULA=Y uv run python scripts/inspect_usd_robot_structure.py \
  bfm/data/robots/roban_s22/biped_s17.usd \
  --fix-extra-articulation-roots \
  --keep-articulation-root /biped_s17/base_link

#play motion
ACCEPT_EULA=Y uv run python scripts/play_manager_motion.py \
  --robot-config roban/roban_21dof \
  --motion-file bfm/data/named_roban_lafan_10s \
  --motion-id 0 \
  --device cuda:0 \
  --steps 500 \
  --no-headless \
  --real-time

ACCEPT_EULA=Y uv run python scripts/play_manager_motion.py \
  --robot-config roban/roban_21dof \
  --motion-file bfm/data/named_roban_lafan_10s \
  --motion-id 0 \
  --device cuda:0 \
  --steps 5

#check body and actuator cfg
ACCEPT_EULA=Y CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/check_roban_motion_env_alignment.py \
  --robot-config roban/roban_21dof \
  --motion-file bfm/data/named_roban_lafan_10s \
  --motion-id 0 \
  --frame-id 0 \
  --device cuda:0 \
  --check-env \
  --print-actuators
```




### train roban bfm
```bash
CUDA_VISIBLE_DEVICES=3 ACCEPT_EULA=Y .venv/bin/python -m bfm.train_roban_manager_standalone \
  --settings.device cuda:0 \
  --settings.agent-device cuda \
  --settings.buffer-device cuda \
  --settings.work-dir results/bfmzero-roban-manager-somalafan1 \
  --settings.motion-file bfm/data/named_roban_lafan_10s \
  --settings.wandb-name bfmzero-roban-manager-slim-dr-physgpu3 \
  --settings.wandb-group bfmzero-roban-manager-slim-dr \
  --settings.use-wandb \
  --settings.enable-domain-randomization
```


### tracking inference
```bash
LOGURU_LEVEL=WARNING CUDA_VISIBLE_DEVICES=0 ACCEPT_EULA=Y .venv/bin/python -m bfm.tracking_inference_manager \
  --model-folder results/bfmzero-roban-manager-somalafan1 \
  --robot-config roban/roban_21dof \
  --motion-list 0 \
  --steps 500 \
  --device cuda:0 \
  --no-headless \
  --show-reference-keypoints \
  --base-ang-vel-obs-scale 0.25
```


mujoco inference
```bash
LOGURU_LEVEL=WARNING CUDA_VISIBLE_DEVICES=0 ACCEPT_EULA=Y .venv/bin/python -m bfm.tracking_inference_mujoco \
  --model-folder results/bfmzero-roban-manager-somalafan1 \
  --robot-config roban/roban_21dof \
  --data-path bfm/data/named_roban_lafan_10s \
  --motion-list 0 \
  --steps 500 \
  --device cuda:0 \
  --base-ang-vel-obs-scale 0.25 \
  --policy-runtime torch \
  --print-rollout-steps 3 \
  --no-headless
```