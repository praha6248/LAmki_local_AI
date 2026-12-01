@echo off
REM Evaluation on the team dataset + DINOv2 classifier training, in Docker. Log: output\docker_eval.log
setlocal
cd /d "%~dp0.."
set LOG=output\docker_eval.log
set "DC=docker compose -f docker-compose.yml -f docker-compose.wsl.yml"
echo ==== START %date% %time% ==== > %LOG%
docker compose build >> %LOG% 2>&1

echo ==== 1. EVALUATION: CLIP zero-shot (dlugie/valid) ==== >> %LOG%
%DC% run --rm evd python tools/evaluate.py --split valid --type-backend clip --save-videos 4 >> %LOG% 2>&1

echo ==== 2. CROPS: EVdet + BDD100K (train) ==== >> %LOG%
%DC% run --rm evd python tools/build_crops.py --src /app/dataset/pojazd/evdet /app/dataset/pojazd/bdd100k --max-per-class 2500 >> %LOG% 2>&1

echo ==== 3. TRAINING: DINOv2 + logistic regression ==== >> %LOG%
%DC% run --rm evd python tools/train_classifier.py --recompute >> %LOG% 2>&1

echo ==== 4. EVALUATION: DINOv2 (dlugie/valid) ==== >> %LOG%
%DC% run --rm evd python tools/evaluate.py --split valid --type-backend dinov2 --save-videos 4 >> %LOG% 2>&1

echo ==== DONE %date% %time% ==== >> %LOG%
echo Done - see %LOG%
pause
