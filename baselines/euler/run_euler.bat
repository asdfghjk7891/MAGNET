@echo off
rem Euler 비교 실험 (LANL, PicoDomain, seed 0~4)
rem 저장소 최상위 폴더에서 실행: baselines\euler\run_euler.bat
cd /d %~dp0..\..

for %%s in (0 1 2 3 4) do (
    python main.py --dataset LANL --encoder_name EULER --delta 1 --lr 0.01 --loss bce --gpu --seed %%s
)
for %%s in (0 1 2 3 4) do (
    python main.py --dataset PICO --encoder_name EULER --delta 1 --lr 0.01 --loss bce --gpu --seed %%s
)
pause
