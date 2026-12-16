# 비교 모델: Euler

[Euler](https://github.com/iHeartGraph/Euler) (I. J. King and H. H. Huang, NDSS 2022)를 MAGNET과 같은 조건에서 비교하기 위한 구현이다.

- 인코더: 2층 GCN + DropEdge(0.8, 학습 때만), `euler.py`
- 인증 그래프만 사용한다. `--flows`를 주면 무시한다.
- 데이터 로더, 훈련/테스트 구간, GRU, 내적 디코더, BCE loss, 컷오프 결정, 평가 지표는 MAGNET과 같다.
- 지원 데이터셋: LANL, PicoDomain

## 실행

저장소 최상위 폴더에서 실행한다.

```
python main.py --dataset LANL --encoder_name EULER --delta 1 --lr 0.01 --loss bce --gpu --seed 0
python main.py --dataset PICO --encoder_name EULER --delta 1 --lr 0.01 --loss bce --gpu --seed 0
```

seed 0~4 전체 실행: `baselines\euler\run_euler.bat`

결과는 `Exps/all_results.csv`에 Fusion 열이 `euler`로 기록된다.

## 결과 (seed 0~4 평균)

| 데이터셋 | 방법 | AP | Recall |
|---|---|:---:|:---:|
| LANL | Euler | 0.0477 | 0.8825 |
| LANL | MAGNET | 0.2525 | 0.8287 |
| PicoDomain | Euler | 0.3664 | — |
| PicoDomain | MAGNET | 0.4582 | — |

PicoDomain에서 Euler는 TP 0이다.
