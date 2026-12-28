# MAGNET

**내부 이동 탐지 벤치마크의 관측 조건 분석 — MAGNET: Late Fusion 기반 멀티모달 그래프 이상 탐지**

인천대학교 정보통신공학과 졸업논문 「내부 이동 탐지 벤치마크의 관측 조건 분석」(이용비, 지도교수 이은규)의 코드입니다.
영문 논문: *Observability in Lateral Movement Detection Benchmarks: Attack Edge Novelty and Network Sensor Coverage*.

MAGNET(Multi-modal Attack-aware Graph NETwork)은 인증 로그와 네트워크 플로우를 서로 다른 그래프 인코더로 처리한 뒤, 노드 임베딩 단계에서 합치는(Late Fusion) 내부 이동(lateral movement) 탐지 모델입니다.
[ARGUS](https://github.com/C0ldstudy/Argus) (Xu et al., IEEE S&P 2024) 코드를 기반으로 구현했습니다.
논문에서는 MAGNET을 측정 도구로 써서 4개 공개 데이터셋(LANL, OpTC, CERT r6.2, PicoDomain)이 무엇을 평가하는지 분석하고, 데이터셋 진단 절차와 후보 지표(AENS, HS, NC)를 제안합니다.

주요 결과:
* LANL: MAGNET의 평균 AP 0.2525는 같은 BCE loss로 학습한 Early Fusion(0.2101)보다 20.2% 높습니다. 다만 Flows Encoder에 플로우 대신 인증 통계를 넣은 용량 맞춤 대조군(H3)도 0.2495여서 차이는 0.0030뿐입니다. 즉 독립된 네트워크 센서가 순수하게 기여했다고는 확인되지 않았습니다.
* OpTC: 원본 그래프는 엣지의 0.35%만 플로우와 대응됩니다. 모든 엣지에 플로우가 있도록 다시 만든 ecar-bro 그래프에서는 공격 엣지의 96.2%(533/554)가 이미 훈련 구간에 있습니다. 센서 커버리지를 맞추는 전처리가 평가되는 공격 자체를 바꿉니다.
* CERT r6.2, PicoDomain: AP 개선이 없습니다. PicoDomain은 선택한 임계값에서 탐지 수(TP)만 늘었습니다.

## Setup

### Python Environment

```
conda create -n magnet python==3.9
conda activate magnet
pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118
pip install torch_scatter torch_sparse torch_cluster torch_spline_conv torch_geometric==2.2.0 --find-links https://data.pyg.org/whl/torch-2.0.1+cu118.html
pip install -r requirements.txt
```

실험 환경: Windows 10, Intel i5-10400F, RAM 32GB, NVIDIA RTX 3060Ti (8GB)

### Dataset

4개 데이터셋을 사용했습니다. 각 데이터셋에서 주 모달리티는 그래프를 만들고, 보조 모달리티는 같은 엣지의 특징으로 붙습니다.

* **LANL** ([link](https://csr.lanl.gov/data/cyber1/)): `auth.txt.gz`, `flows.txt.gz`, `redteam.txt.gz`를 사용합니다. 주 모달리티는 인증 로그(auth), 보조 모달리티는 네트워크 플로우(flows)입니다. ARGUS와 같이 두 데이터가 함께 수집된 14일 구간만 사용합니다.
* **OpTC** ([link](https://github.com/FiveDirections/OpTC-data)): [ARGUS](https://github.com/C0ldstudy/Argus)가 제공하는 OpTC 전처리 데이터(FLOW 오브젝트의 START 이벤트)를 사용합니다. 여기에 eCAR 로그 중 bro와 연계된 부분(`ecar-bro/**/*.ecarbro.json.gz`)과 Zeek(bro) `conn` 로그를 더했습니다. eCAR와 bro 사이의 타임스탬프 오프셋(8,028초) 보정과 IP–hostname 매핑이 전처리에 포함되어 있습니다.
* **CERT r6.2** ([link](https://kilthub.cmu.edu/articles/dataset/Insider_Threat_Test_Dataset/12841247)): `r6.2/http.csv`(주, user→domain), `r6.2/device.csv`(보조, USB 연결/해제), `answers/insiders.csv`(공격자 정보)를 사용합니다. logon 기반 설정을 재현하려면 `r6.2/logon.csv`도 필요합니다.
* **PicoDomain** ([link](https://github.com/iHeartGraph/PicoDomain)): `Zeek_Logs/<날짜>/` 아래의 `kerberos.*.log`, `ntlm.*.log`(주), `conn.*.log`(보조), 그리고 공격 레이블용 `Red Log.xlsx`를 사용합니다. 인증 로그와 conn 로그는 Zeek의 연결 식별자(uid)로 대응시킵니다.

| 데이터셋 | 기간 | 노드 수 | 총 이벤트 | 공격 이벤트 |
|---|---|---:|---:|---:|
| LANL | 14일 | 15,610 | 약 2.4억 | 627 |
| OpTC | 약 8.6일 | 814 | 약 573만 | 21,731 |
| CERT r6.2 | 515일 | 4,480 | 약 1.17억 | 68,919 |
| PicoDomain | 3일 | 6 | 6,371 | 2,591 |

### Preprocessing

원본 데이터 경로는 각 `loaders/split_*.py` 상단에서 바꿉니다. 결과는 `./data/` 아래에 저장됩니다.

```
python loaders/split_lanl.py          # LANL
python loaders/split_optc_bro.py      # OpTC (ecar-bro + bro conn)
python loaders/split_cert.py          # CERT r6.2 (http + device)
python loaders/split_cert_logon.py    # CERT r6.2 (logon + http)
python loaders/split_picodomain.py    # PicoDomain
```

## System Structure

![MAGNET structure](figures/magnet_structure.png)

1. 1시간 단위 인증 그래프 G<sub>t</sub>의 각 엣지에 인증 특징(3차원, 계정 종류별 횟수)과 플로우 특징(7차원, 플로우 수와 지속시간·패킷 수·바이트 수의 평균·표준편차)을 붙입니다.
2. **Auth Encoder**와 **Flows Encoder**는 같은 구조(GCN 3층 + NNConv 1층)를 가지며, 파라미터는 따로 학습합니다. 둘 다 같은 그래프를 처리하고, 마지막 NNConv 층에 각자의 엣지 특징만 넣어 노드 임베딩 z<sub>auth</sub>, z<sub>flows</sub>를 만듭니다.
3. 두 임베딩을 이어 붙여 z<sub>fused</sub> = tanh(W<sub>f</sub>[z<sub>auth</sub> ‖ z<sub>flows</sub>] + b<sub>f</sub>)로 합칩니다.
4. GRU가 이전 스냅샷의 은닉 상태를 받아 시간 정보를 반영합니다.
5. 엣지 양 끝 노드 임베딩의 내적으로 존재 확률 p<sub>e</sub>를 구하고, r<sub>e</sub> = 1 − p<sub>e</sub>를 이상 점수로 씁니다.

ARGUS(Early Fusion)는 두 특징을 10차원 벡터 하나로 이어 붙여 인코더 하나에 넣습니다. 그래서 플로우가 없는 엣지에서는 7차원이 0이 되어 인증 정보의 해석까지 달라집니다. MAGNET에서는 이 0이 Flows Encoder에만 들어가므로 z<sub>auth</sub>는 플로우 유무와 관계없이 같습니다.

## Experiments

모든 실험은 학습률 0.01, patience 3, BCE loss, seed 0~4로 진행했습니다. ARGUS의 기본값인 AP loss는 GPU 메모리를 많이 써서 BCE loss를 사용했습니다. 결과는 `Exps/all_results.csv`에 누적 저장됩니다.

```
python main.py --dataset LANL --delta 1 --lr 0.01 --loss bce --gpu --seed 0 --flows --fusion late
```

* `--dataset`: `LANL`, `OPTC`, `CERT`, `PICO`
* `--fusion`: `late` (MAGNET), `early` (ARGUS), `uniflows` (플로우만). `--flows`를 빼면 Uni-Auth(인증만)
* `--encoder_name EULER`: 비교 모델 Euler (`baselines/euler/`)
* OpTC는 `--bro`를 추가하고, CERT의 `--delta`는 일 단위입니다.
* LANL 견고성 검증: `--coverage 0.3` (H1), `--gap 500000` (H2), `--auth_stats` (H3)

### Summary

![Summary](figures/table_summary.png)

데이터셋별 결과 요약 (seed 0~4 평균). 단일 모달리티는 주 모달리티만 사용한 결과입니다. OpTC는 플로우가 원본 그래프 엣지의 0.35%에만 대응되어, CERT는 http 기반 그래프 기준이라 MAGNET을 의미 있게 적용할 수 없었습니다.

### LANL

![LANL](figures/table_lanl.png)

LANL 결과 (seed 0~4 평균). ΔAP는 Uni-Auth 대비 변화율입니다. PIKACHU는 ARGUS 논문이 같은 구간에서 보고한 값을 인용했습니다.

### PicoDomain

![PicoDomain](figures/table_picodomain.png)

PicoDomain 결과 (seed 0~4). 평균 AP는 단일 모달리티와 비슷하지만, 탐지한 공격 엣지 수(TP)는 약 2배(+94%)입니다. Euler는 모든 seed에서 공격 엣지를 탐지하지 못했습니다.

## Dataset Diagnosis (AENS · HS · NC)

전처리(`loaders/split_*.py`)를 마친 뒤 아래 스크립트로 진단 지표를 계산합니다. 공격 라벨만 있으면 되고 모델 학습은 필요 없습니다.

```
python analysis/diagnose.py --dataset all      # LANL, OPTC(ecar-bro), CERT(http), PICO
```

| 지표 | 정의 | 탐색적 기준 |
|---|---|---|
| AENS | 테스트 공격 엣지(고유 src–dst 쌍) 중 훈련 구간에 없던 비율 | ≥ 0.50 |
| HS | 0.5·J<sub>dist</sub> + 0.5·F<sub>dist</sub> (J<sub>dist</sub> = 1 − 두 모달리티 엣지 집합의 Jaccard, F<sub>dist</sub> = 1 − 공통 엣지에서 시간 평균 특징의 \|Pearson 상관\|) | ≥ 0.45 |
| NC | 주 그래프 노드 중 보조 모달리티에도 나타나는 노드 비율 | ≥ 0.70 |

기준값은 4개 사례를 설명하도록 정한 값이라 새 데이터셋에서의 예측력은 검증되지 않았습니다.
F<sub>dist</sub>는 모달리티마다 특징 차원이 달라, 인증 이벤트 수(엣지별 시간 평균)와 보조 모달리티의 각 수치 열 사이 \|상관\|의 평균으로 계산합니다(`--fdist max`로 최댓값 사용 가능).
`diagnose.py`는 LANL의 전체 기록 기준 신규 비율(86.3%)과 OpTC 공격 엣지의 훈련 구간 등장 횟수 분포(논문 그림 6)도 함께 출력합니다.

데이터셋별 개별 스크립트도 있습니다: `analysis/lanl_aens.py`, `analysis/optc_aens.py`(원본·ecar-bro), `analysis/lanl_coverage.py`, `analysis/optc_node_coverage.py`, `analysis/cert_node_coverage.py`.

논문 보고값:

| 데이터셋 | AENS | J<sub>dist</sub> | F<sub>dist</sub> | HS | NC |
|---|---:|---:|---:|---:|---:|
| LANL | 1.0000 | 0.9455 | 0.8860 | 0.9158 | 0.771 |
| PicoDomain | 0.6000 | 0.0000 | 0.9452 | 0.4726 | 1.000 |
| CERT (http) | 0.1702 | 0.9995 | 0.9903 | 0.9949 | 0.176 |
| OpTC | 0.0379 (ecar-bro) | 0.0502 | 0.8037 | 0.4269 (ecar-bro) | 0.655 (원본) |

LANL AENS는 실험 당시 결과(고유 쌍 291/291, 전체 기록 기준 251/291)와 같은 방식으로 계산합니다.
HS의 F<sub>dist</sub>는 재현되지 않았습니다. PicoDomain을 다시 계산하면(스냅샷당 인증 수와 플로우당 평균 바이트의 상관) F<sub>dist</sub> 0.3171, HS 0.1586으로 논문 값(0.9452, 0.4726)과 다릅니다.

## Paper Results (표·그림 재현)

`paper/` 폴더에 논문의 표와 그래프 값, 생성 스크립트가 있습니다.

```
cd paper/code
python make_results_and_figures.py            # all_results.csv(실험 기록)에서 표 1~10과 그림 3~9를 다시 만듦
```

* `paper/code/all_results.csv`: `main.py`가 누적 저장한 실험 기록(seed별 AP, Recall, TP, FP 등)
* `paper/results/MAGNET_results.xlsx`, `paper/results/txt/`: 표 1~10, 그래프 값, seed별 원본 값
* `paper/figures/`: 그림 3~9 (png, pdf)와 각 그래프의 값(`figures/data/`)

## Changes from ARGUS

- `main.py`: `--flows` 동작 수정(`store_false` → `store_true`). `--seed`, `--data_path`, `--fusion`, `--bro`, H1~H3 옵션 추가. CERT, PicoDomain 데이터셋 추가. `--encoder_name EULER` 추가
- `models/argus.py`: Late Fusion(LANL, OpTC, PicoDomain), Uni-Flows, OpTC Early Fusion, CERT 모델 추가
- `classification.py`: 결과 자동 저장, fusion/seed별 체크포인트
- `loaders/`: OpTC ecar-bro, CERT(http 기반, logon 기반), PicoDomain 전처리와 로더 추가. LANL H1/H3 설정 추가
- `baselines/euler/`: 비교 모델 Euler (2층 GCN + DropEdge 0.8)
- `analysis/`: 데이터셋 진단 지표(AENS, HS, NC) 계산
- `paper/`: 논문 표·그림 값과 생성 스크립트

## Acknowledgments

[ARGUS](https://github.com/C0ldstudy/Argus), [Euler](https://github.com/iHeartGraph/Euler), [LibAUC](https://github.com/Optimization-AI/LibAUC) 코드를 참고했습니다.

## References

- J. Xu, X. Shu, and Z. Li, "Understanding and Bridging the Gap Between Unsupervised Network Representation Learning and Security Analytics," IEEE S&P 2024.
- I. J. King and H. H. Huang, "Euler: Detecting Network Lateral Movement via Scalable Temporal Link Prediction," NDSS 2022.
- R. Paudel and H. H. Huang, "Pikachu: Temporal Walk Based Dynamic Graph Embedding for Network Anomaly Detection," IEEE/IFIP NOMS 2022.
- A. D. Kent, "Comprehensive, Multi-Source Cyber-Security Events," Los Alamos National Laboratory, 2015.
- DARPA, Operationally Transparent Cyber (OpTC) Data Release, 2020.
- J. Glasser and B. Lindauer, "Bridging the Gap: A Pragmatic Approach to Generating Insider Threat Data," IEEE S&P Workshops, 2013.
- C. Laprade, B. Bowman, and H. H. Huang, "PicoDomain: A Compact High-Fidelity Cybersecurity Dataset," arXiv:2008.09192, 2020.
