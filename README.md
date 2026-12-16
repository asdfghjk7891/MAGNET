# MAGNET

**MAGNET: Late Fusion 기반 멀티모달 그래프 이상 탐지**

MAGNET(Multi-modal Attack-aware Graph NETwork)은 인증 로그와 네트워크 플로우를 서로 다른 그래프 인코더로 처리한 뒤, 노드 임베딩 단계에서 합치는(Late Fusion) 내부 이동(lateral movement) 탐지 모델입니다.
[ARGUS](https://github.com/C0ldstudy/Argus) (Xu et al., IEEE S&P 2024) 코드를 기반으로 구현했습니다.
LANL 데이터셋에서 MAGNET의 평균 AP는 ARGUS의 Early Fusion보다 20.2% 높았습니다. 인증 로그만 쓰는 Euler보다는 약 5.3배, PIKACHU보다는 약 66배 높았습니다.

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

## Changes from ARGUS

- `main.py`: `--flows` 동작 수정(`store_false` → `store_true`). `--seed`, `--data_path`, `--fusion`, `--bro`, H1~H3 옵션 추가. CERT, PicoDomain 데이터셋 추가. `--encoder_name EULER` 추가
- `models/argus.py`: Late Fusion(LANL, OpTC, PicoDomain), Uni-Flows, OpTC Early Fusion, CERT 모델 추가
- `classification.py`: 결과 자동 저장, fusion/seed별 체크포인트
- `loaders/`: OpTC ecar-bro, CERT(http 기반, logon 기반), PicoDomain 전처리와 로더 추가. LANL H1/H3 설정 추가
- `baselines/euler/`: 비교 모델 Euler (2층 GCN + DropEdge 0.8)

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
