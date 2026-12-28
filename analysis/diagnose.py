# 데이터셋 진단 지표 AENS, HS(J_dist, F_dist), NC 계산 (논문 6장, 진단 요건 A~C).
#
#   AENS   = |훈련에 없던 공격 엣지| / |공격 엣지|          (고유 (src, dst) 쌍, 자기 루프 제외)
#   J_dist = 1 - |E_auth ∩ E_flows| / |E_auth ∪ E_flows|
#   F_dist = 1 - |corr(f_auth(e), f_flows(e))|,  e ∈ E_auth ∩ E_flows   (Pearson, 엣지별 시간 평균 특징)
#   HS     = 0.5 * J_dist + 0.5 * F_dist
#   NC     = |V_auth ∩ V_flows| / |V_auth|
#   탐색적 기준: AENS >= 0.50, HS >= 0.45, NC >= 0.70  (4개 사례에서 정한 값, 다른 데이터셋에서 검증되지 않음)
#
# 입력: loaders/split_*.py 결과 (<ts>.txt = 주 모달리티, flows/<ts>.txt = 보조 모달리티)
# 실행: python analysis/diagnose.py --dataset LANL      (LANL, OPTC, CERT, PICO, all)
#
# F_dist 계산 방식 (특징 차원이 모달리티마다 달라 스칼라로 줄여서 비교함):
#   f_auth(e)  : 엣지 e가 나타난 스냅샷마다 센 인증(주 모달리티) 이벤트 수의 시간 평균
#   f_flows(e) : 보조 모달리티의 각 수치 열(지속시간, 패킷 수, 바이트 수 등)의 엣지별 시간 평균
#   F_dist     : 1 - mean_k |corr(f_auth, f_flows[k])|  (k = 보조 모달리티의 수치 열)
#   --fdist max 를 주면 mean 대신 max_k 를 씀.
import argparse
import glob
import os
import pickle
from collections import defaultdict

import numpy as np

# 데이터셋별 설정. 시간은 전처리 결과의 상대 시간(초)
#   label  : 주 모달리티 파일의 라벨 열 (-1 = 마지막 열)
#   fcols  : 보조 모달리티 파일의 수치 특징 열
#   delta  : 스냅샷 길이(초)
CONFIGS = {
    'LANL': dict(dir='./data/lanl/', label=-1, fcols=[6, 7, 8],          # duration, pkt, byte
                 tr_end=150885, te_start=150885, te_end=1270000, delta=3600),
    'OPTC': dict(dir='./data/optc_bro/', label=3, fcols=[3, 4, 5, 6, 7, 8],  # dur, ob, rb, op, rp, dp
                 tr_end=560000, te_start=560000, te_end=10 ** 9, delta=3600),
    'CERT': dict(dir='./data/cert/', label=3, fcols=[3, 4],             # is_connect, is_disconnect
                 tr_end=None, te_start=None, te_end=10 ** 12, delta=86400),  # meta.pkl 값 사용
    'PICO': dict(dir='./data/picodomain/', label=3, fcols=[3, 4, 5, 6, 7],   # dur, ob, rb, op, rp
                 tr_end=57600, te_start=65280, te_end=10 ** 9, delta=3600),  # 훈련 16시간, 테스트 18.1시간~
}
THRESH = dict(AENS=0.50, HS=0.45, NC=0.70)


def ts_files(folder):
    fs = [f for f in glob.glob(os.path.join(folder, '*.txt')) if os.path.basename(f)[:-4].isdigit()]
    return sorted(fs, key=lambda p: int(os.path.basename(p)[:-4]))


def rows(folder):
    for p in ts_files(folder):
        with open(p, encoding='utf-8', errors='replace') as f:
            for line in f:
                t = line.strip().split(',')
                if len(t) < 3:
                    continue
                try:
                    yield int(float(t[0])), int(t[1]), int(t[2]), t
                except ValueError:
                    continue


def load_cert_times(cfg):
    meta = os.path.join(cfg['dir'], 'meta.pkl')
    if cfg['tr_end'] is None:
        if not os.path.exists(meta):
            raise SystemExit('CERT: data/cert/meta.pkl 이 없습니다. split_cert.py 를 먼저 실행하세요.')
        m = pickle.load(open(meta, 'rb'))
        cfg['tr_end'] = cfg['te_start'] = int(m['DATE_OF_EVIL'])
        cfg['te_end'] = int(m.get('total_duration', cfg['te_end']))


def pearson_abs(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2 or x.std() == 0 or y.std() == 0:
        return float('nan')
    return abs(float(np.corrcoef(x, y)[0, 1]))


def diagnose(name, fdist_mode='mean', full_history=False):
    cfg = dict(CONFIGS[name])
    if name == 'CERT':
        load_cert_times(cfg)
    lab, delta = cfg['label'], cfg['delta']

    # 주 모달리티: 훈련 엣지, 공격 엣지, 엣지별 스냅샷 이벤트 수
    train, attack, nodes_a = set(), set(), set()
    first_attack_ts = {}
    benign_first_ts = {}            # 전체 기간에서 정상 이벤트가 처음 나온 시각 (full_history 용)
    a_tot, a_ns, a_last = defaultdict(int), defaultdict(int), {}   # 이벤트 수, 등장 스냅샷 수, 마지막 스냅샷
    for ts, s, d, t in rows(cfg['dir']):
        if s == d or ts >= cfg['te_end']:
            continue
        e = (s, d)
        nodes_a.update(e)
        a_tot[e] += 1
        sn = ts // delta
        if a_last.get(e) != sn:      # 파일은 시간 순이므로 스냅샷 변경만 세면 됨
            a_ns[e] += 1
            a_last[e] = sn
        try:
            y = int(float(t[lab]))
        except (ValueError, IndexError):
            y = 0
        if ts < cfg['tr_end']:
            train.add(e)
        if y == 1 and ts >= cfg['te_start']:
            attack.add(e)
            first_attack_ts[e] = min(ts, first_attack_ts.get(e, ts))
        elif y == 0 and full_history:
            benign_first_ts[e] = min(ts, benign_first_ts.get(e, ts))
    E_a = set(a_tot)
    del a_last

    # 보조 모달리티: 엣지별 특징 합과 스냅샷 수
    f_sum = defaultdict(lambda: np.zeros(len(cfg['fcols'])))
    f_ns, f_last = defaultdict(int), {}
    nodes_f = set()
    for ts, s, d, t in rows(os.path.join(cfg['dir'], 'flows')):
        if ts >= cfg['te_end']:
            continue
        nodes_f.update((s, d))
        if s == d:
            continue
        try:
            v = np.array([float(t[c]) for c in cfg['fcols']])
        except (ValueError, IndexError):
            continue
        f_sum[(s, d)] += v
        sn = ts // delta
        if f_last.get((s, d)) != sn:
            f_ns[(s, d)] += 1
            f_last[(s, d)] = sn
    E_f = set(f_sum)

    # AENS
    novel = attack - train
    aens = len(novel) / max(len(attack), 1)

    # HS
    common = E_a & E_f
    j_dist = 1 - len(common) / max(len(E_a | E_f), 1)
    common = sorted(common)
    fa = [a_tot[e] / a_ns[e] for e in common]
    ff = np.array([f_sum[e] / f_ns[e] for e in common]) if common else np.zeros((0, len(cfg['fcols'])))
    cors = [pearson_abs(fa, ff[:, k]) for k in range(ff.shape[1])] if len(common) else []
    cors = [c for c in cors if not np.isnan(c)]
    if cors:
        f_dist = 1 - (max(cors) if fdist_mode == 'max' else float(np.mean(cors)))
    else:
        f_dist = float('nan')
    hs = 0.5 * j_dist + 0.5 * f_dist

    # NC
    nc = len(nodes_a & nodes_f) / max(len(nodes_a), 1)

    print(f'===== {name} =====')
    print(f'  주 모달리티 엣지 {len(E_a):,} / 보조 모달리티 엣지 {len(E_f):,} / 공통 엣지 {len(common):,}'
          f' ({len(common) / max(len(E_a), 1):.2%} of primary)')
    print(f'  훈련 엣지 {len(train):,} / 공격 엣지 {len(attack):,} / 훈련에 없던 공격 엣지 {len(novel):,}')
    print(f'  AENS   = {aens:.4f}   (기준 {THRESH["AENS"]})')
    print(f'  J_dist = {j_dist:.4f}')
    print(f'  F_dist = {f_dist:.4f}   (|corr| per flow column: {", ".join(f"{c:.3f}" for c in cors)})')
    print(f'  HS     = {hs:.4f}   (기준 {THRESH["HS"]})')
    print(f'  NC     = {nc:.4f}   ({len(nodes_a & nodes_f):,} / {len(nodes_a):,}, 기준 {THRESH["NC"]})')
    ok = aens >= THRESH['AENS'] and hs >= THRESH['HS'] and nc >= THRESH['NC']
    print(f'  탐색적 기준 충족: {"O" if ok else "X"}')

    if full_history:
        # 공격 직전까지 전체 기록(테스트 구간의 정상 인증 포함)에 없던 공격 엣지 비율
        never = sum(1 for e in attack if benign_first_ts.get(e, 10 ** 18) >= first_attack_ts[e])
        print(f'  공격 직전까지 정상 인증이 없던 공격 엣지: {never:,} / {len(attack):,} = {never / max(len(attack), 1):.4f}')

    if name == 'OPTC':
        # 훈련에 이미 있던 공격 엣지의 훈련 구간 등장 횟수 분포 (논문 그림 6)
        tr_cnt = defaultdict(int)
        for ts, s, d, t in rows(cfg['dir']):
            if ts < cfg['tr_end'] and (s, d) in attack:
                tr_cnt[(s, d)] += 1
        seen = [tr_cnt[e] for e in attack & train]
        bins = [(1, 10), (11, 100), (101, 1000), (1001, 10000), (10001, 10 ** 18)]
        labels = ['1-10', '11-100', '101-1k', '1k-10k', '>10k']
        print('  훈련에 있던 공격 엣지의 훈련 구간 등장 횟수:')
        for (lo, hi), lb in zip(bins, labels):
            print(f'    {lb:>7}: {sum(lo <= c <= hi for c in seen)}')
    print()
    return dict(AENS=aens, J_dist=j_dist, F_dist=f_dist, HS=hs, NC=nc)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='all', type=str.upper, choices=['LANL', 'OPTC', 'CERT', 'PICO', 'ALL'])
    ap.add_argument('--fdist', default='mean', choices=['mean', 'max'], help='F_dist 에서 보조 특징 열별 |corr| 를 줄이는 방법')
    args = ap.parse_args()
    names = list(CONFIGS) if args.dataset == 'ALL' else [args.dataset]
    for n in names:
        if not os.path.isdir(CONFIGS[n]['dir']):
            print(f'[{n}] {CONFIGS[n]["dir"]} 없음 - 건너뜀\n')
            continue
        diagnose(n, args.fdist, full_history=(n == 'LANL'))
