"""MAGNET 졸업논문 / 외부논문 결과값 정리 + 그래프 재생성 스크립트.

실행:  python make_results_and_figures.py [all_results.csv 경로]
출력:
  ../results/MAGNET_results.xlsx      표 1~10과 그래프 값(시트별), seed별 원본 값
  ../results/txt/<시트이름>.txt        각 시트를 탭 구분 txt로 저장
  ../figures/<그림>.png / .pdf         논문 그래프 (그림 3~9)
  ../figures/data/<그림>.txt / .xlsx   각 그래프에 쓰인 값

표·그림 번호는 최종 졸업논문(hwp) 기준이다.
seed별 원본 값은 실험 기록 all_results.csv 의 행 번호(0부터)로 가져오며,
행 번호와 설정의 대응은 아래 ROWS 에 적어 두었다(Timestamp 로 확인 가능).
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams.update({'pdf.fonttype': 42, 'font.family': 'DejaVu Sans', 'font.size': 14,
                            'axes.spines.top': False, 'axes.spines.right': False})
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'all_results.csv')
RES = os.path.join(HERE, '..', 'results'); TXT = os.path.join(RES, 'txt')
FIG = os.path.join(HERE, '..', 'figures'); FDATA = os.path.join(FIG, 'data')
for d in (RES, TXT, FIG, FDATA): os.makedirs(d, exist_ok=True)

log = pd.read_csv(CSV)
COLS = ['AP', 'TPR', 'Precision', 'TP', 'FP', 'FN', 'Timestamp']

# ---------------- 실험 기록 행 번호 (seed 0~4 순서) ----------------
ROWS = {
    'LANL/Uni-Auth':       [6, 4, 8, 10, 12],
    'LANL/Uni-Flows':      [20, 21, 22, 23, 24],
    'LANL/Early Fusion':   [7, 5, 9, 11, 13],
    'LANL/H3 (auth-derived control)': [93, 94, 95, 96, 97],
    'LANL/Late Fusion (MAGNET)': [14, 16, 17, 18, 19],
    'OpTC original/Uni-Auth': [65, 66, 67, 68, 69],
    'PicoDomain/Single (Uni-Auth)': [98, 100, 102, 104, 106],
    'PicoDomain/MAGNET':   [99, 101, 103, 105, 107],
}
SINGLE = {  # 한 번만 수행한 실험
    'LANL/H1 flows 30% (seed 0)': 82, 'LANL/H2 test start +500,000s (seed 0)': 84,
    'CERT logon/Single': 86, 'CERT logon/MAGNET': 87,
    'CERT http/Single': 88, 'CERT http/MAGNET': 92,
}

def seeds(key):
    d = log.loc[ROWS[key], COLS].copy(); d.insert(0, 'seed', range(5)); d.insert(0, 'setting', key)
    return d

sheets = {}
# ---------------- seed별 원본 값 ----------------
raw = pd.concat([seeds(k) for k in ROWS], ignore_index=True)
raw = raw.rename(columns={'TPR': 'Recall'})
sheets['원본_seed별결과'] = raw
one = log.loc[list(SINGLE.values()), COLS].copy(); one.insert(0, 'setting', list(SINGLE.keys()))
sheets['원본_단일실행'] = one.rename(columns={'TPR': 'Recall'})

def mean_sd(key, col):
    v = log.loc[ROWS[key], col].astype(float); return v.mean(), v.std(ddof=1)

# ---------------- 표 1 ----------------
sheets['표1_데이터셋통계'] = pd.DataFrame([
    ['LANL', '14일', 15610, '약 2.4억', 627], ['OpTC', '약 8.6일', 814, '약 573만', 21731],
    ['CERT r6.2', '515일', 4480, '약 1.17억', 68919], ['PicoDomain', '3일', 6, 6371, 2591]],
    columns=['데이터셋', '기간', '노드 수', '총 이벤트', '공격 이벤트'])
# ---------------- 표 2 ----------------
sheets['표2_전체결과요약'] = pd.DataFrame([
    ['LANL', 0.0477, 0.1397, 0.2525, 'AP +0.1128 (+80.7%)'],
    ['PicoDomain', 0.3664, 0.4561, 0.4582, 'TP 9.4→18.2 (AP는 무작위 0.545 미만)'],
    ['CERT r6.2 (http)', None, 0.0006, 0.0006, '-'],
    ['OpTC (원본)', None, 0.2950, None, '적용 불가']],
    columns=['데이터셋', 'Euler AP', '단일 모달리티 AP', 'MAGNET AP', '변화'])
# ---------------- 표 3 (LANL) ----------------
rows3 = [['Euler (Uni-Auth)', 0.0477, None, 0.8825, None], ['PIKACHU (Uni-Auth, ARGUS 논문 인용)', 0.0038, None, 0.9590, None]]
base = round(mean_sd('LANL/Uni-Auth', 'AP')[0], 4)   # 논문과 같이 반올림한 평균으로 변화율 계산
for k, name in [('LANL/Uni-Auth', 'Uni-Auth'), ('LANL/Uni-Flows', 'Uni-Flows'), ('LANL/Early Fusion', 'Early Fusion'),
                ('LANL/H3 (auth-derived control)', '인증 파생 특징 대조군 (H3)'), ('LANL/Late Fusion (MAGNET)', 'Late Fusion (MAGNET)')]:
    ap, aps = mean_sd(k, 'AP'); r, rs = mean_sd(k, 'TPR'); rows3.append([name, round(ap, 4), round(aps, 4), round(r, 4), round(rs, 4)])
t3 = pd.DataFrame(rows3, columns=['방법', '평균 AP', 'AP 표준편차', '평균 Recall', 'Recall 표준편차'])
t3['ΔAP (Uni-Auth 대비)'] = (t3['평균 AP'] - base).round(4)
t3['ΔAP (%)'] = ((t3['평균 AP'] / base - 1) * 100).round(1)
sheets['표3_LANL결과'] = t3
# ---------------- 표 4 (H3 seed별) ----------------
m = log.loc[ROWS['LANL/Late Fusion (MAGNET)'], 'AP'].values; h = log.loc[ROWS['LANL/H3 (auth-derived control)'], 'AP'].values
t4 = pd.DataFrame({'seed': list(range(5)) + ['평균'], 'MAGNET (실제 flows)': list(m) + [m.mean().round(4)],
                   'H3 (auth 통계)': list(h) + [h.mean().round(4)]})
t4['차이 (MAGNET-H3)'] = (t4['MAGNET (실제 flows)'] - t4['H3 (auth 통계)']).round(4)
sheets['표4_H3_seed별AP'] = t4
# ---------------- 표 5 (OpTC) ----------------
ap, _ = mean_sd('OpTC original/Uni-Auth', 'AP'); r, _ = mean_sd('OpTC original/Uni-Auth', 'TPR')
sheets['표5_OpTC결과'] = pd.DataFrame([['Uni-Auth', round(ap, 4), round(r, 4), 'seed 0~4'],
                                       ['MAGNET', None, None, '적용 불가 (flows 엣지 커버리지 0.35%)']],
                                      columns=['방법', '평균 AP', '평균 Recall', '비고'])
# ---------------- 표 6 (공격 엣지 구성) ----------------
sheets['표6_공격엣지구성'] = pd.DataFrame([
    ['LANL', 291, '고유 호스트 쌍', 291, 0], ['OpTC (원본)', 1219, '시간창별 엣지', 1168, 51],
    ['OpTC (ecar-bro)', 554, '고유 호스트 쌍', 21, 533]],
    columns=['그래프', '공격 엣지 수', '집계 단위', '훈련에 없던 엣지', '훈련에 있던 엣지'])
# ---------------- 표 7 (CERT) ----------------
t7 = []
for k, (g, mth) in zip(['CERT logon/Single', 'CERT logon/MAGNET', 'CERT http/Single', 'CERT http/MAGNET'],
                       [('logon (user→pc)', '단일 모달리티'), ('logon (user→pc)', 'MAGNET'), ('http (user→domain)', '단일 모달리티'), ('http (user→domain)', 'MAGNET')]):
    rr = log.loc[SINGLE[k]]; t7.append([g, mth, rr['AP'], int(rr['TP']), int(rr['FP'])])
sheets['표7_CERT결과'] = pd.DataFrame(t7, columns=['주 모달리티', '방법', 'AP', 'TP', 'FP'])
# ---------------- 표 8 (PicoDomain) ----------------
euler_pico = [0.3443, 0.3444, 0.4060, 0.3876, 0.3498]   # Euler 실험값 (논문 표 8)
s = log.loc[ROWS['PicoDomain/Single (Uni-Auth)']]; g = log.loc[ROWS['PicoDomain/MAGNET']]
t8 = pd.DataFrame({'seed': list(range(5)), 'Euler AP': euler_pico, '단일 AP': s['AP'].values, 'MAGNET AP': g['AP'].values,
                   'Euler TP': [0]*5, '단일 TP': s['TP'].values, 'MAGNET TP': g['TP'].values,
                   '단일 FP': s['FP'].values, 'MAGNET FP': g['FP'].values})
mean_row = t8.drop(columns='seed').mean().round(4); mean_row['seed'] = '평균'
t8 = pd.concat([t8, mean_row.to_frame().T], ignore_index=True)
t8['단일 경보 수'] = t8['단일 TP'] + t8['단일 FP']; t8['MAGNET 경보 수'] = t8['MAGNET TP'] + t8['MAGNET FP']
sheets['표8_PicoDomain결과'] = t8
sheets['표8_PicoDomain결과_참고'] = pd.DataFrame([['테스트 엣지', 301], ['공격 엣지', 164], ['무작위 기준 AP', round(164/301, 3)]], columns=['항목', '값'])
# ---------------- 표 9 ----------------
t9 = pd.DataFrame([['LANL', 1.0000, 0.9455, 0.8860, 0.9158, '○', 'AP +0.1128'],
                   ['PicoDomain', 0.6000, 0.0000, 0.9452, 0.4726, '○', 'AP 무작위 미만, TP 9.4→18.2'],
                   ['CERT (http)', 0.1702, 0.9995, 0.9903, 0.9949, 'X', 'AP 변화 없음'],
                   ['OpTC (ecar-bro)', 0.0379, 0.0502, 0.8037, 0.4269, 'X', '둘 다 무작위 수준']],
                  columns=['데이터셋', 'AENS', 'J_dist', 'F_dist', 'HS', '탐색적 기준', '결과'])
sheets['표9_AENS_HS'] = t9
# ---------------- 표 10 ----------------
sheets['표10_진단표'] = pd.DataFrame([
    ['① 로그 연결 (D·E)', '가능', '보정 후 가능', '가능', '가능'],
    ['② 비교 대상 (C)', 'NC 77%', 'NC 66% (원본)', 'NC 18%', 'NC 100%'],
    ['③ 공격 신규성 (A)', 'AENS 1.00', 'AENS 0.04 (ecar-bro)', 'AENS 0.17', 'AENS 0.60'],
    ['④ 추가 정보 (B)', 'HS 0.92', 'HS 0.43 (ecar-bro)', 'HS 0.99', 'HS 0.47'],
    ['평가 조건 (F)', '연속', '공백 5.6일', '연속', '연속'],
    ['진단 결과', '비교 가능', '관측 부족', '표현 한계', 'TP로만 해석']],
    columns=['진단 단계', 'LANL', 'OpTC', 'CERT (http)', 'PicoDomain'])

# ================= 그래프 (값 저장 포함) =================
C_AUTH, C_FLOWS, C_EARLY, C_MAGNET = '#8fa9d6', '#86c9aa', '#f0b35e', '#d9534f'
RED, GRAY, C_DARK = '#D9534F', '#B8BEC5', '#333333'
C_DS = {'LANL': '#4A78C4', 'Pico': '#2E9E5B', 'CERT': '#F0A030', 'OpTC': '#8E7CC3'}

def save_fig(fig, name, data):
    fig.savefig(os.path.join(FIG, name + '.pdf'), bbox_inches='tight')
    fig.savefig(os.path.join(FIG, name + '.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    data.to_csv(os.path.join(FDATA, name + '.txt'), sep='\t', index=False)
    data.to_excel(os.path.join(FDATA, name + '.xlsx'), index=False)
    sheets[('그림' + name[3:])[:31]] = data

# 그림 3. LANL 평균 AP
names = ['Uni-Auth', 'Uni-Flows', 'Early Fusion', 'Late Fusion (MAGNET)']
keys = ['LANL/Uni-Auth', 'LANL/Uni-Flows', 'LANL/Early Fusion', 'LANL/Late Fusion (MAGNET)']
mean = [round(mean_sd(k, 'AP')[0], 4) for k in keys]
fig, ax = plt.subplots(figsize=(7.2, 4.6))
ax.bar(range(4), mean, 0.6, color=[C_AUTH, C_FLOWS, C_EARLY, C_MAGNET], zorder=3)
for i, v in enumerate(mean):
    ax.text(i, v + 0.003, f'{v:.3f}', ha='center', fontsize=13.5, fontweight='bold' if i == 3 else 'normal', color=C_MAGNET if i == 3 else '#222')
ax.set_xticks(range(4)); ax.set_xticklabels(['Uni-Auth', 'Uni-Flows', 'Early Fusion', 'Late Fusion\n(MAGNET)'])
ax.set_ylim(0.12, 0.28); ax.set_ylabel('Mean AP'); ax.grid(axis='y', ls='--', alpha=0.4, zorder=0)
save_fig(fig, 'fig3_lanl_mean_ap', pd.DataFrame({'method': names, 'mean_AP': mean}))

# 그림 4. LANL seed별 Recall
ef = log.loc[ROWS['LANL/Early Fusion'], 'TPR'].values; mg = log.loc[ROWS['LANL/Late Fusion (MAGNET)'], 'TPR'].values
fig, ax = plt.subplots(figsize=(7.6, 4.6))
for n, v, c in [('Early Fusion', ef, C_EARLY), ('Late Fusion (MAGNET)', mg, C_MAGNET)]:
    ax.axhspan(v.min(), v.max(), color=c, alpha=0.13, zorder=1)
    ax.plot(range(5), v, '-o', color=c, lw=2.4, ms=9, mec='white', mew=1.3, label=n, zorder=4)
    ax.text(4.25, (v.min() + v.max()) / 2, f'range\n{v.max() - v.min():.3f}', color=c, fontsize=12.5, fontweight='bold', va='center')
ax.annotate(f'seed 1\n{ef[1]:.3f}', xy=(1, ef[1]), xytext=(1.45, 0.36), fontsize=12.5, color=C_DARK, arrowprops=dict(arrowstyle='-|>', color=C_DARK, lw=1.3))
ax.set_xticks(range(5)); ax.set_xticklabels([f'seed {i}' for i in range(5)]); ax.set_xlim(-0.3, 4.9); ax.set_ylim(0, 1.0)
ax.set_ylabel('Recall'); ax.legend(loc='lower left', frameon=False, ncol=2); ax.grid(axis='y', ls='--', alpha=0.4, zorder=0)
save_fig(fig, 'fig4_lanl_seed_recall', pd.DataFrame({'seed': range(5), 'EarlyFusion_recall': ef, 'MAGNET_recall': mg}))

# 그림 5. OpTC 그래프 구성 비교
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.6), gridspec_kw={'width_ratios': [2, 3]})
cov = [0.35, 100]
a.bar([0, 1], cov, 0.6, color=[GRAY, RED])
for x, v in zip([0, 1], cov): a.text(x, v + 3, f'{v:g}%', ha='center', fontweight='bold')
a.set_xticks([0, 1], ['OpTC\noriginal', 'OpTC\necar-bro']); a.set_ylabel('graph edges with matched flows (%)')
a.set_title('(a) flow coverage\n(denominator: all graph edges)', fontsize=11)
lab = ['LANL\n(n=291 pairs)', 'OpTC original\n(n=1,219 window edges)', 'OpTC ecar-bro\n(n=554 pairs)']
new = [100, 95.8, 3.8]; seen = [100 - x for x in new]
b.bar(range(3), new, 0.6, color=RED, label='new in test'); b.bar(range(3), seen, 0.6, bottom=new, color=GRAY, label='seen in training')
for x, n_, s_ in zip(range(3), new, seen):
    if n_ > 20: b.text(x, n_ / 2, f'{n_:g}%', ha='center', va='center', color='white', fontweight='bold')
    if s_ > 20: b.text(x, n_ + s_ / 2, f'{s_:g}%', ha='center', va='center', color='white', fontweight='bold')
b.text(2, 5.8, '3.8%', ha='center', va='bottom', fontsize=10, fontweight='bold', color=RED)
b.set_xticks(range(3), lab, fontsize=10); b.set_ylabel('attack edges (%)')
b.set_title('(b) attack edge novelty\n(denominator: attack edges of each graph)', fontsize=11)
b.legend(loc='upper center', ncol=2, frameon=False, fontsize=10)
for ax in (a, b): ax.set_ylim(0, 125); ax.set_yticks([0, 20, 40, 60, 80, 100])
fig.tight_layout()
save_fig(fig, 'fig5_optc_graph_configs', pd.DataFrame({
    'panel': ['a', 'a', 'b', 'b', 'b'], 'graph': ['OpTC original', 'OpTC ecar-bro', 'LANL', 'OpTC original', 'OpTC ecar-bro'],
    'flow_matched_edges_pct': [0.35, 100, None, None, None], 'attack_new_pct': [None, None, 100, 95.8, 3.8],
    'attack_seen_pct': [None, None, 0, 4.2, 96.2], 'denominator': ['all graph edges', 'all graph edges', '291 unique pairs', '1,219 window edges', '554 unique pairs']}))

# 그림 6. OpTC ecar-bro 공격 엣지의 훈련 등장 횟수
bins = ['1–10', '11–100', '101–1k', '1k–10k', '>10k']; cnt = [23, 172, 161, 129, 48]
fig, ax = plt.subplots(figsize=(7.2, 4.6))
ax.bar(range(5), cnt, 0.6, color=[GRAY, GRAY, C_MAGNET, C_MAGNET, C_MAGNET], zorder=3)
ax.axvline(1.5, color=C_DARK, ls='--', lw=1.3); ax.set_xticks(range(5)); ax.set_xticklabels(bins)
ax.set_xlabel('times seen in training'); ax.set_ylabel('attack edges'); ax.grid(axis='y', ls='--', alpha=0.4, zorder=0)
save_fig(fig, 'fig6_optc_train_freq', pd.DataFrame({'times_seen_in_training': bins, 'attack_edges': cnt}))

# 그림 7. AENS vs AP 절대 차이
d7 = pd.DataFrame({'dataset': ['LANL', 'PicoDomain', 'CERT (http)', 'OpTC (ecar-bro)'], 'AENS': [1.0, 0.60, 0.1702, 0.0379],
                   'AP_diff_MAGNET_minus_single': [0.1128, 0.0021, 0.0, 0.0],
                   'note': ['', 'AP below random 0.545', '', 'both near random (plotted at 0)']})
fig, ax = plt.subplots(figsize=(8.81, 6.855))
ax.axhline(0, color=C_DARK, lw=1.2); ax.axvline(0.5, color=C_DARK, ls='--', lw=1.5)
ax.text(0.51, 0.123, 'exploratory\nthreshold', fontsize=10, va='top', color=C_DARK)
ax.scatter([1.0], [0.1128], s=260, c=C_DS['LANL'], zorder=3); ax.text(0.97, 0.1008, 'LANL\n+0.1128', color=C_DS['LANL'], fontweight='bold', ha='right', va='top')
ax.scatter([0.60], [0.0021], s=230, facecolors='white', edgecolors=C_DS['Pico'], linewidths=2.5, marker='s', zorder=3)
ax.text(0.62, 0.012, 'PicoDomain +0.0021\n(AP below random 0.545)', color=C_DS['Pico'], fontweight='bold', fontsize=11)
ax.scatter([0.1702], [0], s=260, c=C_DS['CERT'], marker='^', zorder=3); ax.text(0.19, -0.016, 'CERT (http)\n0.0000', color=C_DS['CERT'], fontweight='bold', fontsize=11, va='top')
ax.scatter([0.0379], [0], s=230, facecolors='white', edgecolors=C_DS['OpTC'], linewidths=2.5, marker='D', zorder=3)
ax.text(0.02, 0.012, 'OpTC (ecar-bro)\nboth near random', color=C_DS['OpTC'], fontweight='bold', fontsize=11)
ax.set_xlim(-0.03, 1.08); ax.set_ylim(-0.05, 0.13); ax.set_xlabel('AENS'); ax.set_ylabel('AP difference (MAGNET − single)')
ax.yaxis.grid(True, ls='--', color='#ddd'); ax.set_axisbelow(True)
save_fig(fig, 'fig7_aens_vs_dap', d7)

# 그림 8. AENS·HS·NC
d8 = pd.DataFrame({'dataset': ['LANL', 'PicoDomain', 'CERT (http)', 'OpTC*'], 'AENS': [1.0, 0.6, 0.1702, 0.0379],
                   'HS': [0.9158, 0.4726, 0.9949, 0.4269], 'NC': [0.771, 1.0, 0.176, 0.655],
                   'note': ['', '', '', 'AENS·HS: ecar-bro graph, NC: original graph']})
th = {'AENS': 0.5, 'HS': 0.45, 'NC': 0.70}; cols = {'AENS': '#D9534F', 'HS': '#4A78C4', 'NC': '#2E9E5B'}
fig, ax = plt.subplots(figsize=(10.74, 7.225)); x = np.arange(4); w = 0.26
for k_, mtr in enumerate(['AENS', 'HS', 'NC']):
    for xi, v in zip(x + (k_ - 1) * w, d8[mtr]):
        ax.bar(xi, v, w * 0.95, color=cols[mtr] if v >= th[mtr] else 'white', edgecolor=cols[mtr], linewidth=2.2, label=f'{mtr} ({"ABC"[k_]})' if xi == x[0] + (k_ - 1) * w else None)
        ax.plot([xi - w * 0.55, xi + w * 0.55], [th[mtr]] * 2, color='#222', lw=3, label='exploratory threshold' if (k_ == 0 and xi == x[0] - w) else None)
ax.set_xticks(x, d8['dataset']); ax.set_ylim(0, 1.12); ax.yaxis.grid(True, ls='--', color='#ddd'); ax.set_axisbelow(True)
ax.legend(ncol=4, frameon=False, loc='upper center', bbox_to_anchor=(0.5, 1.13), fontsize=11)
fig.text(0.99, 0.01, '* OpTC: AENS·HS from ecar-bro graph, NC from original graph. Hollow bar = below threshold.', ha='right', fontsize=9.5, color='#444')
fig.tight_layout(rect=(0, 0.04, 1, 1))
save_fig(fig, 'fig8_aens_hs_nc', d8)

# 그림 9. HS vs AENS
d9 = pd.DataFrame({'dataset': ['LANL', 'PicoDomain', 'CERT (http)', 'OpTC (ecar-bro)'], 'HS': [0.9158, 0.4726, 0.9949, 0.4269],
                   'AENS': [1.0, 0.6, 0.1702, 0.0379], 'common_edges': [None, None, 307, None]})
fig, ax = plt.subplots(figsize=(8.315, 7.235))
ax.axhline(0.5, color=C_DARK, ls='--', lw=1.5); ax.axvline(0.45, color=C_DARK, ls='--', lw=1.5)
ax.text(0.03, 0.52, 'AENS 0.50 (exploratory)', fontsize=10); ax.text(0.46, 1.06, 'HS 0.45 (exploratory)', fontsize=10)
for (n_, hx, ay), mk, c in zip(d9[['dataset', 'HS', 'AENS']].values, ['o', 's', '^', 'D'], C_DS.values()):
    ax.scatter([hx], [ay], s=260, c=c, marker=mk, edgecolors='white', zorder=3)
ax.text(0.89, 0.93, 'LANL', color=C_DS['LANL'], fontweight='bold', ha='right'); ax.text(0.50, 0.63, 'PicoDomain', color=C_DS['Pico'], fontweight='bold')
ax.text(0.98, 0.24, 'CERT (http)\ncommon edges 307 (0.05%)', color=C_DS['CERT'], fontweight='bold', ha='right', fontsize=11)
ax.text(0.47, 0.07, 'OpTC (ecar-bro)', color=C_DS['OpTC'], fontweight='bold', fontsize=11)
ax.set_xlim(0, 1.05); ax.set_ylim(0, 1.12); ax.set_xlabel('HS'); ax.set_ylabel('AENS')
save_fig(fig, 'fig9_hs_vs_aens', d9)

# ================= 엑셀 / txt 저장 =================
readme = pd.DataFrame([
    ['출처', '실험 기록 all_results.csv (seed별 원본) + 논문 표·그림에 쓰인 값'],
    ['표 번호', '최종 졸업논문(hwp) 기준. 외부논문(ESORICS)의 표·그림 번호와는 다를 수 있음'],
    ['seed별 원본', '원본_seed별결과 시트: setting·seed별 AP, Recall, Precision, TP, FP, FN, Timestamp'],
    ['그래프 값', '그림3~그림9 시트 = figures/data/*.txt·xlsx 와 같은 값'],
    ['재생성', 'code/make_results_and_figures.py 실행 시 이 파일과 그래프가 다시 만들어짐']], columns=['항목', '설명'])
order = ['README'] + [k for k in sheets if k.startswith('표')] + [k for k in sheets if k.startswith('그림')] + [k for k in sheets if k.startswith('원본')]
sheets['README'] = readme
with pd.ExcelWriter(os.path.join(RES, 'MAGNET_results.xlsx'), engine='openpyxl') as xw:
    for k in order:
        sheets[k].to_excel(xw, sheet_name=k[:31], index=False)
        ws = xw.sheets[k[:31]]
        for col in ws.columns:
            ws.column_dimensions[col[0].column_letter].width = min(48, max(10, max(len(str(c.value or '')) for c in col) * 1.3))
for k in order:
    sheets[k].to_csv(os.path.join(TXT, k + '.txt'), sep='\t', index=False)
print('saved:', len(order), 'sheets')
