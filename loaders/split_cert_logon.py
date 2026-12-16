# CERT r6.2 전처리 (logon 기반, 논문 4.3절 시도 1).
# 주 모달리티: logon.csv (user -> pc 인증), 보조 모달리티: http.csv (user -> pc 웹 접근 통계)
# 레이블: 공격자 5명의 모든 logon 이벤트 = 1
#   (insiders.csv 공격 기간으로만 레이블을 붙이면 공격 이벤트가 71개뿐이라 이렇게 바꿨다)
# 훈련/테스트 경계: 가장 이른 공격 시작 1시간 전 (DATE_OF_EVIL, 약 222일)
# 출력: DST_DIR/<ts>.txt       (ts, src, dst, label)
#       DST_DIR/flows/<ts>.txt (ts, src, dst, url_len, is_upload)
#       nmap.pkl, meta.pkl
# 실행: python loaders/split_cert_logon.py
#
# 결과(seed 0): Uni-Auth AP 0.0011, Late Fusion AP 0.0008. 공격 행위(USB, 웹 업로드)가
# logon에 드러나지 않아 이후 http 기반(split_cert.py)으로 바꿨다.
# 이 출력은 현재 loaders/load_cert.py(http 기반)와 보조 특징 형식이 달라 바로 학습에 쓸 수 없다.

import os
import pickle
import pandas as pd
import numpy as np
from tqdm import tqdm

CERT_DIR    = './r6.2/'
ANSWERS_DIR = './answers/'
DST_DIR     = './data/cert_logon/'
DELTA       = 3600   # 1시간 단위 파일

os.makedirs(DST_DIR, exist_ok=True)
os.makedirs(os.path.join(DST_DIR, 'flows'), exist_ok=True)

# 1. 공격자별 공격 기간 (DATE_OF_EVIL 계산용)
print('[Step 1] 공격자 시간 범위 로드...')

ATTACKERS = {'ACM2278', 'CMP2946', 'PLJ1771', 'CDE1846', 'MBG3183'}
attacker_windows = {}

insiders = pd.read_csv(os.path.join(ANSWERS_DIR, 'insiders.csv'))
insiders_r62 = insiders[insiders['dataset'].astype(float) == 6.2]
print(f'  r6.2 공격자 행 수: {len(insiders_r62)}')

for _, row in insiders_r62.iterrows():
    user = str(row['user']).strip()
    try:
        start_ts = int(pd.to_datetime(str(row['start']).strip()).timestamp())
        end_ts   = int(pd.to_datetime(str(row['end']).strip()).timestamp())
        attacker_windows[user] = (start_ts, end_ts)
    except Exception as e:
        # CDE1846은 날짜 형식이 깨져 있어 건너뛴다 (레이블에는 ATTACKERS로 포함)
        print(f'  경고: {user} 날짜 파싱 실패 ({e})')

print(f'  공격 기간 로드: {len(attacker_windows)}명')

# 2. 노드 ID (user 0~, pc는 user 뒤에)
print('\n[Step 2] 노드 ID 매핑...')
df_meta = pd.read_csv(os.path.join(CERT_DIR, 'logon.csv'), usecols=['user', 'pc'])
users = sorted(df_meta['user'].unique())
pcs   = sorted(df_meta['pc'].unique())

user_to_id = {u: i for i, u in enumerate(users)}
pc_to_id   = {p: i + len(users) for i, p in enumerate(pcs)}
nmap       = users + pcs
pickle.dump(nmap, open(os.path.join(DST_DIR, 'nmap.pkl'), 'wb'))
print(f'  user {len(users)}, pc {len(pcs)}, 노드 {len(nmap)}')

# 3. 시작 시각, DATE_OF_EVIL
print('\n[Step 3] 시작 시각, DATE_OF_EVIL...')
df_date = pd.read_csv(os.path.join(CERT_DIR, 'logon.csv'), usecols=['date'])
df_date['ts_dt'] = pd.to_datetime(df_date['date'], format='%m/%d/%Y %H:%M:%S')
start_epoch = int(df_date['ts_dt'].min().timestamp())
end_epoch   = int(df_date['ts_dt'].max().timestamp())

if attacker_windows:
    earliest = min(v[0] for v in attacker_windows.values()) - start_epoch
    DATE_OF_EVIL = max(0, earliest - DELTA)
else:
    DATE_OF_EVIL = int((end_epoch - start_epoch) * 0.7)
print(f'  총 기간 {(end_epoch - start_epoch) // 86400}일, DATE_OF_EVIL {DATE_OF_EVIL}초 ({DATE_OF_EVIL // 86400}일)')


def to_rel_ts(date_col):
    dt = pd.to_datetime(date_col, format='%m/%d/%Y %H:%M:%S')
    return dt.astype('datetime64[ns]').astype('int64') // 10**9 - start_epoch


def write_slices(group_df, cols, files, folder):
    for slice_ts, group in group_df.groupby('slice_ts'):
        slice_ts = int(slice_ts)
        if slice_ts not in files:
            files[slice_ts] = open(os.path.join(folder, f'{slice_ts}.txt'), 'w')
        lines = group[cols[0]].astype(str)
        for c in cols[1:]:
            lines = lines + ',' + group[c].astype(str)
        files[slice_ts].writelines((lines + '\n').tolist())


# 4. logon.csv -> 주 그래프
print('\n[Step 4] logon 슬라이스 생성...')
slice_files = {}
total_events, attack_events = 0, 0

for chunk in tqdm(pd.read_csv(os.path.join(CERT_DIR, 'logon.csv'),
                              usecols=['date', 'user', 'pc'], chunksize=500000),
                  desc='logon'):
    chunk = chunk.copy()
    chunk['ts']     = to_rel_ts(chunk['date'])
    chunk['src_id'] = chunk['user'].map(user_to_id)
    chunk['dst_id'] = chunk['pc'].map(pc_to_id)
    chunk['label']  = chunk['user'].isin(ATTACKERS).astype(int)
    chunk = chunk[chunk['ts'] >= 0]
    chunk['slice_ts'] = (chunk['ts'] // DELTA) * DELTA

    write_slices(chunk, ['ts', 'src_id', 'dst_id', 'label'], slice_files, DST_DIR)
    total_events  += len(chunk)
    attack_events += int(chunk['label'].sum())

for f in slice_files.values():
    f.close()
print(f'  이벤트 {total_events:,}, 공격 이벤트 {attack_events:,}, 파일 {len(slice_files):,}')

# 5. http.csv -> 보조 모달리티 (user -> pc, URL 길이와 업로드 여부)
print('\n[Step 5] http 슬라이스 생성...')
flows_files = {}
http_events = 0

for chunk in tqdm(pd.read_csv(os.path.join(CERT_DIR, 'http.csv'),
                              usecols=['date', 'user', 'pc', 'url', 'activity'], chunksize=500000),
                  desc='http'):
    chunk = chunk.copy()
    chunk['ts']        = to_rel_ts(chunk['date'])
    chunk['src_id']    = chunk['user'].map(user_to_id).fillna(-1).astype(int)
    chunk['dst_id']    = chunk['pc'].map(pc_to_id).fillna(-1).astype(int)
    chunk['url_len']   = chunk['url'].str.len().fillna(0).astype(int)
    chunk['is_upload'] = (chunk['activity'] == 'WWW Upload').astype(int)
    chunk = chunk[(chunk['ts'] >= 0) & (chunk['src_id'] >= 0) & (chunk['dst_id'] >= 0)]
    chunk['slice_ts'] = (chunk['ts'] // DELTA) * DELTA

    write_slices(chunk, ['ts', 'src_id', 'dst_id', 'url_len', 'is_upload'],
                 flows_files, os.path.join(DST_DIR, 'flows'))
    http_events += len(chunk)

for f in flows_files.values():
    f.close()
print(f'  http 이벤트 {http_events:,}, 파일 {len(flows_files):,}')

# 6. 메타 정보
meta = {
    'start_epoch':      start_epoch,
    'end_epoch':        end_epoch,
    'DATE_OF_EVIL':     DATE_OF_EVIL,
    'total_duration':   end_epoch - start_epoch,
    'num_users':        len(users),
    'num_pcs':          len(pcs),
    'num_nodes':        len(nmap),
    'total_events':     total_events,
    'attack_events':    attack_events,
    'attackers':        ATTACKERS,
    'attacker_windows': attacker_windows,
    'DELTA':            DELTA,
}
pickle.dump(meta, open(os.path.join(DST_DIR, 'meta.pkl'), 'wb'))
print(f'\n완료: {DST_DIR}')
