"""Build portable Kaggle ablation evaluation from the exact training sources."""
import ast, base64, json
from pathlib import Path
import nbformat as nbf
ROOT=Path(__file__).resolve().parents[1]
files={f'U{i}':f'kaggle_train_u{i}_qtdb_mixed_3600_100ep.ipynb' for i in range(4)}
files['U4']='kaggle_train_qtdb_bw_em_ma.ipynb'
payload={}
for label,name in files.items():
    doc=nbf.read(ROOT/'notebooks'/name,as_version=4)
    for cell in doc.cells:
        if cell.cell_type!='code' or 'EMBEDDED_SOURCE_B64 =' not in cell.source: continue
        for node in ast.parse(cell.source).body:
            if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='EMBEDDED_SOURCE_B64' for t in node.targets):
                payload[label]=json.loads(ast.literal_eval(node.value.args[0])) if isinstance(node.value,ast.Call) else ast.literal_eval(node.value)
    assert label in payload,label
cells=[]
def md(s): cells.append(nbf.v4.new_markdown_cell(s))
def code(s): cells.append(nbf.v4.new_code_cell(s.strip()))
md('''# Ablation U0–U4 — QTDB 3600 điểm (Kaggle)
Đánh giá **checkpoint đã huấn luyện**, không train lại. Cả năm mô hình dùng cùng 5012 đoạn test, EMA, DDIM 50 bước, eta=0, một lần lấy mẫu và seed 2024. Mỗi đoạn dài 3600 điểm tại 360 Hz.

## Chuẩn bị chính xác
1. Kaggle → Create Dataset → tải **6 file** bên dưới vào cùng dataset (có thể chia thành nhiều dataset).
2. Mở notebook → **Add Input → Your Datasets** → thêm dataset vừa tạo.
3. Settings → Accelerator → **GPU T4/P100** (một GPU là đủ), rồi **Run All**. Không cần Drive, mã nguồn repo hay Internet.

| File phải tải lên Kaggle Dataset | Vai trò |
|---|---|
| common_qtdb_mixed_bwem_ma_3600_ntype1.npz | Bộ dữ liệu chung, file NPZ đầy đủ |
| best_u0_qtdb_mixed_3600_100ep.pth | U0 |
| best_u1_qtdb_mixed_3600_100ep.pth | U1 |
| best_u2_qtdb_mixed_3600_100ep.pth | U2 |
| best_u3_qtdb_mixed_3600_100ep.pth | U3, hiện nằm ở U3-3600/checkpoints trên máy |
| best_u4_qtdb_mixed_3600_100ep.pth | U4 hoàn chỉnh |

**Không tải checkpoint 512 điểm, Git LFS pointer hoặc các phần NPZ chưa ghép.** Chỉ mở checkpoint do bạn tin cậy; torch.load cần metadata đầy đủ của checkpoint nghiên cứu.

## Thiết kế đối chiếu
| Model | Khối đặc trưng | Điều kiện mức nhiễu | Attention |
|---|---|---|---|
| U0 | Conv1D thường | Cộng | Không |
| U1 | HNF | Cộng | Không |
| U2 | Conv1D thường | FiLM | Không |
| U3 | HNF | FiLM | Không |
| U4 | HNF | FiLM | Có |

U0 là U-Net dự đoán Gaussian trong conditional diffusion, không phải mô hình hồi quy ECG trực tiếp. Các contrast U0→U1, U0→U2, U1→U3, U2→U3 và U3→U4 tách đóng góp HNF, FiLM và attention theo điều kiện còn lại.

**Giới hạn:** một checkpoint tốt nhất mỗi biến thể chưa đo được độ biến thiên giữa các lần train. U4 có cấu hình mục tiêu 400 epoch, U0–U3 là 100; best epoch không chứng minh tổng số epoch hoàn tất. Đối chiếu checkpoint hiện có cần nêu rõ điểm này, không gọi là bằng chứng kiểm soát hoàn toàn ngân sách train.''')
code('''from pathlib import Path
import os, sys, json, hashlib, base64, importlib, gc, platform, shutil
import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm
from IPython.display import display

INPUT_ROOT = Path('/kaggle/input')
WORK_ROOT = Path('/kaggle/working/ablation_u0_u4_3600')
# Nếu cần: điền đường dẫn đầy đủ cho bất kỳ tên nào; mặc định tự tìm trong /kaggle/input.
PATH_OVERRIDES = {}
DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
BATCH_SIZE = 4
INFERENCE_SEED = 2024
MAX_SAMPLES = None  # None = toàn bộ 5012; đặt 4 chỉ để smoke test, KHÔNG đưa kết quả đó vào paper.
ALLOW_CPU_SMOKE = False
BOOTSTRAPS = 2000
WORK_ROOT.mkdir(parents=True, exist_ok=True)
if DEVICE.type != 'cuda' and not (ALLOW_CPU_SMOKE and MAX_SAMPLES is not None and MAX_SAMPLES <= 4):
    raise RuntimeError('Hãy bật GPU trong Kaggle Settings. CPU chỉ dành cho smoke test tối đa 4 đoạn.')
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.use_deterministic_algorithms(True, warn_only=True)
print('Device:', DEVICE, '| torch:', torch.__version__, '| batch:', BATCH_SIZE)
''')
code('EMBEDDED_SOURCES = '+repr(payload))
code('''FILENAMES = {
'U0':'best_u0_qtdb_mixed_3600_100ep.pth',
'U1':'best_u1_qtdb_mixed_3600_100ep.pth',
'U2':'best_u2_qtdb_mixed_3600_100ep.pth',
'U3':'best_u3_qtdb_mixed_3600_100ep.pth',
'U4':'best_u4_qtdb_mixed_3600_100ep.pth'}
DATA_NAME='common_qtdb_mixed_bwem_ma_3600_ntype1.npz'

def locate(name):
    if name in PATH_OVERRIDES:
        path=Path(PATH_OVERRIDES[name])
        if not path.is_file(): raise FileNotFoundError(path)
        return path
    paths=list(INPUT_ROOT.rglob(name))
    if len(paths)!=1:
        raise RuntimeError(f'{name}: tìm thấy {len(paths)} file. Thêm đúng Kaggle Dataset hoặc điền PATH_OVERRIDES.')
    return paths[0]

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def digest_array(value):
    a=np.ascontiguousarray(value); h=hashlib.sha256()
    h.update(str(a.shape).encode()); h.update(str(a.dtype).encode()); h.update(a.view(np.uint8))
    return h.hexdigest()

def shared_config(config):
    c=json.loads(json.dumps(config))
    c['train'].pop('epochs',None)
    for key in ('name','architecture_id','attention','feature_block','conditioning'):
        c['experiment'].pop(key,None)
    return c

DATA_PATH=locate(DATA_NAME)
DATA_SHA=sha(DATA_PATH)
checkpoints={}; paths={}; audit=[]
for label,name in FILENAMES.items():
    path=locate(name); paths[label]=path
    ck=torch.load(path,map_location='cpu',weights_only=False)
    assert ck['config']['experiment']['input_length']==3600, (label,'Not 3600')
    assert ck['config']['experiment']['sampling_rate']==360
    assert ck.get('architecture_id',label)==label
    assert 'ema_model_state_dict' in ck, (label,'Missing EMA')
    assert ck['data_fingerprints']['bundle_file']==DATA_SHA, (label,'Wrong dataset')
    for name64,blob in EMBEDDED_SOURCES[label].items():
        assert hashlib.sha256(base64.b64decode(blob)).hexdigest()==ck['source_hashes'][name64],(label,name64)
    if checkpoints:
        ref=checkpoints['U0']
        assert ck['data_fingerprints']==ref['data_fingerprints'], 'Different train/test fingerprints'
        assert shared_config(ck['config'])==shared_config(ref['config']), 'Different shared training settings'
    checkpoints[label]=ck
    audit.append(dict(model=label,checkpoint_sha256=sha(path),parameters=ck['parameter_count'],
                      best_epoch=int(ck['epoch'])+1,target_epochs=ck['config']['train']['epochs']))
audit_df=pd.DataFrame(audit)
audit_df.to_csv(WORK_ROOT/'checkpoint_audit.csv',index=False)
display(audit_df.drop(columns='checkpoint_sha256'))
print('Checkpoint/source/data checks passed. Target epochs are configured budgets, not proof of completed training.')
''')
md('''## Dữ liệu và định nghĩa thước đo
SSD, RMSE, MAD và PRD càng thấp càng tốt; cosine, SNR đầu ra và ΔSNR càng cao càng tốt. MAD là **sai lệch tuyệt đối lớn nhất**, PRD dùng năng lượng ECG tham chiếu đã trừ trung bình. Tính từng đoạn, sau đó báo cáo **mean ± sample SD (ddof=1)**; không gộp tất cả điểm thành một tín hiệu. SNR đầu vào được tính lại từ cặp clean/noisy, ΔSNR = SNR_out − SNR_in.

Bốn khoảng q: [0.2,0.6), [0.6,1.0), [1.0,1.5), [1.5,2.0]. Giữ nguyên thứ tự đoạn cho mọi mô hình. Chuẩn hóa max-absolute của **noisy**, dùng cùng hệ số cho đầu vào và đầu ra; trả về thang đo gốc trước khi tính metric.''')
code('''with np.load(DATA_PATH,allow_pickle=True) as bundle:
    clean=np.asarray(bundle['clean_test'],dtype=np.float32)
    noisy=np.asarray(bundle['noisy_test'],dtype=np.float32)
    q=np.asarray(bundle['q_test']).reshape(-1)
    records=np.asarray(bundle['record_id_test']).astype(str).reshape(-1)
    sample_ids=np.asarray(bundle['sample_id_test']).astype(str).reshape(-1)
assert clean.shape==noisy.shape==(5012,1,3600),clean.shape
assert len(set(records))==14
for key,value in [('clean_test',clean),('noisy_test',noisy)]:
    assert digest_array(value)==checkpoints['U0']['data_fingerprints'][key],key
assert len(set(sample_ids))==5012
assert np.isfinite(clean).all() and np.isfinite(noisy).all()
assert np.isfinite(q).all() and ((q>=.2)&(q<=2)).all()
BINS=['0.2-0.6','0.6-1.0','1.0-1.5','1.5-2.0']
noise_bin=pd.cut(q,[.2,.6,1,1.5,2],right=False,labels=BINS).astype(object)
noise_bin[q==2]=BINS[-1]
counts=[int(np.sum(noise_bin==b)) for b in BINS]
assert counts==[1077,1172,1381,1382],counts
if MAX_SAMPLES is not None:
    clean,noisy,q,records,sample_ids,noise_bin=[a[:MAX_SAMPLES] for a in (clean,noisy,q,records,sample_ids,noise_bin)]
    print('SMOKE TEST ONLY:',len(clean),'segments. Not publication results.')
display(pd.DataFrame({'q interval':BINS,'N full test':counts}))
METRICS=['SSD','RMSE','MAD','PRD','Cosine','SNR_out','Delta_SNR']
HIGHER={'Cosine','SNR_out','Delta_SNR'}

def metrics(x,y,p):
    x,y,p=[np.asarray(a,dtype=np.float64).reshape(len(a),-1) for a in (x,y,p)]
    ssd=np.sum((p-x)**2,axis=1); energy=np.sum(x*x,axis=1)
    centered=np.sum((x-x.mean(axis=1,keepdims=True))**2,axis=1)
    pe=np.sum(p*p,axis=1); ne=np.sum((y-x)**2,axis=1)
    if np.any(np.minimum.reduce([energy,centered,pe,ne,ssd])<=0):
        raise ValueError('Zero-energy/perfect segment: handle explicitly; do not silently change definitions.')
    snrin=10*np.log10(energy/ne); snrout=10*np.log10(energy/ssd)
    return pd.DataFrame(dict(SSD=ssd,RMSE=np.sqrt(ssd/x.shape[1]),MAD=np.max(np.abs(p-x),axis=1),
        PRD=100*np.sqrt(ssd/centered),Cosine=np.sum(x*p,axis=1)/np.sqrt(energy*pe),
        SNR_in=snrin,SNR_out=snrout,Delta_SNR=snrout-snrin))
''')
md('''## Chạy suy luận thật U0–U4
Notebook dùng đúng mã kiến trúc được nhúng trong từng notebook huấn luyện, kiểm SHA với checkpoint, rồi strict-load EMA. Không thay đổi mã nguồn dự án.

Mỗi mô hình reset seed sau khi khởi tạo mạng, dùng cùng batch và DDIM gốc. Kết quả từng batch được lưu ngay trong **/kaggle/working/ablation_u0_u4_3600/cache/** kèm trạng thái RNG, giúp chạy lại cell trong cùng phiên mà không mất phần đã hoàn thành. Muốn tiếp tục ở phiên mới, tải thư mục output phiên trước, thêm thành Kaggle Dataset rồi chép cache về WORK_ROOT trước khi chạy cell này. Chỉ tiếp tục trên cùng cấu hình phần mềm/GPU; nếu khác notebook sẽ yêu cầu cache mới. Không đổi batch giữa chừng; nếu OOM, đổi BATCH_SIZE và WORK_ROOT rồi chạy lại cả năm.''')
code('''def build_model(label):
    source_root=WORK_ROOT/'embedded_sources'/label
    for name,blob in EMBEDDED_SOURCES[label].items():
        dest=source_root/name; dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(base64.b64decode(blob))
    for name in list(sys.modules):
        if name=='src' or name.startswith('src.'): del sys.modules[name]
    sys.path.insert(0,str(source_root))
    importlib.invalidate_caches()
    try:
        from src.models.unet_1d import UNet1D
        from src.models.main_model import DDPM
        net=UNet1D(in_channels=2,base_channels=80,emb_dim=128,out_channels=1)
        model=DDPM(net,checkpoints[label]['config'],DEVICE)
        model.load_state_dict(checkpoints[label]['ema_model_state_dict'],strict=True)
        model=model.to(DEVICE).eval()
    finally:
        sys.path.remove(str(source_root))
    assert sum(p.numel() for p in model.model.parameters())==checkpoints[label]['parameter_count']
    return model

def infer(label):
    model=build_model(label)
    torch.manual_seed(INFERENCE_SEED)
    if DEVICE.type=='cuda': torch.cuda.manual_seed_all(INFERENCE_SEED)
    folder=WORK_ROOT/'cache'/label; folder.mkdir(parents=True,exist_ok=True)
    contract=dict(model=label,checkpoint=audit_df.set_index('model').loc[label,'checkpoint_sha256'],
        dataset=DATA_SHA,n=len(clean),batch=BATCH_SIZE,seed=INFERENCE_SEED,steps=50,eta=0.,shots=1,
        weights='ema',dtype='float32',torch=str(torch.__version__),numpy=np.__version__,
        cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),device=str(DEVICE),
        gpu=torch.cuda.get_device_name(DEVICE) if DEVICE.type=='cuda' else platform.processor())
    receipt=folder/'contract.json'
    if receipt.exists():
        assert json.loads(receipt.read_text())==contract,'Cache contract changed: use a new WORK_ROOT'
    else:
        assert not list(folder.glob('batch_*.npz')),'Cache missing its contract'
        receipt.write_text(json.dumps(contract,indent=2))
    all_predictions=[]
    for start in tqdm(range(0,len(clean),BATCH_SIZE),desc=label):
        end=min(start+BATCH_SIZE,len(clean)); chunk=folder/f'batch_{start:05d}.npz'
        if chunk.exists():
            with np.load(chunk,allow_pickle=False) as saved:
                pred=saved['prediction']; assert pred.shape==(end-start,1,3600)
                assert np.array_equal(saved['sample_id'],sample_ids[start:end])
                torch.set_rng_state(torch.from_numpy(saved['cpu_rng'].copy()))
                if DEVICE.type=='cuda': torch.cuda.set_rng_state(torch.from_numpy(saved['gpu_rng'].copy()),DEVICE)
        else:
            scale=np.max(np.abs(noisy[start:end]),axis=(1,2),keepdims=True)
            assert (scale>0).all()
            batch=torch.from_numpy(np.ascontiguousarray(noisy[start:end]/scale)).to(DEVICE)
            with torch.inference_mode():
                pred=model.denoising(batch,use_ddim=True,ddim_steps=50,ddim_eta=0.,num_shots=1).cpu().numpy()*scale
            assert np.isfinite(pred).all()
            temp=chunk.with_suffix('.tmp')
            with open(temp,'wb') as stream:
                np.savez_compressed(stream,prediction=pred,sample_id=sample_ids[start:end],
                    cpu_rng=torch.get_rng_state().numpy(),
                    gpu_rng=torch.cuda.get_rng_state(DEVICE).cpu().numpy() if DEVICE.type=='cuda' else np.empty(0,dtype=np.uint8))
            os.replace(temp,chunk)
        all_predictions.append(pred)
    prediction=np.concatenate(all_predictions)
    table=metrics(clean,noisy,prediction)
    table.insert(0,'model',label); table['sample_id']=sample_ids; table['record_id']=records
    table['q']=q; table['noise_interval']=noise_bin
    np.savez_compressed(WORK_ROOT/f'{label}_predictions.npz',prediction=prediction,sample_id=sample_ids,
                        data_sha256=DATA_SHA,checkpoint_sha256=contract['checkpoint'])
    del model; gc.collect()
    if DEVICE.type=='cuda': torch.cuda.empty_cache()
    return table

frames=[]
for label in FILENAMES:
    frame=infer(label)
    frame.to_csv(WORK_ROOT/f'{label}_per_segment.csv.gz',index=False,compression='gzip')
    frames.append(frame)
per_segment=pd.concat(frames,ignore_index=True)
per_segment.to_csv(WORK_ROOT/'per_segment_metrics.csv.gz',index=False,compression='gzip')
''')
md('''## Kết quả: tổng thể và từng mức nhiễu
Các bảng phía dưới chỉ xuất hiện sau khi suy luận thành công. N là số đoạn, không phải số bệnh nhân/record. Không chọn riêng các đoạn đẹp để kết luận.''')
code('''overall=per_segment.groupby('model',sort=False)[METRICS].agg(['mean','std','count'])
by_noise=per_segment.groupby(['model','noise_interval'],observed=True,sort=False)[METRICS].agg(['mean','std','count'])
by_record=per_segment.groupby(['model','record_id'],sort=False)[METRICS].agg(['mean','std','count'])
overall.to_csv(WORK_ROOT/'summary_overall.csv')
by_noise.to_csv(WORK_ROOT/'summary_by_noise.csv')
by_record.to_csv(WORK_ROOT/'summary_by_record.csv')
def formatted(summary):
    return pd.DataFrame({m:summary[(m,'mean')].map(lambda v:f'{v:.4f}')+' ± '+summary[(m,'std')].map(lambda v:f'{v:.4f}') for m in METRICS})
display(formatted(overall))
for metric in METRICS:
    view=by_noise[(metric,'mean')].unstack('noise_interval').reindex(columns=BINS)
    sd=by_noise[(metric,'std')].unstack('noise_interval').reindex(columns=BINS)
    pretty=view.map(lambda v:f'{v:.4f}')+' ± '+sd.map(lambda v:f'{v:.4f}')
    pretty.to_csv(WORK_ROOT/f'table_{metric}_by_noise.csv')
    print(metric,'(higher better)' if metric in HIGHER else '(lower better)')
    display(pretty)
''')
md('''## Đóng góp thành phần: đối chiếu ghép cặp
Hiệu số dương luôn có nghĩa mô hình sau tốt hơn. Khoảng tin cậy bootstrap 95% lấy mẫu lại **14 record** (giữ các đoạn cùng record đi chung), không coi 5012 đoạn là các đối tượng độc lập. Đây là độ bất định theo record của checkpoint hiện có, không phải độ bất định giữa nhiều lần huấn luyện. CI chưa hiệu chỉnh nhiều phép so sánh; không tự động diễn giải là bằng chứng ý nghĩa thống kê.''')
code('''CONTRASTS=[('U0','U1','HNF | additive'),('U0','U2','FiLM | plain'),
           ('U1','U3','FiLM | HNF'),('U2','U3','HNF | FiLM'),('U3','U4','attention | HNF+FiLM')]
rng=np.random.default_rng(1234); effect_rows=[]
for before,after,component in CONTRASTS:
    a=per_segment[per_segment.model==before].set_index('sample_id')
    b=per_segment[per_segment.model==after].set_index('sample_id').reindex(a.index)
    assert np.array_equal(a.record_id.values,b.record_id.values)
    for metric in METRICS:
        improvement=(b[metric]-a[metric]) if metric in HIGHER else (a[metric]-b[metric])
        grouped=pd.DataFrame({'gain':improvement.values,'record':a.record_id.values}).groupby('record').gain.agg(['sum','count'])
        draw=rng.integers(0,len(grouped),size=(BOOTSTRAPS,len(grouped)))
        boots=grouped['sum'].values[draw].sum(axis=1)/grouped['count'].values[draw].sum(axis=1)
        lo,hi=np.quantile(boots,[.025,.975])
        effect_rows.append(dict(before=before,after=after,component=component,metric=metric,
            mean_improvement=improvement.mean(),ci95_low=lo,ci95_high=hi,records=len(grouped)))
effects=pd.DataFrame(effect_rows)
effects.to_csv(WORK_ROOT/'paired_component_effects.csv',index=False)
display(effects.round(5))
''')
md('''## Lưu và tải kết quả
Các CSV là kết quả số thực từ suy luận; notebook không điền sẵn số liệu giả. Dùng summary_overall cho bảng ablation chính, paired_component_effects để phân tích thành phần, các table_*_by_noise cho bảng theo q. Không thay bảng đối sánh phương pháp khác bằng U0–U3: ablation là thí nghiệm riêng.

Nếu CI cắt 0, dữ liệu hiện có chưa chỉ ra chiều cải thiện rõ ở mức bootstrap theo record. Nếu một thành phần làm xấu metric, báo cáo đúng; không mặc định U4 phải thắng tất cả. Smoke test chỉ kiểm tra đường chạy, không dùng kết luận thực nghiệm.''')
code('''run_info=dict(protocol='QTDB mixed BW+EM+MA, 3600 points at 360 Hz',
    n_segments=len(clean),n_records=len(set(records)),full_benchmark=MAX_SAMPLES is None,
    data_sha256=DATA_SHA,seed=INFERENCE_SEED,ddim_steps=50,eta=0,shots=1,batch=BATCH_SIZE,
    weights='EMA',torch=str(torch.__version__),device=str(DEVICE),
    caveat='Configured U4 target epochs=400 vs U0-U3=100; total completed epochs not established from best checkpoints.')
(WORK_ROOT/'run_info.json').write_text(json.dumps(run_info,indent=2))
# ZIP báo cáo nhẹ; dự đoán và cache có thể tải riêng trong Kaggle Output.
report_dir=WORK_ROOT/'reports'; report_dir.mkdir(exist_ok=True)
for p in list(WORK_ROOT.glob('*.csv'))+[WORK_ROOT/'run_info.json']:
    shutil.copy2(p,report_dir/p.name)
archive=shutil.make_archive(str(WORK_ROOT/'ablation_reports'),'zip',report_dir)
from IPython.display import FileLink
display(FileLink(archive))
print('All outputs:',WORK_ROOT)
''')
nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.11'},'kaggle':{'accelerator':'gpu','isInternetEnabled':False}})
nbf.validate(nb)
for i,c in enumerate(nb.cells):
    if c.cell_type=='code': compile(c.source,f'cell_{i}','exec')
out=ROOT/'notebooks/kaggle_evaluate_ablation_u0_u4_3600.ipynb'
nbf.write(nb,out)
print(out,len(nb.cells),'cells')
