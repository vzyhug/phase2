"""Write notebooks/kaggle_train_v2.ipynb and notebooks/kaggle_eval_v2.ipynb.

The notebooks carry the v2 source code, so Kaggle only needs the dataset file.
Run again after every change to a file in src.v2.config.SOURCE_FILES.
"""
import base64
import sys
import textwrap
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.v2.config import DATA_NAME, SOURCE_FILES, source_sha256  # noqa: E402

SETTINGS = {'train': '''
    # Chỉ cần sửa cell này.
    MODEL = 'M0'          # U4, M0, M1, ..., M7
    SEED = 1234           # 1234, 2345, 3456
    EPOCHS = 1            # đo 1 epoch trước; sau đó đặt tổng số epoch đã chốt, giống nhau cho mọi mô hình
    MICRO_BATCH = 16      # giảm nếu hết bộ nhớ GPU; batch hiệu dụng luôn là 96
    MAX_HOURS = 11.0      # dừng an toàn trước giới hạn phiên của Kaggle
    AMP = False           # nếu bật thì phải bật cho mọi mô hình
    EMA_DECAY = 0.9       # chốt một giá trị (0.9 hoặc 0.999) trên validation, rồi dùng cho mọi mô hình
    ''', 'eval': '''
    # Chỉ cần sửa cell này.
    MODEL = 'M0'          # U4, M0, M1, ..., M7
    SEED = 1234           # 1234, 2345, 3456
    EMA_DECAY = 0.9       # đúng giá trị đã dùng khi train
    BATCH_SIZE = 32       # không ảnh hưởng nhiễu khởi đầu của từng đoạn
    OPEN_TEST = False     # chỉ đổi thành True sau khi đã chốt mô hình cuối cùng
    '''}

SOURCE = '''
    import base64, os, subprocess, sys
    from pathlib import Path

    INPUT = Path(os.environ.get('V2_INPUT', '/kaggle/input'))
    WORK = Path(os.environ.get('V2_WORK', '/kaggle/working'))
    CODE = WORK / 'na_hnf_v2_code'
    FILES = @FILES@
    for name, content in FILES.items():
        path = CODE / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(base64.b64decode(content))

    def run(*arguments):
        """Run run_v2.py and show its output as it appears."""
        process = subprocess.Popen([sys.executable, '-u', 'run_v2.py', *map(str, arguments)], cwd=CODE,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            print(line, end='', flush=True)
        if process.wait():
            raise RuntimeError(f'run_v2.py exited with code {process.returncode}')

    print('source expected: @SHA@')
    '''

CHECK = '''
    # Số tham số, kích thước đầu ra, và chuỗi tương đương lúc khởi tạo.
    run('check')
    '''

FIND_DATA = '''
    # needs-data. Mã SHA-256 của file được kiểm tra ở lệnh phía dưới, trước khi dùng.
    found = sorted(INPUT.rglob('@DATA@'))
    if not found:
        raise FileNotFoundError('Chưa gắn Dataset chứa @DATA@')
    DATA = found[0]
    print(DATA)
    '''

TRAIN = '''
    # needs-data. Tự tìm checkpoint để chạy tiếp, rồi huấn luyện.
    import shutil
    sys.path.insert(0, str(CODE))
    from src.v2.config import run_name
    from src.v2.train import load

    NAME = run_name(MODEL, SEED, EMA_DECAY)
    OUT = WORK / NAME
    OUT.mkdir(parents=True, exist_ok=True)

    def epoch_of(path):
        return load(path)['epoch']

    # Kết quả của phiên trước: gắn output của notebook đó làm Input.
    earlier = sorted(INPUT.rglob(f'{NAME}/last.pth'), key=epoch_of)
    here = OUT / 'last.pth'
    if earlier and (not here.exists() or epoch_of(here) < epoch_of(earlier[-1])):
        for name in ('best.pth', 'last.pth'):
            shutil.copyfile(earlier[-1].with_name(name), OUT / name)
        print('Tiếp tục từ', earlier[-1])

    run('train', '--model', MODEL, '--seed', SEED, '--data', DATA, '--out', OUT, '--epochs', EPOCHS,
        '--micro-batch', MICRO_BATCH, '--max-hours', MAX_HOURS, '--ema-decay', EMA_DECAY,
        '--device', 'cuda', '--resume',
        *(['--amp'] if AMP else []))
    '''

EVALUATE = '''
    # needs-data. Tìm best.pth của đúng mô hình và seed.
    sys.path.insert(0, str(CODE))
    from src.v2.config import run_name
    from src.v2.train import load

    NAME = run_name(MODEL, SEED, EMA_DECAY)
    found = [path for root in (INPUT, WORK) for path in root.rglob(f'{NAME}/best.pth')]
    if not found:
        raise FileNotFoundError(f'Không thấy {NAME}/best.pth; hãy gắn output của notebook train')
    # Nhiều phiên train cùng một cấu hình: lấy checkpoint có validation loss thấp nhất.
    CHECKPOINT = min(found, key=lambda path: load(path)['val_eps_l1_ema'])
    print(CHECKPOINT)
    run('eval', '--checkpoint', CHECKPOINT, '--data', DATA, '--out', WORK / f'{NAME}_eval',
        '--batch-size', BATCH_SIZE, '--device', 'cuda',
        *(['--split', 'test', '--confirm-test'] if OPEN_TEST else []))
    '''

INTRO = {'train': f'''
    # Huấn luyện mô hình giai đoạn 2 trên bộ dữ liệu v2

    1. Bật GPU (T4). Gắn Dataset chứa `{DATA_NAME}`.
    2. Chọn `MODEL` và `SEED` ở cell đầu, rồi Run all.
    3. Khi hết giờ, lưu notebook. Ở phiên sau, gắn output của lần chạy trước làm Input rồi chạy lại với cùng cài đặt: notebook tự tìm `last.pth` và chạy tiếp.

    Kết quả nằm trong `/kaggle/working/<MODEL>_seed<SEED>` (thêm `_ema<EMA_DECAY>` nếu khác 0.9): `best.pth` (trọng số EMA tốt nhất trên validation), `last.pth` (để chạy tiếp), `log.csv`, `run.json`.
    ''', 'eval': f'''
    # Đánh giá mô hình giai đoạn 2 trên bộ dữ liệu v2

    1. Bật GPU (T4). Gắn Dataset chứa `{DATA_NAME}` và output của notebook huấn luyện.
    2. Chọn `MODEL` và `SEED` ở cell đầu, rồi Run all.

    Mặc định chỉ đánh giá trên **validation**. Tập test chỉ mở một lần, sau khi đã chốt mô hình cuối cùng.
    '''}


def notebook(kind: str):
    files = {name: base64.b64encode((ROOT / name).read_bytes()).decode() for name in SOURCE_FILES}
    literal = '{\n' + ''.join(f'    {name!r}:\n        {content!r},\n' for name, content in files.items()) + '}'

    def text(source):
        return textwrap.dedent(source).strip()

    code = [text(SETTINGS[kind]),
            text(SOURCE).replace('@FILES@', literal).replace('@SHA@', source_sha256()),
            text(CHECK),
            text(FIND_DATA).replace('@DATA@', DATA_NAME),
            text(TRAIN if kind == 'train' else EVALUATE)]
    result = nbformat.v4.new_notebook(
        cells=[nbformat.v4.new_markdown_cell(text(INTRO[kind]))] + [nbformat.v4.new_code_cell(c) for c in code],
        metadata={'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                  'accelerator': 'GPU'})
    for i, cell in enumerate(result.cells):
        cell['id'] = f'{kind}-{i}'  # fixed ids, so an unchanged source gives an unchanged file
    nbformat.validate(result)
    return result


if __name__ == '__main__':
    for kind in ('train', 'eval'):
        target = ROOT / 'notebooks' / f'kaggle_{kind}_v2.ipynb'
        nbformat.write(notebook(kind), target)
        print(target, f'{target.stat().st_size / 1024:.0f} KB')
