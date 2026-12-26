# Kiến trúc đề xuất: NA-HNF U-Net

*NA-HNF = Noise-Aware Adaptive HNF. Cập nhật: 26/12/2026.*

> **Trạng thái: đã có mã nguồn và dữ liệu v2, chưa huấn luyện, chưa có kết quả thực nghiệm.** Code: `src/models/na_hnf.py`, `src/v2/`, `run_v2.py`. Số tham số đếm trên code thật; GFLOPs là ước tính. Các mã C01, C02… trỏ tới `claimed.md`. Tài liệu liên quan mới được tra cứu nhanh, chưa phải tổng quan có hệ thống, nên chưa đủ cơ sở để khẳng định tính mới.

## 1. Tóm tắt

Mô hình hiện tại (U4) trộn các kernel của HNF theo cùng một cách ở mọi thời điểm và mọi mức nhiễu. Kiến trúc mới gộp hai đề xuất:

1. **Adaptive kernel cho HNF:** chọn giữa bốn kernel sẵn có của HNF theo từng thời điểm $t$ và mức diffusion $s$.
2. **Nhánh CNN 1D riêng cho $y$:** ước lượng đặc trưng nhiễu $z$ từ ECG có nhiễu $y$, rồi đưa $z$ vào cổng và FiLM.

Nguyên tắc gộp: nhánh $y$ **chỉ điều khiển khối HNF và FiLM**. Đặc trưng của nó không được cộng hay nối trực tiếp vào U-Net.

Trong tên đề tài (*U-Net mã hóa kép đa tỉ lệ thích ứng*), "mã hóa kép" là encoder của U-Net cùng Noise Encoder (đề xuất 2), "đa tỉ lệ thích ứng" là khối NA-HNF (đề xuất 1).

![Toàn cảnh NA-HNF U-Net](output/new_architecture/na_hnf_fig1_overview.png)

## 2. Mô hình hiện tại và động cơ

### 2.1. U4

Conditional DDPM khử nhiễu ECG 1 đạo trình, đoạn 3600 điểm ở 360 Hz. U-Net 1D nhận $[x_s, y]$ và dự đoán nhiễu Gaussian $\hat\epsilon$.

| Thành phần | Thiết kế hiện tại |
|---|---|
| Kênh / độ dài theo tầng | 80 / 160 / 320 / 640 và 3600 / 1800 / 900 / 450 |
| HNF | 4 nhánh Conv1D kernel 3, 5, 9, 15 → concat → Conv1×1 → InstanceNorm nửa số kênh → ReLU → cộng residual |
| Điều kiện diffusion | $s=\sqrt{\bar\alpha}$ → embedding 128 chiều → FiLM, chỉ ở encoder |
| Bottleneck | Self-attention 4 head. Đầu ra **thay thế** đặc trưng: không có residual, chuẩn hóa hay mã hóa vị trí (C23) |

Code: `src/models/unet_1d.py`, `src/models/blocks/`, `src/protocol3600.py`.

### 2.2. Kết quả sơ bộ làm động cơ

Nguồn: bảng ablation trong `main-final.tex`, 5012 đoạn test.

| Biến thể | PRD (%) ↓ | So với U4 |
|---|---:|---|
| U4 đầy đủ | 27,51 | |
| U4 bỏ HNF | 36,12 | kém hơn 8,60 điểm |
| U3 (bỏ attention) | 28,32 | kém hơn 0,81 điểm |
| U4 bỏ STFT loss | 27,07 | tốt hơn 0,44 điểm |

- HNF là thành phần có ảnh hưởng lớn nhất, nên đây là chỗ đáng cải tiến nhất.
- STFT loss không cho lợi ích nhất quán, nên kiến trúc mới bỏ nó.
- Khi đã có HNF, FiLM **chưa cho thấy lợi ích rõ**: khoảng tin cậy 95% của cả 7 metric ở phép so sánh U1→U3 đều chứa 0 (`ablation_reports/paired_component_effects.csv`).

Đây là **kết quả sơ bộ để định hướng**, đo trên bundle cũ, không đặt chung bảng với kết quả trên dữ liệu v2 (C07, C17). Bundle cũ có tín hiệu tham chiếu bị làm mượt và nhiễu chủ yếu gồm EM và MA (C01, C03).

Hạn chế của các số này: paper ghi rõ là chưa xác nhận được các biến thể đã train cùng số epoch (cấu hình 100 epoch, riêng U4 là 400), và mỗi biến thể chỉ có một seed.

## 3. Đề xuất 1: adaptive kernel cho HNF

**Vấn đề**
- Bốn nhánh được trộn bằng một Conv1×1 cố định, giống nhau ở mọi thời điểm và mọi mức nhiễu.
- Kernel 15 chỉ phủ khoảng 42 ms ở tầng đầu. Thiết kế này không thêm kernel dài hơn; ngữ cảnh dài dựa vào các tầng sâu, self-attention và $z_l$.

**Hướng làm:** sinh trọng số cho từng kernel tại từng vị trí, theo đặc trưng $h$ và mức diffusion $s$. Không dùng global pooling như Selective Kernel gốc, vì global pooling cho cả đoạn ECG chung một bộ trọng số, trong khi nhiễu thay đổi theo thời gian.

**Nghiên cứu liên quan**

| Công trình | Liên hệ với đề xuất |
|---|---|
| Selective Kernel Networks (CVPR 2019) | Chọn kernel bằng attention, dùng global pooling |
| Dynamic Convolution (arXiv 1912.03458) | Trộn nhiều kernel theo đầu vào |
| ODConv (arXiv 2209.07947) | Attention trên nhiều chiều của kernel |
| FlexConv (arXiv 2110.08059) | Học kích thước kernel |
| FG-DPUNet (doi 10.3389/frsip.2026.1945432) | **Gần nhất về ECG:** gate theo thời gian cho 2 nhánh kernel 7 và 21; kernel tĩnh, không phải diffusion |
| Dual-Diffusion (arXiv 2305.12170) | Dynamic convolution có điều kiện timestep trong diffusion, trên ảnh viễn thám |

Vì FG-DPUNet đã gate theo thời gian cho ECG, riêng ý "chọn kernel theo thời gian" khó coi là điểm mới. Phần khác biệt cần chứng minh là gate phụ thuộc đồng thời vào mức diffusion $s$ và đặc trưng nhiễu $z$.

## 4. Đề xuất 2: nhánh CNN 1D riêng cho $y$

**Ý tưởng gốc:** $y \rightarrow$ CNN 1D nhỏ $\rightarrow z_n$. Đặc trưng $z_n$ được chỉnh về đúng độ dài ở mỗi tầng, rồi đưa vào cổng chuẩn hóa thích nghi và FiLM.

**Lợi thế:** $z$ không phụ thuộc $s$, nên chỉ cần tính **một lần** cho mọi bước DDIM.

**Lưu ý**
- Nhánh này **không thêm dữ liệu mới**, vì U-Net đã nhận $y$ ở đầu vào. Nó chỉ thêm một cách dùng $y$.
- Bản DeScoD trong repo (`src/models/denoising_model_small.py`) đã có luồng riêng cho điều kiện (`stream_cond`), nên riêng việc "thêm nhánh $y$" khó coi là điểm mới.
- Rủi ro: nhiễu trong $y$ có thể rò vào các tầng sâu. Vì vậy $z$ không được cộng trực tiếp: ở FiLM nó chỉ vào hệ số nhân. Riêng ở cổng, $m(t)$ và bias của các nhánh vẫn tạo ra một thành phần cộng đi theo $z$.
- Điều biến theo thời gian như thế này tương tự TADE của StyleMelGAN (arXiv 2011.01557).

## 5. Kiến trúc gộp

### 5.1. Kích thước tensor

| Tầng | Độ dài | Kênh U-Net | Kênh $z_l$ | Kênh mỗi nhánh | Độ phủ kernel 3 / 5 / 9 / 15 |
|---:|---:|---:|---:|---:|---:|
| 1 | 3600 | 80 | 32 | 20 | 8 / 14 / 25 / 42 ms |
| 2 | 1800 | 160 | 64 | 40 | 17 / 28 / 50 / 83 ms |
| 3 | 900 | 320 | 128 | 80 | 33 / 56 / 100 / 167 ms |
| 4 | 450 | 320 | 256 | 80 | 67 / 111 / 200 / 333 ms |

Tầng 4 giảm từ 640 kênh (U4) xuống **320 kênh**. Ở bản 640, riêng tầng này chiếm hơn một nửa số tham số. Giảm ở đây không làm thay đổi cấu trúc khối HNF.

### 5.2. Noise Encoder

Chạy một lần cho mỗi đoạn ECG.

- **Bottom-up:** 4 Conv1D kernel 7, stride 1 / 2 / 2 / 2.
- **Mở rộng ngữ cảnh:** sau tầng 4 có 2 lớp depthwise kernel 15, dilation 4 và 8, mỗi lớp kèm một Conv1×1.
- **Top-down:** $z_l = \mathrm{lateral}_l + \mathrm{Conv}_{1\times1}(\mathrm{up}(z_{l+1}))$.
- **Trường nhìn:** 1393 mẫu, khoảng 3,9 giây.
- **Chi tiết:** SiLU sau mỗi lớp bottom-up và mỗi khối dilation, phóng to bằng nearest, đệm phản chiếu, không có lớp chuẩn hóa.
- **Khởi tạo:** theo phương pháp He, bias bằng 0 (C31). Với khởi tạo mặc định của PyTorch, trọng số nhỏ và không có lớp chuẩn hóa nên tín hiệu yếu dần qua các tầng; ở tầng sâu nhất, $z_4$ gần như không còn phụ thuộc ECG đầu vào. Khi cho riêng nhánh này học dự đoán log RMS của nhiễu trong 155 bước (3 seed), khởi tạo mặc định không hơn mức đoán hằng số (sai số khoảng 0,69), còn He đạt 0,35–0,37. 155 bước chỉ bằng khoảng 0,5% của 100 epoch, nên chưa kết luận được là khởi tạo mặc định không bao giờ học được, và cũng chưa biết ảnh hưởng tới chất lượng cuối của M5.

### 5.3. Khối NA-HNF

Thay HNF ở cả 4 khối encoder và 3 khối decoder. Decoder dùng lại $z_3, z_2, z_1$.

![Khối NA-HNF](output/new_architecture/na_hnf_fig2_block.png)

**Bốn nhánh** kernel 3, 5, 9, 15, mỗi nhánh $C_{out}/4$ kênh, giữ nguyên như HNF cũ. Phần mới là cổng điều khiển cách trộn bốn nhánh và mức chuẩn hóa.

Trọng số của từng nhánh cố định sau khi train. Tính thích ứng nằm ở tỉ lệ trộn $a_k(t)$: cả khối hoạt động như một phép tích chập có kernel hiệu dụng thay đổi theo vị trí.

**Cổng chung:** ba đầu vào được chiếu về 32 kênh rồi cộng lại, sinh ra 6 kênh theo thời gian.

$$g(t)=\mathrm{Conv}_{1\times1}\Big(\mathrm{DWConv}_9\big(\mathrm{SiLU}(\mathrm{Conv}_{1\times1}(h)+\mathrm{Conv}_{1\times1}(z_l)+\mathrm{Linear}(e(s)))\big)\Big)$$

**Chọn kernel** (4 kênh đầu):

$$a(t)=\mathrm{softmax}(g_{1..4}(t)),\qquad u=\mathrm{Conv}_{1\times1}\big(\mathrm{Concat}_k[\,4\,a_k(t)\,\mathrm{Conv}_k(h)\,]\big)$$

**Chọn mức chuẩn hóa** (2 kênh cuối, mỗi nửa số kênh dùng một giá trị):

$$m(t)=\mathrm{sigmoid}(g_{5,6}(t)),\qquad v=m(t)\,\mathrm{IN}(u)+(1-m(t))\,u$$

**Đầu ra:** $\mathrm{ReLU}(v)+\mathrm{residual}(h)$.

**Khởi tạo:** Conv1×1 cuối của cổng có trọng số 0; bias bằng 0 cho 4 kênh chọn kernel và $\pm4$ cho 2 kênh chuẩn hóa. Khi đó $a_k=1/4$ và $m\approx(0{,}98;\ 0{,}02)$, khối gần như trùng với HNF cũ. Hệ số 4 giữ cho mỗi nhánh có trọng số bằng 1 lúc đầu.

**Khác với U4:** cổng đưa mức diffusion $s$ vào cả decoder. Decoder của U4 không nhận $s$.

### 5.4. FiLM sửa lại

Chỉ ở encoder:

$$h' = h\odot[\,1+\gamma(s)+\gamma_z(t)\,]+\xi(s)$$

| Thay đổi | Lý do |
|---|---|
| Thêm $\gamma_z(t)=\mathrm{Conv}_{1\times1}(z_l)$ vào hệ số nhân | $z_l$ chỉ khuếch đại hoặc giảm đặc trưng có sẵn, không cộng nội dung mới |
| Khởi tạo $\gamma_z$ bằng 0 | Lúc đầu FiLM chỉ phụ thuộc $s$ |
| Bỏ SiLU ở đầu ra | SiLU đang chặn $\gamma$ và $\xi$ ở mức không nhỏ hơn khoảng −0,28 |
| Phóng to $s$ trước embedding hình sin: $s\rightarrow\kappa s$ | $s$ chỉ nằm trong [0, 1], nên với code cũ chỉ 22/128 chiều embedding thay đổi quá 0,1 khi $s$ đi từ 0 đến 1. Với $\kappa=1000$ là 116/128 chiều |

![Noise Encoder, FiLM và đầu phụ](output/new_architecture/na_hnf_fig3_details.png)

### 5.5. Phần giữ nguyên

Self-attention 4 head ở bottleneck (chỉ đổi số kênh từ 640 xuống 320; giữ nguyên cách không có residual để ablation không đổi hai thứ cùng lúc), skip lấy sau FiLM, lịch diffusion $T=50$, và Conv1×1 đầu ra dự đoán $\hat\epsilon$ kích thước 1×3600.

### 5.6. Đầu phụ và hàm mất mát

Đầu phụ chỉ dùng khi train: một Conv1×1 từ $z_4$ cho $\hat r(t)$ tại 450 vị trí. Mục tiêu là log RMS cục bộ của nhiễu thật $y-x_0$ sau chuẩn hóa, tính trong cửa sổ 72 mẫu (200 ms), bước 8 mẫu: $r=\tfrac12\log(\overline{d^2}+10^{-6})$. Chỉ M7 dùng loss này.

$$\mathcal L=\lVert\epsilon-\hat\epsilon\rVert_1+\lambda_n\,\lVert\hat r-\log\mathrm{RMS}(y-x_0)\rVert_1$$

$\lambda_n$ khởi điểm 0,1 và chỉnh trên validation. Bỏ STFT loss.

## 6. Chi phí ước tính

FLOPs đếm theo cùng quy ước với paper: 2 phép tính cho mỗi phép nhân-cộng.

| Đại lượng | U4 (tầng 4 = 640) | M1 (tầng 4 = 320) | NA-HNF U-Net (bản đầy đủ M7) |
|---|---:|---:|---:|
| Tham số | 11.506.721 | 6.609.121 (−43%) | 7.435.228 (−35%) |
| GFLOPs mỗi bước | 16,57 | ~12,0 (−28%) | ~12,4 (−25%) |
| GFLOPs của Noise Encoder (một lần mỗi đoạn) | – | – | ~0,7 |
| GFLOPs mỗi đoạn, 37 lần gọi | ~613 | ~443 (−28%) | ~459 (−25%) |

Phần trăm tính so với U4. Mức giảm đến từ việc thu nhỏ tầng 4, **không phải nhờ khối thích ứng**: so với M1 cùng thân mạng, bản đầy đủ tốn thêm khoảng 12,5% tham số và 4% GFLOPs. Khi bàn về chi phí của đề xuất phải so với M1, không so với U4 (C24).

- Số tham số đếm trên code thật. GFLOPs lấy từ một mô hình nháp có cùng số tham số. **Độ trễ thực tế chưa được đo.**
- Nếu giữ tầng 4 = 640, bản đầy đủ tốn ~12,43 triệu tham số và ~632 GFLOPs mỗi đoạn.
- Lịch DDIM 50 bước hiện tại có **13 bước lặp không làm đổi tín hiệu**, vì hai mốc thời gian liền nhau trùng nhau. Bỏ chúng đi còn 37 lần gọi, và U4 cũng giảm từ 828 xuống khoảng 613 GFLOPs. Mức giảm này cũng **không phải nhờ kiến trúc mới**, nên mọi so sánh phải dùng cùng 37 lần gọi. Mô hình train với $T=50$, nên DDIM ở đây không phải là cách tăng tốc (C21).

## 7. Kế hoạch thực nghiệm

### 7.1. Dữ liệu v2

File `data/v2/qtdb_patient_split_3600_v2.npz`, SHA-256 bắt đầu bằng `0853d119`. Thông số đầy đủ nằm trong `data/v2/build_info.json`.

| Tập | Bản ghi | Số đoạn | Nhiễu NSTDB |
|---|---:|---:|---|
| Train | 76 | 27.208 | Kênh 0, mẫu 0 đến 260.000 |
| Validation | 14 | 5.012 | Kênh 0, mẫu 263.600 đến 325.000 |
| Test | 14 | 5.012 | Kênh 1, nửa sau |

- **Tiền xử lý:** lọc 0,5–40 Hz không lệch pha, đưa về 360 Hz, cắt cửa sổ 3600 điểm. Đã bỏ trung bình trượt 9 mẫu (làm QRS chỉ còn 0,62 biên độ, C01) và hiệu chỉnh đường nền theo nhịp (làm thấp sóng T, C02).
- **Trộn nhiễu:** mỗi loại nhiễu được chia cho độ lệch chuẩn của nó trên cả vùng của tập, rồi trộn BW, EM, MA theo tỉ lệ ngẫu nhiên. Công thức cũ làm BW gần như biến mất (C03).
- **Chia tập theo bản ghi**, không có trùng bệnh nhân trong các nguồn đã xác minh được. Đã loại `sele0122` vì cùng người với `sele0121` của tập test (C05, C11).
- **Tập test giữ 14 bản ghi** như DeepFilter và DeScoD-ECG để dễ đối sánh. Hạn chế phải nêu trong báo cáo: các bản ghi này từng được dùng để chẩn đoán lỗi ở giai đoạn trước (C12).

### 7.2. Các cấu hình

| Mã | Cấu hình | Tham số | Câu hỏi cần trả lời |
|---|---|---:|---|
| M0 | U4 không STFT loss, tầng 4 = 640 | 11.506.721 | Mốc so với mô hình trước; giảm kênh có làm giảm chất lượng không? |
| M1 | M0 với tầng 4 = 320 | 6.609.121 | Mốc so sánh của ablation |
| M2 | M1 + sửa FiLM (bỏ SiLU, phóng to $s$) | 6.609.121 | Sửa FiLM có ích không? |
| M3 | M2 với $C=88$ | 7.971.217 | Lợi ích có chỉ do nhiều tham số hơn? |
| M4 | M2 + chọn kernel theo $h, s$ (4 nhánh) | 6.702.909 | **Đề xuất 1** |
| M5 | M4 + đưa $z_l$ vào cổng và FiLM | 7.434.509 | **Đề xuất 2** |
| M6 | M5 + chọn mức chuẩn hóa | 7.434.971 | $m(t)$ có ích không? |
| M7 | M6 + loss nhiễu | 7.435.228 | Bản đầy đủ |

Từ M1 trở đi, mọi cấu hình dùng chung thân mạng có tầng 4 = 320 kênh, riêng M3 tăng $C$ lên 88 nên tầng 4 là 352 kênh. Trước M6, mức chuẩn hóa giữ cố định như HNF cũ: chuẩn hóa nửa đầu số kênh, giữ nguyên nửa sau.

### 7.3. Thứ tự train

| Bước | Train | Số lần | Câu hỏi |
|---:|---|---:|---|
| 1 | M2, M5, M0 (1 seed) | 3 | Hai đề xuất gộp lại có ích không? |
| 2 | M4, M3, M1 (1 seed) | 3 | Phần nào tạo ra cải thiện? |
| 3 | M0–M5, thêm 2 seed | 12 | Kết quả có ổn định không? |
| 4 | DeScoD-ECG, TFCDiff (3 seed) | 6 | So với phương pháp khác |
| 5 | U4 gốc, có STFT loss (3 seed) | 3 | So với mô hình đã công bố |
| Tùy chọn | M6, M7 (3 seed) | 6 | Phần thêm có ích không? |

**Điều kiện đi tiếp**, chỉ xét trên validation:
1. M5 phải hơn M2. Nếu không, dừng lại tìm nguyên nhân trước khi train tiếp.
2. M1 không được kém M0 rõ rệt. Nếu kém, tăng tầng 4 lên 480 kênh rồi tính lại mục 6 và số kênh $C$ của M3.
3. M4 phải hơn **cả M2 và M3**. Nếu không hơn M3 thì lợi ích có thể chỉ đến từ thêm tham số.
4. M5 phải hơn M4. Nếu không đạt thì **bỏ nhánh $y$** và bỏ "mã hóa kép" khỏi tên đề tài (C26).

**Hạn chế của phép so M4 với M2:** cổng vừa chọn kernel vừa đưa $s$ vào decoder, nên M4 hơn M2 chưa chứng minh được riêng tác dụng của việc chọn kernel. Muốn tách ra thì thêm một cấu hình M2 có FiLM ở decoder (chưa có trong code).

### 7.4. Điều kiện train chung

- Cùng dữ liệu, số epoch, tốc độ học 1e-4 và batch hiệu dụng 96. Seed 1234, 2345, 3456.
- Chọn checkpoint theo validation loss của **trọng số EMA**, chỉ phần $|\epsilon-\hat\epsilon|$, để so được giữa các mô hình (C20).
- Lấy mẫu DDIM 37 lần gọi mạng, mọi mô hình bắt đầu từ cùng một nhiễu.
- **Tập test bị khóa**, chỉ mở một lần sau khi đã chốt cấu hình.

### 7.5. Đánh giá

- **Đối chứng bắt buộc: bộ lọc 0,5–40 Hz.** Phần lớn nhiễu nằm ngoài dải tần của ECG tham chiếu, nên riêng bộ lọc này đã cải thiện SNR 8,3 dB trên validation và 10,2 dB trên test (C08). Mọi bảng phải có dòng này và báo cáo phần vượt so với nó.
- Không so trực tiếp mức cải thiện SNR giữa validation và test, vì nhiễu của test dễ lọc hơn (C09).
- **Độ đo:** RMSE, SSD, MAD (sai lệch tuyệt đối lớn nhất), PRD, cosine, mức cải thiện SNR, tham số, GFLOPs và thời gian chạy. PRD chỉ dùng công thức của `protocol3600.metrics`, tính lại cho mọi phương pháp. Cùng một kết quả lọc trên test, công thức này cho 58,4% còn công thức của DeepFilter cho 45,9%, nên không chép PRD từ bài báo khác (C15).
- **Đơn vị thống kê là bản ghi.** Chỉ dùng cửa sổ liên tiếp (`is_tile = 1`), lấy trung bình trong từng bản ghi, rồi bootstrap ghép cặp trên 14 bản ghi (C13).
- Chia kết quả theo bốn mức nhiễu và theo loại nhiễu trội.
- **Bảo toàn hình thái sóng:** sai số riêng trên vùng P, QRS, ST-T; biên độ và độ rộng QRS; phát hiện đỉnh R (độ nhạy, giá trị dự đoán dương, F1, dung sai 150 ms); độ lệch các mốc sóng so với nhãn tay `q1c`.
- Tập test chỉ có 421 nhịp gán nhãn tay, nằm trong 53 cửa sổ của mỗi kênh. Vì vậy cần một tập đánh giá riêng quanh các nhịp này, mỗi đoạn trộn nhiều lần với nhiễu thuộc vùng test (C16). Tập này chưa được tạo.
- Gọi tín hiệu sạch là **ECG tham chiếu**, vì nó vẫn có thể còn nhiễu trong dải 0,5–40 Hz (C14).

## 8. Rủi ro và điểm cần chốt

**Rủi ro**
- Tầng 4 = 320 kênh có thể làm giảm chất lượng khử nhiễu. Chưa có thực nghiệm nào kiểm tra điều này, cặp M0 và M1 dùng để trả lời.
- Chưa biết HNF tốt nhờ đa kernel, nhờ chuẩn hóa nửa kênh hay nhờ thêm tham số. Nếu lý do là hai điều sau, chọn kernel sẽ không giúp nhiều.
- Ở tầng 1, cổng chỉ chọn được trong khoảng 8–42 ms, nên có thể yếu với nhiễu chậm như trôi đường nền. Ngữ cảnh dài hơn phải dựa vào các tầng sâu, self-attention và $z_l$.
- Cổng có thể học theo nhiễu thay vì theo tín hiệu, nhất là nhiễu điện cực (EM) có hình dạng giống QRS.
- Nhiễu trong $y$ vẫn có thể ảnh hưởng tới tầng sâu qua hệ số nhân và qua cổng, dù không được cộng trực tiếp.
- Nhiễu của validation ít đa dạng (17 cửa sổ 10 giây không chồng nhau cho mỗi loại), nên không chọn cấu hình dựa trên chênh lệch nhỏ (C10).

**Cần chốt**
- Số epoch. Mặc định trong code là 100; quyết định sau khi đo thời gian 1 epoch trên GPU.
- Hệ số EMA: giữ 0,9 hay dùng 0,999, thử trên validation trước khi train chính thức (C20).
- Tiêu chí "hơn". Đề xuất: PRD trung bình theo bản ghi thấp hơn ở cả 3 seed, và khoảng tin cậy 95% của hiệu số, bootstrap trên bản ghi, không chứa 0. Với bước thăm dò 1 seed chỉ kết luận "có triển vọng".

**Đã chốt khi viết code:** $\kappa=1000$; Noise Encoder dùng SiLU và khởi tạo He; $\gamma_z$ khởi tạo bằng 0; cửa sổ RMS 200 ms; đầu phụ chỉ lấy từ $z_4$.

## 9. Tài liệu cần kiểm tra lại

Chưa đọc toàn văn bài nào. Cần đọc lại trước khi đưa vào danh sách tham khảo của paper.

| Tài liệu | Mã | Đã đối chiếu | Còn phải kiểm tra |
|---|---|---|---|
| Delving Deep into Rectifiers (khởi tạo He) | arXiv 1502.01852 | Tên, mã | Nội dung |
| Selective Kernel Networks, CVPR 2019 | arXiv 1903.06586 | Tên, mã | Nội dung |
| Dynamic Convolution: Attention over Convolution Kernels | arXiv 1912.03458 | Tên, mã | Nội dung |
| Omni-Dimensional Dynamic Convolution (ODConv) | arXiv 2209.07947 | Tên, mã | Nội dung |
| FlexConv | arXiv 2110.08059 | Tên, mã | Nội dung |
| StyleMelGAN (TADE) | arXiv 2011.01557 | Tên, mã | Nội dung |
| FG-DPUNet, Frontiers in Signal Processing 2026 | doi 10.3389/frsip.2026.1945432 | Tên, mã, tóm tắt: hai nhánh kernel 7 và 21, trọng số theo thời gian | Kernel tĩnh, không phải diffusion |
| Dual-Diffusion | arXiv 2305.12170 | Tên, mã, tóm tắt: diffusion cho siêu phân giải ảnh viễn thám | **Dynamic convolution có điều kiện timestep: tóm tắt không nhắc tới** |

## 10. Vẽ lại hình

`notebooks/colab_draw_new_architecture_na_hnf.ipynb` vẽ cả ba hình bằng code và chạy độc lập trên Colab (CPU, Run all). Bản PNG, PDF và SVG nằm trong `output/new_architecture/`.
