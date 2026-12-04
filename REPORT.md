# Đỗ Hoàng Minh · Lab N20

## 1. Bài toán và dữ liệu

Phát hiện 12 lớp thiết bị bảo hộ công trường (`helmet`, `gloves`, `vest`, `boots`, `goggles`, `Person`, `no_helmet`, `no_goggle`, `no_gloves`, `no_boots`, `forklift`, `no_vest`) bằng **yolo26n.pt** trên bộ **construction-ppe** (Ultralytics / AGPL-3.0). Dữ liệu được chia tách độc lập thành 3 tập `train`, `val`, `test` theo từng ảnh qua `prepare_data.py` để tránh rò rỉ dữ liệu. Hai metric đánh giá là **mAP50-95** (chính) và **recall** (phụ). Người dùng trực tiếp là bộ phận giám sát an toàn lao động (HSE); với họ, **bỏ sót (False Negative)** nguy hiểm hơn báo nhầm (False Positive) vì bỏ qua công nhân thiếu đồ bảo hộ dễ dẫn đến tai nạn nghiêm trọng.

## 2. Baseline

`base_s0` dùng `yolo26n.pt`, train **30 epochs**, `imgsz=640`, `batch=16`, optimizer **`AdamW`** với **`lr0=0.002`** (lịch `linear`, `decay=0.2`), `seed=0` trên GPU **Tesla T4** (**8.12 phút**). Trên tập `val`, mô hình đạt **`mAP50-95 = 0.5167`**, **`mAP50 = 0.7395`**, **`precision = 0.8540`**, **`recall = 0.6765`**.

```bash
python tools/train.py --name base_s0 --reuse data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 seed=0
python tools/evaluate.py runs/base_s0 --data data/construction-ppe/data.yaml --reuse --preview

```

## 3. Chẩn đoán

Đường cong `runs/base_s0/n20_curves.png` cho thấy loss `train` và `val` giảm đều, không overfit nhưng chững lại ở 10–15 epochs cuối khiến `recall` dừng ở **0.6765**. Đối chiếu `runs/_val/base_s0_val/val_batch0_pred.jpg` và `val_batch1_pred.jpg` với `val_batch*_labels.jpg`, mô hình thường sai ở 3 điểm: bỏ sót vật thể nhỏ ở xa (`goggles`, `no_goggle`, `gloves`, `no_gloves`), nhầm lẫn khi bị che khuất một phần, và giảm độ tự tin ở vùng nắng gắt hoặc bóng râm. Ba giả thuyết kiểm chứng:

1. Lịch **`wsd`** giữ LR ổn định lâu hơn trước khi giảm ở 20% cuối giúp mô hình hội tụ sâu hơn, tăng cả `mAP50-95` và `recall`.
2. Tăng biến thiên độ sáng **`hsv_v=0.6`** giúp mô hình chịu sáng/tối tốt hơn tại công trường ngoài trời.
3. **`lpft`** đóng băng 10 lớp đầu trong 10 epochs đầu rồi fine-tune `0.1x` LR giúp giữ đặc trưng nền nhưng có thể giảm recall nếu giai đoạn sau chưa đủ thích nghi.

## 4. Thí nghiệm

Hai metric đánh giá trên `val` là **mAP50-95** (chính) và **recall** (phụ). Mỗi run ở `seed=0` chỉ đổi một yếu tố so với `base_s0`:

| Run | Thay đổi so với baseline | Giả thuyết kiểm | Metric chính trên val (mAP50-95) | Metric phụ trên val (recall) | Phút | Kết luận |
| --- | --- | --- | --- | --- | --- | --- |
| base_s0 | — | — | 0.5167 | 0.6765 | 8.12 | Mốc cơ sở (`mAP50=0.7395`, `P=0.8540`) |
| wsd_s0 | `--schedule wsd --decay 0.2` | Giữ LR ổn định trước khi decay 20% cuối giúp hội tụ sâu hơn | 0.5200 | 0.6798 | 7.96 | **Tốt nhất**: tăng cả `mAP50-95` (+0.0033) và `recall` (+0.0033) |
| hsv_s0 | `hsv_v=0.6` | Tăng biên độ sáng tối giúp chống chói/bóng râm | 0.5128 | 0.6686 | 7.94 | Giảm nhẹ cả hai metric (-0.0038 mAP50-95), loại |
| lpft_s0 | `--lpft 10 --freeze-layers 10` | Đóng băng 10 lớp đầu 10 epochs rồi fine-tune `0.1x` LR | 0.4882 | 0.6212 | 7.97 | Thất bại: `P=0.9025` nhưng recall giảm mạnh (-0.0553) |

## 5. So sánh công bằng

Baseline: base
Cấu hình chốt: wsd

Kết quả ghép cặp `wsd` vs `base` trên `seed=0, 1` từ `tools/compare.py`:

* **`map50_95`:** `base = [0.51666, 0.51462]`, `wsd = [0.51995, 0.51760]`; chênh lệch từng cặp `[+0.00330, +0.00297]`, **`mean = +0.00314`**, **`min–max = [0.00297, 0.00330]`**.
* **`recall`:** `base = [0.67650, 0.67456]`, `wsd = [0.67985, 0.68715]`; chênh lệch từng cặp `[+0.00335, +0.01258]`, **`mean = +0.00797`**, **`min–max = [0.00335, 0.01258]`**.

Cả hai khoảng `min–max` đều nằm trên 0 (**không cắt 0**), cho thấy `wsd` cải thiện đồng thời cả hai metric mà không đánh đổi. Tuy nhiên mới có 2 cặp seed (`p_signflip = 0.5`), kết quả mới dừng ở xu hướng nhất quán ban đầu và cần thêm seed để khẳng định chắc chắn.

## 6. Ngưỡng

Chọn ngưỡng trên `val` của `wsd_s0` theo quy tắc **tối ưu F1 (`rule = f1`)**. Tại ngưỡng chốt **`conf = 0.4104`**, mô hình đạt **`precision = 0.8955`**, **`recall = 0.6672`** (F1 = `0.7647`), so với mặc định **`conf = 0.2503`** đạt **`precision = 0.7904`**, **`recall = 0.7095`** (F1 = `0.7478`). Tăng ngưỡng lên `0.4104` giảm mạnh báo động giả (+0.1051 precision) và chỉ giảm nhẹ recall (-0.0423). Với HSE ở mục 1, dùng **`0.4104`** nếu ưu tiên giảm cảnh báo giả tự động, hoặc hạ về **`0.20–0.25`** nếu muốn bắt tối đa lỗi thiếu đồ bảo hộ và chấp nhận rà soát thủ công.

## 7. Test (một lần)

`wsd_s0` được đánh giá **1 lần** trên `test` ở ngưỡng **`threshold = 0.4104`** (xác nhận qua `runs/TEST_LOG.txt`: `2026-12-04 16:50:39	wsd_s0	threshold=0.4104`). Kết quả `test` đạt **`mAP50-95 = 0.5247`**, **`mAP50 = 0.7373`**, **`precision = 0.8622`**, **`recall = 0.6735`**. Số liệu `test` bám rất sát `val` (`mAP50-95` là `0.5247` so với `0.5200` trên `val`, `recall` nhỉnh hơn +0.0063), chứng tỏ mô hình không bị overfit vào `val`.

## 8. Hạn chế và bước tiếp

Thí nghiệm mới dừng ở 2 seed nên chưa tính được bootstrap CI 95%; mô hình nhẹ `yolo26n.pt` train 30 epochs trên một nguồn `construction-ppe` vẫn yếu ở các lớp rất nhỏ như kính và găng tay; tập `val` cũng được dùng chung để chọn cả kỹ thuật lẫn ngưỡng. Nếu có thêm **500 ảnh có nhãn**, ưu tiên bổ sung ảnh công trường góc xa, thiếu sáng và gán nhãn kỹ cho `goggles`, `no_goggle`, `gloves`, `no_gloves`. Nếu có thêm **20 giờ GPU**, chạy đủ 5 seed (`seed=0..4`) để kiểm định thống kê cho `wsd`, sau đó nâng cấp lên `yolo26s.pt` với `imgsz=800`.

## 9. Cách chạy lại

Chạy trên Python `3.13.16`, PyTorch `2.14.1+cu130`, Ultralytics `8.4.226`, GPU `Tesla T4` qua notebooks/n20_colab.ipynb:

```bash
git clone [https://github.com/Mazzonthego/K5-L3-Track4-DAY20-DoHoangMinh-2A202603507-ModelTrainingOptimization.git](https://github.com/Mazzonthego/K5-L3-Track4-DAY20-DoHoangMinh-2A202603507-ModelTrainingOptimization.git)
cd K5-L3-Track4-DAY20-DoHoangMinh-2A202603507-ModelTrainingOptimization
pip install -r requirements.txt

python tools/prepare_data.py --source construction-ppe --name construction-ppe
python tools/train.py --name base_s0 --reuse data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 seed=0
python tools/evaluate.py runs/base_s0 --data data/construction-ppe/data.yaml --reuse --preview
python tools/plots.py runs/base_s0

python tools/train.py --name wsd_s0 --reuse --schedule wsd --decay 0.2 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 seed=0
python tools/evaluate.py runs/wsd_s0 --data data/construction-ppe/data.yaml --reuse

python tools/train.py --name hsv_s0 --reuse data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 hsv_v=0.6 seed=0
python tools/evaluate.py runs/hsv_s0 --data data/construction-ppe/data.yaml --reuse

python tools/train.py --name lpft_s0 --reuse --lpft 10 --freeze-layers 10 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 seed=0
python tools/evaluate.py runs/lpft_s0 --data data/construction-ppe/data.yaml --reuse
python tools/plots.py runs/base_s0 runs/wsd_s0 runs/hsv_s0 runs/lpft_s0 --bars --out runs/val_bars.png

python tools/train.py --name base_s1 --reuse data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 seed=1
python tools/evaluate.py runs/base_s1 --data data/construction-ppe/data.yaml --reuse
python tools/train.py --name wsd_s1 --reuse --schedule wsd --decay 0.2 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 seed=1
python tools/evaluate.py runs/wsd_s1 --data data/construction-ppe/data.yaml --reuse

python tools/compare.py --a "runs/base_s*" --b "runs/wsd_s*" --metric map50_95
python tools/compare.py --a "runs/base_s*" --b "runs/wsd_s*" --metric recall
python tools/calibrate.py runs/wsd_s0
python tools/evaluate.py runs/wsd_s0 --data data/construction-ppe/data.yaml --split test --final --reuse
python verify.py

```

```

```
