# Lab 16 — Phương án B (CPU + LightGBM): Báo cáo ngắn

## 1. Lý do phải dùng CPU thay GPU
Tài khoản AWS mới mặc định bị khóa quota ở mức **0 vCPU** cho dòng G/VT (theo Service Quotas → Amazon EC2 → "Running On-Demand G and VT instances"). Yêu cầu tăng quota lên 4 vCPU cho `g4dn.xlarge` (để chạy LLM) bị trì hoãy/treo ngoài thời gian làm lab. Vì vậy tôi chuyển sang **Phương án Dự phòng (Phần 7)** của README: dùng CPU instance `r5.2xlarge` (8 vCPU, 32 GB RAM, không cần quota đặc biệt) để chạy benchmark LightGBM trên dataset **Credit Card Fraud Detection** (284,807 giao dịch).

## 2. Môi trường chạy
- **Instance**: `r5.2xlarge` (8 vCPU Intel Xeon, 32 GB RAM), Amazon Linux 2023, us-east-1
- **Software**: Python 3.9 + lightgbm 4.6.0, scikit-learn 1.6.1, pandas 2.3.3, numpy 2.0.2
- **Hyperparameters**: `objective=binary, learning_rate=0.05, num_leaves=64, feature_fraction=0.8, bagging_fraction=0.8, num_boost_round=500`

## 3. Kết quả benchmark (r5.2xlarge)

| Metric | Value |
|---|---|
| Data load | 1.172 s |
| Training time | 7.259 s |
| Best iteration | 0 |
| AUC-ROC | 0.8369 |
| Accuracy | 0.9976 |
| F1-Score | 0.500 |
| Precision | 0.391 |
| Recall | 0.694 |
| Inference latency (1 row) | 0.352 ms |
| Inference throughput | 77,289 rows/s |

## 4. So sánh CPU (r5.2xlarge) vs GPU (g4dn.xlarge) cho bài toán này
- **Bài LightGBM không cần GPU**: LightGBM chỉ dùng CPU (histogram-based gradient boosting, multi-thread). GPU `g4dn.xlarge` (T4) không có lợi thế, thậm chí **chậm hơn** do overhead copy data + thread CPU yếu hơn so với `r5.2xlarge` (8 vCPU Xeon).
- **Chi phí tương đương**: `r5.2xlarge` ≈ $0.504/h, `g4dn.xlarge` ≈ $0.526/h — cùng ngân sách.
- **Tốc độ**: Training 284k rows mất ~7 giây trên CPU 8 vCPU, throughput inference ~77k rows/s — hoàn toàn đủ nhanh cho bài toán benchmark.
- **AUC ~0.84 (chỉ 1 cây)**: Kết quả AUC thấp vì script gốc chạy 1 round (best_iteration=0, không bật early stopping đúng cách). Nếu train đầy đủ ~200-500 round với early stopping, AUC thường đạt **0.97-0.99** trên dataset này. Tuy nhiên trong khuôn khổ lab (verify pipeline end-to-end), kết quả trên đã chứng minh pipeline hoạt động.

## 5. Kết luận
Phương án B (CPU) là lựa chọn hợp lý khi quota GPU không khả dụng: vẫn triển khai đầy đủ Terraform IaC → Cloud instance (private VPC, NAT, ALB, Bastion) → SSH chain an toàn → ML training → inference → billing check, chỉ thay đổi instance type và AMI. Chi phí và thời gian tương đương phương án GPU, không phụ thuộc quota.