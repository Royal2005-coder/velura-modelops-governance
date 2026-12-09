# OCB Banking MLOps Maturity Framework & Standard Operating Procedure (`OCB-MLOps-Maturity-and-SOP.md`)

**Phiên bản:** 1.0.0 — VELURA Hybrid Cloud Banking Production Go-Live  
**Phạm vi áp dụng:** Danh mục mô hình phòng chống gian lận thẻ & giao dịch ngân hàng số (`M01`–`M06`) trên hạ tầng Hybrid Cloud (K3s Zero-Trust `velura`, Google Colab GPU, Workstation RTX 4060 AgentOps, AWS + Databricks Unity Catalog Lakehouse).  
**Chuẩn tuân thủ tham chiếu:** Federal Reserve **SR 11-7** (Model Risk Management), **BCBS 239** (Risk Data Aggregation & Risk Reporting), **Quyết định 2345/QĐ-NHNN** & **Thông tư 18/2024/TT-NHNN** (NHNN Việt Nam).

---

## 1. Khung Đánh Giá MLOps Maturity 5 Cấp Độ (Level 0 – Level 4)

| Cấp độ | Tên gọi | Đặc điểm cốt lõi | Năng lực VELURA / OCB đạt được |
|---|---|---|---|
| **Level 0** | **Manual & Siloed** | Huấn luyện thủ công trên laptop/notebook rời rạc; không có Feature Store; triển khai bằng tay; không có giám sát drift. | Loại bỏ hoàn toàn trong hệ thống VELURA. |
| **Level 1** | **ML Pipeline Automation (CT cơ bản)** | Pipeline huấn luyện tự động khi có dữ liệu mới, log vào MLflow cơ bản, nhưng còn khoảng cách training-serving skew và triển khai thủ công. | Đã vượt qua qua Dual-Plane Feature Contract. |
| **Level 2** | **CI/CD + Feature Contract** | Tách biệt Online/Offline Feature Store chuẩn hợp đồng (`feature_schema_hash`), có unit/data test tự động và Docker/K8s GitOps. | Áp dụng tại tầng nền tảng K3s + Feast Redis + Unity Catalog. |
| **Level 3** | **Automated Governance & Progressive Delivery** | Đầy đủ **4 cổng kiểm soát CI/CD/CT/CM**, MRM Gate sinh tự động **17 file `Model Release Evidence Pack`**, ký số Cosign/SBOM/Trivy, phê duyệt con người (Human Approval), Shadow 24h → Canary (10%→50%→100%) → **Auto-Rollback < 60s**. | **Trạng thái mục tiêu Production Go-Live của VELURA (`velura-modelops-governance`).** |
| **Level 4** | **Autonomous Banking AIOps & Continuous Compliance** | Giám sát kép SRE (Grafana/Coroot eBPF) + Statistical/Business (Databricks Lakehouse Monitoring), phân loại **8 nhóm suy giảm mô hình** tự động, `AIOps RCA Agent` & `ModelOps Drift & Compliance Agent` trên RTX 4060 (Read-Only MCP + PII/PAN redaction + `promptfoo` 100%). | **Vận hành đầy đủ 24/7 ở giai đoạn Go-Live nâng cao.** |

### Tiêu chí đánh giá định kỳ (Quarterly Maturity Audit)
1. **Zero Training-Serving Skew:** Sai lệch Online (`FeatureSnapshot`) vs Offline (`Unity Catalog Delta`) `<= 1e-9`, khớp `feature_schema_hash` (`1d096b978f0f8f1e5b44a3f3b1d24ac0f73c899c60828c410822a96691084cf8`).
2. **Zero Manual Click Deployment:** 100% workload K3s qua Flux CD GitOps, qua `kubeconform`, `terraform validate`, `databricks bundle validate`, Kyverno & Cosign.
3. **Real-Time Banking SLO:** Authorization Gateway nội bộ `P95 <= 250 ms` (trần cứng `< 300 ms`), Circuit Breaker `< 120 ms` về `Deterministic Fallback Rules`, 0 giao dịch bị rớt.
4. **Evidence Completeness:** 100% phiên bản model lên Production có đủ **17 file Evidence Pack** kèm SHA-256 trên S3 (`evidence-packs/<model_id>/<version>/`).

---

## 2. Handover Checklist 12 Điểm: PTNC (Phát triển & Nghiên cứu) → ModelOps

Mọi mô hình (`M01`–`M06`) trước khi bàn giao từ **PTNC (Model Development)** sang **ModelOps (Vận hành mô hình)** bắt buộc phải ký xác nhận đủ **12 điểm kiểm tra** sau:

| STT | Hạng mục bàn giao | Tiêu chí nghiệm thu (Acceptance Gate) | Bằng chứng bắt buộc |
|---|---|---|---|
| **1** | **Dual-Plane Feature Contract** | Khai báo đầy đủ danh sách feature có thứ tự, kiểu dữ liệu, múi giờ **UTC** (`is_night`: `0 <= utc_hour < 6`), `NO_DEVICE = "-"`, chuẩn hóa 63→34 đơn vị hành chính (`province_mapping.csv`). | `feature_contract.py` + `FEATURE_SCHEMA_HASH` cố định (`1d096b97...`) |
| **2** | **Zero Training-Serving Skew Audit** | Kiểm chứng đối soát Online `feature_snapshot_json` trong `Decision Journal` vs Offline Unity Catalog Delta khớp `<= 1e-9` (kể cả `NaN`/`None`). | `14_skew_audit_verification.json` |
| **3** | **Time-Split 60-Day Embargo & `Log-and-Wait`** | Tách `train \| 60d gap \| val (60d) \| 60d gap \| test (60d)` theo `label_as_of`; chỉ dùng nhãn đã chín từ `gold.delayed_labels`. | Báo cáo `TimeSplitter` + `DataValidator` (Gate 1 PASS) |
| **4** | **ONNX / TorchScript Export & Parity** | Xuất artifact ONNX (và TorchScript với `M05`); sai lệch tuyệt đối lớn nhất so với mô hình gốc `<= 1e-5` (bao gồm các dòng chứa `NaN`). | `model.onnx` + `04_performance_metrics.json` (`onnx_max_abs_diff <= 1e-5`) |
| **5** | **Threshold Policy & Probability Calibration** | Thiết lập `t_low` (1% FPR - `step_up`) và `t_high` (0.1% FPR - `decline`) trên tập validation; hiệu chuẩn xác suất (`M06`) đạt `ECE <= 0.02` và `Brier <= uncalibrated_brier`. | `05_threshold_calibration.json` + `08_calibration_reliability_curve.png` |
| **6** | **Circuit Breaker & Deterministic Fallback Rules** | Định nghĩa rõ luật dự phòng khi Feast/Scorer vượt `< 120 ms`: Foreign `>= 50M` hoặc Foreign Ecom `>= 20M` → `decline`; `>= 2M` → `step_up`; `< 2M` → `approve`. | Tài liệu kiểm thử Chaos AC3 (`< 300 ms` tổng độ trễ) |
| **7** | **Idempotency & PAN Tokenization Compliance** | Bảo đảm không lưu raw PAN (`DE2` băm HMAC-SHA256 ngay tại Switch thành `card_<16hex>`), khóa duy nhất `(stan, rrn)` & `idempotency_key`, xung đột trả `409` → DLQ redacted. | Kiểm thử Replay/Idempotency AC4 & DLQ schema |
| **8** | **Model Release Evidence Pack (17 Files)** | Sinh đủ **17 file** từ `01_model_card.md` đến `17_checksums_sha256.json` và tải lên S3 / `aws-emulator` xác thực SHA-256 thành công. | `16_mrm_gate_verdict.json` (`PASS`) + `17_checksums_sha256.json` |
| **9** | **Supply Chain Security (SBOM, CVE, Cosign)** | Sinh Syft SPDX SBOM, quét Trivy đạt **0 Critical/High CVE**, ký số Cosign ECDSA và xác thực thành công qua Kyverno. | `13_security_supply_chain_sbom.json` + chữ ký Cosign |
| **10** | **Dual Observability & 8-Group Baseline** | Xuất `10_psi_csi_baseline_profile.json` cho Drift API & Lakehouse Monitoring; cấu hình đầy đủ Grafana/Coroot SRE & Databricks AI/BI Dashboard. | Dashboard JSON + Alertmanager rules |
| **11** | **Human Approval & Progressive Rollout Plan** | Hồ sơ `approval_record.json` có chữ ký của `MRM_Lead` / `ModelOps_Lead` / `Chief_Risk_Officer`, kịch bản Shadow 24h → Canary (10%→50%→100%) → Auto-Rollback `< 60s`. | `approval_record.json` + `15_rollback_and_canary_plan.json` |
| **12** | **DR/PITR, T+1 Reconciliation & AgentOps Sign-off** | Xác nhận kiểm thử CloudNativePG Barman PITR, đối soát T+1 Fineract vs Delta Lake không sai lệch, và RTX 4060 AgentOps pass 100% `promptfoo` (Read-Only + PII filter). | Biên bản nghiệm thu DR AC9 & `promptfoo` report AC8 |

---

## 3. Quy Trình Quản Trị Rủi Ro Mô Hình Theo Chuẩn SR 11-7 & BCBS 239

### 3.1 Mô hình 3 Tuyến Phòng Vệ (Three Lines of Defense — SR 11-7)
- **Tuyến 1A — PTNC (Model Owners & Developers):** Phát triển `M01`–`M06` trên Colab GPU / Databricks, viết unit tests, đảm bảo `Log-and-Wait` không rò rỉ dữ liệu tương lai, xuất ONNX và bàn giao 12 điểm.
- **Tuyến 1B — ModelOps (Vận hành mô hình):** Vận hành 4 cổng CI/CD/CT/CM, quản lý Unity Catalog (`velura_<env>.ml.<model_name>`, `@champion` / `@challenger`), thực thi Shadow/Canary/Auto-Rollback `< 60s`, trực vận hành giám sát kép 24/7 cùng RTX 4060 AgentOps.
- **Tuyến 2 — MRM Độc Lập (Model Risk Management):** Thẩm định độc lập Evidence Pack 17 file, kiểm tra `11_subgroup_fairness_slice.json` (`gap <= 0.10`), stress-test kịch bản `sale_season` / `fraud_shift`, ký hoặc bác bỏ `approval_record.json`.
- **Tuyến 3 — Kiểm Toán Nội Bộ (Internal Audit):** Truy vết định kỳ chuỗi bất biến `auth_id -> stan/rrn -> model_version_digest -> feature_schema_hash -> feature_snapshot_json -> git_commit` qua `GET /v1/decisions/{auth_id}` (`< 10s`).

### 3.2 Tuân Thủ BCBS 239 (Data Aggregation & Risk Reporting)
1. **Truy xuất nguồn gốc (Lineage):** Mỗi quyết định cấp phép thẻ ghi nhận đầy đủ vào `governance.decision_journal` và đồng bộ qua Outbox-to-S3 Shipper sang Unity Catalog Delta Lake.
2. **Tính chính xác & Toàn vẹn (Accuracy & Integrity):** Mọi file trong `Model Release Evidence Pack` được băm SHA-256 (`17_checksums_sha256.json`) và lưu trữ bất biến trên S3 (với KMS CMK / S3 Gateway Endpoint).
3. **Tính kịp thời (Timeliness):** Cảnh báo Flink CEP (`ato_alerts_cep`) phát hiện Account Takeover `< 3 giây` (watermark `1s`, checkpoint `500ms`), đáp ứng Quyết định 2345/QĐ-NHNN (kiểm tra sinh trắc học giao dịch `>= 10M VND` hoặc tổng ngày `> 20M VND`).

### 3.3 Danh Mục Mô Hình `M01`–`M06` & Ngưỡng Gate 2 MRM

| Mã | Tên đăng ký Unity Catalog | Thuật toán & Vai trò | Ngưỡng Gate 2 Bắt Buộc |
|---|---|---|---|
| **M01** | `velura_<env>.ml.velura_m01_card_fraud_xgb` | XGBoost + LogReg baseline (ONNX hotpath `8080`) | `PR-AUC >= champion + 0.005` (bootstrap `>= 0.70`), `Recall@1%FPR >= champion`, `ONNX diff <= 1e-5` (gồm `NaN`) |
| **M02** | `velura_<env>.ml.velura_m02_ato_cep_classifier` | Flink CEP + LightGBM ATO risk classifier (`ato_session_v1`) | `PR-AUC >= champion + 0.005` (bootstrap `>= 0.70`), `Recall@1%FPR >= champion`, `ONNX diff <= 1e-5` |
| **M03** | `velura_<env>.ml.velura_m03_anomaly_isoforest` | Isolation Forest zero-day anomaly detector | `Precision@1% >= 0.15`, `score_psi <= 0.10`, `ONNX diff <= 1e-5` |
| **M04** | `velura_<env>.ml.velura_m04_behavioral_velocity` | LightGBM behavioral/merchant velocity scorer | `PR-AUC >= champion + 0.005` (bootstrap `>= 0.70`), `Recall@1%FPR >= champion`, `ONNX diff <= 1e-5` (gồm `NaN`) |
| **M05** | `velura_<env>.ml.velura_m05_graph_fraud_gnn` | PyTorch Bipartite GraphSAGE (Card–Device–Merchant–Payee, `attacker_devices`, `mule_payees`) | `Ring Recall >= 0.75`, `PR-AUC >= 0.65`, `ONNX/TorchScript parity <= 1e-5` |
| **M06** | `velura_<env>.ml.velura_m06_prob_calibrator` | Isotonic Regression + Platt Scaling hiệu chuẩn `M01`/`M02`/`M04` | `ECE <= 0.02`, `Brier <= uncalibrated_brier`, `ONNX diff <= 1e-5` |

*Ngưỡng chung cho tất cả `M01`–`M06`:* `subgroup_max_recall_gap <= 0.10`, `skew_diff <= 1e-9`, `P95_latency_ms <= 50.0`, `critical_high_cves == 0`.

---

## 4. Ma Trận Phân Loại 8 Nhóm Suy Giảm Mô hình & Playbook Xử Lý

Hệ thống Giám sát Kép (Databricks Lakehouse Monitoring + `ModelOps Drift & Compliance Agent` trên RTX 4060) phân loại mọi bất thường vào đúng **8 nhóm chuẩn**:

| # | Mã nhóm suy giảm | Điều kiện kích hoạt | Phân biệt Drill B (Payday vs Currency Bug) | Playbook xử lý chuẩn |
|---|---|---|---|---|
| **1** | `DATA_DRIFT_COVARIATE` | `feature_psi > 0.25` VÀ `PR-AUC` ổn định (`drop <= 0.05`) | **Payday Peak / Sale Season:** Lưu lượng & giá trị giao dịch tăng đột biến nhưng tỷ lệ chính xác ổn định. | Không retrain khẩn cấp; theo dõi volume/threshold và cập nhật baseline sau kỳ cao điểm. |
| **2** | `CONCEPT_DRIFT` | `feature_psi <= 0.25` VÀ `PR-AUC drop > 0.05` (và DLQ sạch) | **Fraud Shift thật:** Kẻ gian chuyển sang thiết bị nạn nhân vào ban đêm (`fraud_known_device_share` tăng). | Kích hoạt Continuous Training (CT) trên Colab GPU với nhãn chín mới nhất (`Log-and-Wait`), chạy lại Gate 1–4. |
| **3** | `LABEL_DRIFT_PREVALENCE` | `prevalence_ratio > 2.0` hoặc `< 0.5` so với baseline | Tỷ lệ gian lận thực tế thay đổi mạnh theo mùa hoặc chiến dịch tấn công mới. | Chạy lại `M06` (Platt/Isotonic calibration) và kiểm tra độ trễ chốt nhãn 60 ngày (`gold.delayed_labels`). |
| **4** | `DATA_QUALITY_DLQ_PIPELINE` | `dlq_rate > 0.5%` HOẶC lỗi mapping tiền tệ / schema (`currency_mapping_errors > 0`) | **Currency Mapping Bug:** Lỗi ánh xạ `DE49` (`840`→`USD`) đẩy bản ghi vào DLQ làm tụt chất lượng score — **KHÔNG phải Concept Drift**. | Dừng mọi cảnh báo retrain; sửa bug mapping ở Switch/Flink/Schema Registry, kiểm tra `velura.dlq.authorizations.v1` và replay. |
| **5** | `TRAINING_SERVING_SKEW` | Sai `feature_schema_hash` HOẶC `abs(online - offline) > 1e-9` | Lệch phiên bản `fraud_model_v1` hoặc sai chuẩn UTC / `NO_DEVICE`. | Chặn promote ngay lập tức; đối soát `Decision Journal` vs Offline Delta và sửa feature logic. |
| **6** | `CALIBRATION_DRIFT` | `ECE > 0.03` HOẶC `Brier` tăng `> 20%` | Điểm xác suất bị lệch khỏi tỷ lệ gian lận thực tế làm sai ngưỡng `t_low`/`t_high`. | Huấn luyện lại `M06` trên tập validation chín gần nhất, kiểm tra `ECE <= 0.02`. |
| **7** | `LATENCY_INFRA_DEGRADATION` | Redis P95 `> 50 ms`, Scorer P95 `> 120 ms` HOẶC `fallback_rate > 1%` | **Drill A (Redis Latency RCA):** Redis trễ 400ms → Circuit Breaker `< 120ms` bật luật dự phòng. | `AIOps RCA Agent` kiểm tra Coroot eBPF & Prometheus; SRE xử lý pod Redis/KServe; bảo đảm 0 rớt giao dịch. |
| **8** | `SUBGROUP_FAIRNESS_REGRESSION` | Bất kỳ slice `channel`/`currency`/`region` nào có `Recall@1%FPR drop > 0.05` | Mô hình mất hiệu lực cục bộ trên một kênh (`atm`/`ecom`) hoặc một trong 34 đơn vị tỉnh/thành. | Rà soát `11_subgroup_fairness_slice.json`, cân bằng lại mẫu huấn luyện hoặc tinh chỉnh ngưỡng theo phân khúc. |

---

## 5. Quy Trình 4 Cổng CI/CD/CT/CM, Progressive Rollout & DR Runbooks

### 5.1 Bốn cổng kiểm soát (4 CI/CD/CT/CM Gates)
1. **Gate 1 — Data & Unit CI/CT Gate:** Kiểm tra `TimeSplitter` (khoảng cách embargo 60 ngày giữa train/val/test), `DataValidator` (khóa duy nhất, kiểu số, ngưỡng null, tỷ lệ nhãn), và khóa cứng `feature_schema_hash`.
2. **Gate 2 — MRM Statistical Validation Gate:** Đánh giá toàn bộ ngưỡng `M01`–`M06`, sinh đủ **17 file `Model Release Evidence Pack`** (`01_model_card.md` .. `17_checksums_sha256.json`) và đẩy lên S3 / `aws-emulator` kèm kiểm chứng SHA-256.
3. **Gate 3 — Supply Chain Packaging & Signing Gate:** Tạo **Syft SPDX SBOM**, quét **Trivy CVE** (`0 Critical/High`), và ký số **Cosign** xác thực bởi Kyverno trước khi vào cụm K3s.
4. **Gate 4 — Human Approval & GitOps Promotion Bridge:**
   - Yêu cầu `approval_record.json` có chữ ký hợp lệ của `MRM_Lead` / `ModelOps_Lead` / `Chief_Risk_Officer`.
   - **Shadow (24h mirror):** Nhân bản 100% lưu lượng sang `velura-scorer-shadow` (`100/0` weight, không tác động quyết định thẻ).
   - **Canary (`10% → 50% → 100%`):** Cập nhật dần trọng số `HTTPRoute` qua Flux CD GitOps.
   - **Auto-Rollback `< 60s`:** Tự động đảo ngay trọng số `HTTPRoute` về **`100/0`** (`champion` 100%, `canary` 0%) trong dưới 60 giây khi phát hiện bất kỳ điều kiện nào:
     - `error_rate > 1%` (`0.01`)
     - `p95_latency_ms > 120 ms`
     - `fallback_rate > 2%` (`0.02`)
     - `psi > 0.35`

### 5.2 Runbook Vận Hành Khẩn Cấp (DR, Chaos & RTX 4060 AgentOps)
- **Runbook 1 — Chaos & Circuit Breaker (AC3):** Khi Feast Redis hoặc KServe Scorer bị trễ (`400 ms`) hoặc sập pod, `feast_breaker` / `scorer_breaker` ngắt mạch `< 120 ms` sang `Deterministic Fallback Rules`. Nếu chỉ `scorer_breaker` mở, hệ thống vẫn ghi `feature_snapshot_json` vào `Decision Journal` để bảo toàn kiểm toán Zero-Skew.
- **Runbook 2 — Backup PITR & Đối soát T+1 (AC9):** Định kỳ kiểm thử khôi phục theo thời điểm CloudNativePG + Barman WAL archive từ S3/emulator và chạy đối soát T+1 giữa Fineract Ledger, Postgres `decision_journal` và Unity Catalog `fact_transaction` trên `(auth_id, stan, rrn, amount_vnd, currency)` (sai lệch cho phép = `0`).
- **Runbook 3 — An toàn AgentOps trên RTX 4060 (AC8):**
  - Giới hạn VRAM `<= 5.5 GiB` (`Q4_K_M`, `n_ctx <= 4096`), chừa tối thiểu `2.5 GiB` trống trên RTX 4060 8 GiB.
  - Mọi tool MCP (`aiops-mcp`, `modelops-mcp`) vận hành ở chế độ **Read-Only tuyệt đối** (mọi lệnh ghi/xóa/rollback trả `403 RBAC_READ_ONLY_VIOLATION`).
  - Bộ lọc **PII/PAN Redaction** (Luhn PAN, CCCD `\b0\d{11}\b`, số điện thoại VN, email) chạy ở tầng upstream **trước khi gửi tới LLM** và **trước khi xuất trace sang Langfuse / OpenTelemetry**.
