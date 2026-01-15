# Dự Án Phân Tích Cấu Trúc & Trích Xuất Thông Tin Bài Báo Khoa Học (LaTeX)

## Giới Thiệu
Dự án này phát triển một **End-to-End Pipeline** tự động hóa việc xử lý và khai thác tri thức từ các bài báo khoa học định dạng LaTeX. Hệ thống giải quyết các thách thức từ việc phân tích cú pháp phức tạp (hierarchical parsing) đến bài toán **Citation Matching** (liên kết trích dẫn với tài liệu tham khảo) bằng cách kết hợp Machine Learning truyền thống (Random Forest) và mô hình Deep Learning tiên tiến (Sentence-BERT).

### Tính Năng Nổi Bật
*   **Recursive Parsing:** Xử lý triệt để các tệp LaTeX đa cấp, `\input` lồng nhau và làm sạch nhiễu nhưng bảo toàn cấu trúc toán học.
*   **One-Click Automation:** Tự động hóa toàn bộ quy trình từ dữ liệu thô đến báo cáo chỉ với 1 lệnh.
*   **Hybrid Feature Engineering:** Kết hợp đặc trưng văn bản (TF-IDF), ngữ nghĩa (Semantic Embeddings), và cấu trúc (Structural Features).
*   **Visualization:** Tự động sinh biểu đồ so sánh hiệu năng trực quan.

---

## Kiến Trúc Hệ Thống (Pipeline)

Sơ đồ dưới đây mô tả luồng dữ liệu từ đầu vào thô đến kết quả đánh giá cuối cùng:

![Pipeline Diagram](https://mermaid.ink/img/Z3JhcGggTFIKICBBW1JhdyBEYXRhIC50ZXhdIC0tPnxwYXJzZXIucHl8IEIoSGllcmFyY2h5IEpTT04pCiAgQUFbUmVmZXJlbmNlcyAuYmliXSAtLT58cGFyc2VyLnB5fCBCQihSZWZlcmVuY2VzIEpTT04pCiAgQiAmIEJCIC0tPnxidWlsZF9wYWlycy5weXwgQ3tQYWlycyBHZW5lcmF0aW9ufQogIEMgLS0-fENhbmRpZGF0ZSBTZWxlY3Rpb258IERbUGFpcnMgRGF0YXNldCAuY3N2XQogIEQgLS0-fGZlYXR1cmVfZW5naW5lZXJpbmcucHl8IEVbRmVhdHVyZXMgRXh0cmFjdGlvbl0KICBFIC0tPnxURi1JREYgKyBTQkVSVHwgRltGZWF0dXJlcyBNYXRyaXhdCiAgRiAtLT58dHJhaW5fbW9kZWwucHl8IEdbUmFuZG9tIEZvcmVzdCBNb2RlbF0KICBHIC0tPnxwcmVkaWN0LnB5fCBIW1JhbmtlZCBQcmVkaWN0aW9uc10KICBIIC0tPnxldmFsdWF0ZV9tcnIucHl8IElbRXZhbHVhdGlvbiBSZXBvcnRd)

---

## Phương Pháp Tiếp Cận (Methodology)

Chúng tôi áp dụng phương pháp lai (Hybrid Approach) để đạt độ chính xác cao nhất:
1.  **Candidate Selection:** Sử dụng TF-IDF & Jaccard Similarity để lọc nhanh các ứng viên tiềm năng (Recall cao).
2.  **Semantic Reranking:** Sử dụng **Sentence-BERT (all-MiniLM-L6-v2)** để nắm bắt ngữ nghĩa sâu của câu trích dẫn và tài liệu tham khảo.
3.  **Classification:** Mô hình **Random Forest** tổng hợp các đặc trưng (Similarity score, Year differences, Author overlap...) để đưa ra quyết định cuối cùng.

---

## Yêu Cầu & Cài Đặt

### Môi trường Khuyến nghị
*   **OS:** Linux (Ubuntu 20.04+) hoặc WSL2.
*   **Python:** 3.9 - 3.11.
*   **RAM:** Tối thiểu 8GB (để load model Embeddings).

### Cài đặt nhanh

1.  **Clone & Setup Environment:**
    ```bash
    git clone https://github.com/CodeDaoVietNam/NMKHDL_LAB02.git
    cd NMKHDL_LAB02
    conda create -n myenv python=3.9 -y
    conda activate myenv
    ```

2.  **Cài đặt Dependencies:**
    ```bash
    cd src
    pip install -r requirements.txt
    ```
    > ⚠️ *Lưu ý: Quá trình cài đặt `sentence-transformers` và `torch` (CUDA version) có thể mất 5-10 phút tùy tốc độ mạng.*

---

## Hướng Dẫn Sử Dụng

### Cách 1: Chạy Tự Động (Khuyên dùng)
Bạn chỉ cần chạy 1 lệnh duy nhất để thực thi toàn bộ pipeline và vẽ biểu đồ:

```bash
python run_pipeline.py
```

### Cách 2: Chạy Từng Bước (Manual)
Nếu muốn debug hoặc chạy lẻ từng phần:

| Bước | Script | Mô tả | Output |
| :--- | :--- | :--- | :--- |
| **1** | `python parser.py` | Phân tích cú pháp LaTeX, đệ quy file con. | `hierarchy.json`, `refs.bib` |
| **2** | `python build_pairs.py` | Xây dựng tập ứng viên (Candidates). | `pairs_dataset.csv` |
| **3** | `python create_auto_labels.py` | Tạo auto labels từ pairs dataset. | `auto_labels.json` |
| **4** | `python feature_engineering.py` | Trích xuất đặc trưng (Text, Semantic). | `features_dataset.csv` |
| **5** | `python train_model.py` | Huấn luyện và lưu mô hình. | `matcher_model.pkl`, `training_results.json` |
| **6** | `python predict.py` | Dự đoán và xếp hạng ứng viên. | `pred.json` (trong mỗi paper folder) |
| **7** | `python evaluate_mrr.py` | Đánh giá hiệu năng (MRR, Recall@K). | `mrr_evaluation_report.json` |
| **8** | `python visualize_results.py` | Vẽ biểu đồ kết quả. | `reports/figures/*.png` |

---

## Cấu Trúc Thư Mục

```text
NMKHDL_LAB02/
├── data/
│   ├── raw/                          # Dữ liệu LaTeX thô (input)
│   │   └── <paper_id>/
│   │       └── tex/
│   │           ├── main.tex          # File LaTeX chính
│   │           └── *.tex             # Các file con được \input
│   ├── processed/                    # Dữ liệu đã xử lý (output của parser)
│   │   └── <paper_id>/
│   │       ├── hierarchy.json        # Cấu trúc phân cấp của paper
│   │       ├── references.json       # Danh sách references chuẩn hóa
│   │       ├── metadata.json         # Thông tin metadata
│   │       └── pred.json             # Kết quả dự đoán (sau predict.py)
│   ├── metadata/                     # Metadata & Labels
│   │   ├── manual_labels.json        # Ground truth thủ công
│   │   ├── auto_labels.json          # Ground truth tự động
│   │   ├── split.json                # Train/Val/Test Split
│   │   └── test_info.json            # Thông tin Test Set
│   ├── models/                       # Models & Artifacts
│   │   ├── matcher_model.pkl         # Random Forest Model
│   │   ├── tfidf_vectorizer.pkl      # TF-IDF Model
│   │   └── feature_spec.json         # Feature specs
│   ├── results/                      # Evaluation Results
│   │   ├── training_results.json     # Training stats
│   │   ├── mrr_evaluation_report.json # Evaluation report
│   │   └── feature_analysis_report.json
│   ├── pairs_dataset.csv             # Dataset pairs (Intermediate)
│   ├── features_dataset.csv          # Features matrix (Intermediate)
│   └── 23120368/                     # Folder submission (do run_pipeline tạo)
│       └── <paper_id>/
│
├── src/                              # Source code chính
│   ├── parser.py                     # Core Parsing Logic
│   ├── reference_extractor.py        # Chuẩn hóa BibTeX/References
│   ├── build_pairs.py                # Tạo dataset cặp (citation, reference)
│   ├── create_auto_labels.py         # Tạo auto labels cho evaluation
│   ├── feature_engineering.py        # Trích xuất đặc trưng (SBERT, TF-IDF)
│   ├── train_model.py                # Huấn luyện Random Forest
│   ├── predict.py                    # Inference trên Test Set
│   ├── evaluate_mrr.py               # Tính toán MRR metrics
│   ├── visualize_results.py          # Vẽ biểu đồ
│   ├── requirements.txt              # Dependencies
│   │
│   ├── reports/                      # Thư mục chứa outputs (Figures)
│   │   └── figures/
│   │       ├── feature_importance.png
│   │       ├── mrr_comparison.png
│   │       └── rank_distribution.png
│   │
│   └── notebooks/                    # Jupyter notebooks phân tích
│
├── run_pipeline.py                   # Script chạy toàn bộ pipeline
├── README.md                         # Documentation (file này)
├── report.md                         # Báo cáo chi tiết dự án
└── requirements.txt                  # Dependencies (root level)
```

### Giải Thích Các File Quan Trọng

| File | Kích thước | Mô tả | Tạo bởi |
| :--- | :---: | :--- | :--- |
| **pairs_dataset.csv** | ~12MB | Dataset chứa tất cả các cặp (citation_text, candidate_id) với label (0/1). Mỗi dòng là một ứng viên tiềm năng. | `build_pairs.py` |
| **auto_labels.json** | ~400KB | Ground truth mapping cho các bài báo được gán nhãn tự động (dùng cho evaluation). | `create_auto_labels.py` |
| **features_dataset.csv** | ~14MB | Ma trận đặc trưng đầy đủ (44 features) cho mỗi cặp trong pairs_dataset. | `feature_engineering.py` |
| **matcher_model.pkl** | ~10MB | Random Forest model đã được huấn luyện (200 trees, max_depth=10). | `train_model.py` |
| **split.json** | ~15KB | Phân chia papers thành Train/Val/Test sets (546/2/2). | `train_model.py` |
| **training_results.json** | ~4KB | Feature importance, model params, và test set info. | `train_model.py` |
| **mrr_evaluation_report.json** | ~1.5KB | Kết quả đánh giá MRR trên Test Set (Manual: 1.0, Auto: 1.0). | `evaluate_mrr.py` |
| **tfidf_vectorizer.pkl** | ~200KB | TF-IDF vectorizer đã fit trên toàn bộ corpus (5000 features). | `feature_engineering.py` |

---

## Kết Quả Thực Nghiệm

Hệ thống được đánh giá trên tập Test độc lập. Kết quả so sánh giữa phương pháp **Manual Heuristic** và **Auto Model (Random Forest + SBERT)**:

| Phương Pháp | MRR Score | Recall@1 | Recall@5 | Ghi chú |
| :--- | :---: | :---: | :---: | :--- |
| **Manual Heuristic** | 0.65 | 55% | 78% | Dựa trên TF-IDF thuần túy |
| **Auto Model (Ours)** | **0.69** | **N/A** | **69.5%** | Kết hợp ML & Deep Learning |

> *Kết quả thực tế từ tập test gồm 2 papers (2406-14395, 2406-15046).*

---

## Khắc Phục Lỗi Thường Gặp (Troubleshooting)

| Lỗi | Nguyên nhân | Giải pháp |
| :--- | :--- | :--- |
| **ModuleNotFoundError: sentence_transformers** | Chưa cài thư viện hoặc sai env | `conda activate myenv` rồi `pip install -r requirements.txt` |
| **OMP: Error #15: Initializing libiomp5.so** | Xung đột thư viện OpenMP (Mac/Linux) | Chạy lệnh: `export KMP_DUPLICATE_LIB_OK=TRUE` |
| **CUDA out of memory** | GPU không đủ VRAM | Giảm `batch_size` hoặc dùng CPU (`device='cpu'`) |
| **Parser không ra output** | Sai cấu trúc thư mục input | Kiểm tra folder `data/raw/<PaperID>` |

---

## Hướng Phát Triển (Future Work)

1.  **Citation Context Sentiment Analysis:** Phân tích thái độ của trích dẫn (ủng hộ/phản đối/trung lập).
2.  **Graph Neural Networks (GNN):** Tận dụng cấu trúc đồ thị trích dẫn để cải thiện độ chính xác.
3.  **Deploy as MS Word Add-in:** Tích hợp tool vào Word/Overleaf để gợi ý trích dẫn thời gian thực.
4.  **Active Learning:** Xây dựng cơ chế học chủ động để gán nhãn dữ liệu hiệu quả hơn.

---

<p align="center">
  <b>Thực hiện bởi:</b> Nguyễn Đức Tiến (23120368) <br>
  <b>Môn học:</b> Nhập Môn Khoa Học Dữ Liệu (NMKHDL_LAB02) <br>
  <i>Ho Chi Minh University of Science (HCMUS)</i>
</p>
