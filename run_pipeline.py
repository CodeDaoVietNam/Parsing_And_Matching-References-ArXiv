import subprocess
import sys
import time
import shutil
from pathlib import Path

# =========================================================
#  CẤU HÌNH: MÃ SỐ SINH VIÊN 
# =========================================================
STUDENT_ID = "23120368"


# =========================================================

class Colors:
    HEADER = '\033[95m'
    OKGREEN = '\033[92m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    OKCYAN = '\033[96m'
    WARNING = '\033[93m'


def run_step(script_name, description):
    """
    Hàm chạy một script Python nằm trong thư mục src/
    """
    print(f"\n{Colors.HEADER}{'=' * 60}")
    print(f" STEP: {description}")
    print(f" Script: src/{script_name}")
    print(f"{'=' * 60}{Colors.ENDC}")

    start_time = time.time()
    try:
        # Sử dụng sys.executable để đảm bảo dùng đúng python env hiện tại
        cmd = [sys.executable, script_name]

        # Chạy lệnh từ trong thư mục src (cwd="src")
        # Để các script con có thể import lẫn nhau và tìm đúng đường dẫn data
        result = subprocess.run(
            cmd,
            cwd="src",
            check=True,
            text=True
        )

        elapsed = time.time() - start_time
        print(f"\n{Colors.OKGREEN}[DONE] Hoàn thành {script_name} trong {elapsed:.2f}s.{Colors.ENDC}")

    except subprocess.CalledProcessError as e:
        print(f"\n{Colors.FAIL}[ERROR] LỖI: {script_name} thất bại (Exit code: {e.returncode}){Colors.ENDC}")
        sys.exit(1)  # Dừng ngay nếu lỗi
    except Exception as e:
        print(f"\n{Colors.FAIL}[ERROR] Lỗi không xác định: {e}{Colors.ENDC}")
        sys.exit(1)


def organize_submission():
    """
    Đóng gói kết quả từ data/processed sang data/<STUDENT_ID>
    Tuân thủ đúng format: hierarchy.json, refs.bib, metadata.json, references.json, pred.json
    """
    print(f"\n{Colors.HEADER}{'=' * 60}")
    print(f"[INFO] STEP: Đóng gói nộp bài (Chuẩn Lab 2 V1)")
    print(f"{'=' * 60}{Colors.ENDC}")

    source_root = Path("data/processed")
    target_root = Path("data") / STUDENT_ID

    # 1. Kiểm tra nguồn dữ liệu
    if not source_root.exists():
        print(f"{Colors.FAIL}[ERROR] Lỗi: Không tìm thấy thư mục 'data/processed'. Hãy chạy Parser trước.{Colors.ENDC}")
        return

    # 2. Reset thư mục đích (Xóa đi tạo lại cho sạch sẽ)
    if target_root.exists():
        print(f"[WARNING]  Đang xóa thư mục cũ: {target_root}")
        shutil.rmtree(target_root)
    target_root.mkdir(parents=True)
    print(f"[INFO] Đã tạo thư mục mới: {target_root.resolve()}")

    count_papers = 0

    # 3. Duyệt qua từng bài báo trong processed
    for paper_dir in source_root.iterdir():
        if paper_dir.is_dir():
            paper_id = paper_dir.name

            # CHỈ COPY NẾU ĐÃ CÓ KẾT QUẢ DỰ ĐOÁN (pred.json)
            # (Theo đề bài: chỉ những bài trong Train/Val/Test mới cần nộp)
            pred_file = paper_dir / "pred.json"
            if not pred_file.exists():
                continue

            # Tạo thư mục con: data/23120368/<paper_id>/
            dest_folder = target_root / paper_id
            dest_folder.mkdir(parents=True, exist_ok=True)

            # --- A. XỬ LÝ HIERARCHY.JSON (Thông minh) ---
            # Ưu tiên 1: Lấy file hierarchy.json nếu có
            src_hier = paper_dir / "hierarchy.json"
            dst_hier = dest_folder / "hierarchy.json"

            if src_hier.exists():
                shutil.copy2(src_hier, dst_hier)
            else:
                # Ưu tiên 2: Nếu không có, tìm file <paper_id>.json và đổi tên
                src_fallback = paper_dir / f"{paper_id}.json"
                if src_fallback.exists():
                    shutil.copy2(src_fallback, dst_hier)  # Copy và đổi tên luôn
                    # print(f"   [INFO]  Đã đổi tên {src_fallback.name} -> hierarchy.json")
                else:
                    print(
                        f"{Colors.WARNING}[WARNING]  Cảnh báo: Không tìm thấy hierarchy.json cho bài {paper_id}{Colors.ENDC}")

            # --- B. XỬ LÝ REFS.BIB ---
            src_bib = paper_dir / "refs.bib"
            if src_bib.exists():
                shutil.copy2(src_bib, dest_folder / "refs.bib")

            # --- C. CÁC FILE CÒN LẠI ---
            files_to_copy = ["metadata.json", "references.json", "pred.json"]
            for fname in files_to_copy:
                src = paper_dir / fname
                dst = dest_folder / fname
                if src.exists():
                    shutil.copy2(src, dst)

            count_papers += 1

    if count_papers == 0:
        print(
            f"{Colors.FAIL}[ERROR] Không tìm thấy bài báo nào có kết quả (pred.json)! Hãy kiểm tra lại bước Predict.{Colors.ENDC}")
    else:
        print(f"\n{Colors.OKGREEN}[DONE] Đã đóng gói thành công {count_papers} bài báo.{Colors.ENDC}")
        print(f"-> Thư mục kết quả: {Colors.OKCYAN}{target_root}{Colors.ENDC}")
        print(f"-> Bạn hãy vào thư mục 'data', nén folder '{STUDENT_ID}' thành '{STUDENT_ID}.zip' để nộp.")


def main():
    total_start = time.time()

    print(f"{Colors.OKCYAN}")
    print(r"""
  ___  ___  ___ ___ _    ___ _  _ ___ 
 | _ \/ _ \| _ \_ _| |  |_ _| \| | __|
 |  _/ (_) |  _/| || |__ | || .` | _| 
 |_|  \___/|_| |___|____|___|_|\_|___|
    """)
    print(f"Automated Pipeline for Student: {STUDENT_ID}{Colors.ENDC}")
    print(f"Working Directory: {Path.cwd()}")

    # --- LIST CÁC BƯỚC THỰC HIỆN ---

    # B1: Parser (Tạo hierarchy.json và refs.bib)
    run_step("parser.py", "0.  Parsing Raw Data")

    # B2: Build Pairs (Tạo dataset CSV)
    run_step("build_pairs.py", "1.  Build Pairs Dataset")

    # B2.1: Create Auto Labels (Tạo file JSON label cho evaluation)
    run_step("create_auto_labels.py", "1..5.  Create Auto Labels")

    # B3: Feature Engineering (Trích xuất đặc trưng)
    run_step("feature_engineering.py", "2.  Feature Engineering")

    # B4: Training (Huấn luyện model)
    run_step("train_model.py", "3.  Train Model")

    # B5: Prediction (Dự đoán và tạo pred.json)
    run_step("predict.py", "4.  Predict (Inference)")

    # B6: Evaluation (Đánh giá MRR)
    run_step("evaluate_mrr.py", "5.  Evaluate Performance")

    # B7: Visualization (Vẽ biểu đồ)
    run_step("visualize_results.py", "6.  Visualize Results")

    # B7: Packaging (Đóng gói nộp bài)
    organize_submission()

    total_elapsed = time.time() - total_start
    print(f"\n{Colors.OKCYAN}{'=' * 60}")
    print(f" PIPELINE HOÀN TẤT THÀNH CÔNG!")
    print(f"  Tổng thời gian chạy: {total_elapsed:.2f} giây")
    print(f"{'=' * 60}{Colors.ENDC}")


if __name__ == "__main__":
    main()