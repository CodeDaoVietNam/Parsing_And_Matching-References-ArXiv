import json
from pathlib import Path

# Import class Parser và ReferenceStandardizer
try:
    from parser import ParserLatex
    from reference_extractor import ReferenceStandardizer
except ImportError:
    from src.parser import ParserLatex
    from src.reference_extractor import ReferenceStandardizer

def print_labeling_helper(paper_id):
    # Cấu hình đường dẫn
    # Lưu ý: Điều chỉnh "../data/raw" tùy thuộc vào vị trí bạn chạy lệnh
    raw_dir = Path("../data/raw") / paper_id / "tex"
    proc_dir = Path("../data/processed") / paper_id

    # 1. Load References (Target)
    ref_std = ReferenceStandardizer()
    ref_path = proc_dir / "references.json"

    if not ref_path.exists():
        print(f"❌ Không tìm thấy references.json tại {ref_path}")
        return

    clean_refs = ref_std.load_and_clean_references(ref_path)

    # 2. Load BibTeX (Source)
    parser = ParserLatex()

    if not raw_dir.exists():
        print(f"❌ Thư mục Tex không tồn tại: {raw_dir}")
        return

    tex_files = list(raw_dir.rglob("*.tex"))
    if not tex_files:
        print("❌ Không tìm thấy file .tex nào")
        return

    # Tìm file main (file lớn nhất)
    main_file = max(tex_files, key=lambda f: f.stat().st_size)

    # Resolve inputs (gộp file)
    full_text = parser.resolve_inputs(main_file, raw_dir)

    # --- SỬA LỖI QUAN TRỌNG TẠI ĐÂY ---
    # Truyền thêm root_dir=raw_dir để parser tìm file .bbl nếu trong text không có bib
    _, bib_entries = parser.extract_and_convert_bibitems(full_text, root_dir=main_file.parent)
    # ----------------------------------

    print(f"\n{'=' * 80}")
    print(f"HỖ TRỢ GÁN NHÃN CHO BÀI BÁO: {paper_id}")
    print(f"{'=' * 80}\n")

    # In danh sách BibTeX (Source)
    print(f"--- DANH SÁCH BIBTEX (SOURCE) ---")
    if not bib_entries:
        print("⚠️ Vẫn không tìm thấy BibTeX nào! (Kiểm tra lại xem folder có file .bbl không)")

    bib_data = []
    for i, bib in enumerate(bib_entries):
        try:
            # Cắt chuỗi để lấy Key và Text hiển thị cho gọn
            key = bib.split(',', 1)[0].replace('@misc{', '').strip()
            # Lấy nội dung trong note={...}
            text_part = bib.split('note = {', 1)[1]
            # Xử lý cắt đuôi ngoặc nhọn đóng
            text = text_part.rsplit('}', 1)[0].strip()
            # Cắt ngắn để in ra màn hình
            display_text = text[:100].replace('\n', ' ')

            bib_data.append((key, text))
            print(f"[{i}] Key: {key:<25} | Text: {display_text}...")
        except Exception as e:
            # Fallback nếu format lạ
            print(f"[{i}] (Lỗi hiển thị format): {bib[:50]}...")

    print(f"\n--- DANH SÁCH REFERENCES (TARGET - ỨNG VIÊN) ---")
    # In ra danh sách candidates
    # Sắp xếp theo ID để dễ nhìn
    for arxiv_id, data in sorted(clean_refs.items()):
        title = data['clean_title'][:80]
        # In thêm Author đầu tiên để dễ nhận diện
        first_author = data['clean_authors'][0] if data['clean_authors'] else "No Author"
        print(f"ID: {arxiv_id:<15} | {title}... ({first_author})")

if __name__ == "__main__":
    # Thay ID bài báo bạn muốn gán nhãn vào đây
    # Hãy thử bài 2406-14368 hoặc 2406-14361 lại sau khi sửa
    target_paper = "2406-14400"
    print_labeling_helper(target_paper)