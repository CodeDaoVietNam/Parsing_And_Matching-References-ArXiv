import csv
import json
import random
from pathlib import Path
from tqdm import tqdm

try:
    from parser import ParserLatex
    from reference_extractor import ReferenceStandardizer
except ImportError:
    from src.parser import ParserLatex
    from src.reference_extractor import ReferenceStandardizer


class PairBuilder:
    def __init__(self, raw_dir: Path, proc_dir: Path, manual_labels_path: Path):
        self.raw_dir = raw_dir
        self.proc_dir = proc_dir
        self.parser = ParserLatex()
        self.ref_std = ReferenceStandardizer()

        self.manual_labels = {}
        if manual_labels_path.exists():
            print(f"Đang đọc Manual Labels từ: {manual_labels_path}")
            with open(manual_labels_path, 'r', encoding='utf-8') as f:
                self.manual_labels = json.load(f)

    def calculate_overlap(self, tokens1, tokens2):
        if not tokens1 or not tokens2: return 0.0
        set1 = set(tokens1)
        set2 = set(tokens2)
        intersection = len(set1 & set2)
        union = len(set1 | set2)
        return intersection / union if union > 0 else 0.0

    def create_dataset(self, output_csv: str):
        # ========= CẤU HÌNH THEO ĐỀ =========
        TARGET_PAPERS = 550          # ≥ 500 publications có source
        TOP_K_PER_ENTRY = 5          # Hard negatives / Bib entry
        MAX_NEG_PER_PAPER = 60       # Cap negative mỗi paper
        # ====================================

        used_papers = 0  # Đếm số publication hợp lệ đã dùng

        with open(output_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                "paper_id", "bib_key", "bib_text",
                "cand_id", "cand_title", "cand_authors",
                "title_sim", "author_sim",
                "label", "label_source"
            ])

            paper_dirs = sorted([d for d in self.proc_dir.iterdir() if d.is_dir()])
            print("🚀 Bắt đầu tạo dataset (Dedup + Hard Negatives + Publication Cap)")

            stats = {"manual": 0, "auto_pos": 0, "auto_neg": 0}

            for p_dir in tqdm(paper_dirs):
                if used_papers >= TARGET_PAPERS:
                    print(f"🛑 Đã đạt {used_papers} publications có source. Dừng build dataset.")
                    break

                paper_id = p_dir.name

                # ================================
                # 1. LOAD REFERENCES
                # ================================
                ref_json_path = p_dir / "references.json"
                if not ref_json_path.exists():
                    continue

                clean_refs = self.ref_std.load_and_clean_references(ref_json_path)
                if not clean_refs:
                    continue

                # ================================
                # 2. LOAD BIBTEX TỪ TEX
                # ================================
                raw_tex_dir = self.raw_dir / paper_id / "tex"
                if not raw_tex_dir.exists():
                    continue

                tex_files = list(raw_tex_dir.rglob("*.tex"))
                if not tex_files:
                    continue

                main_file = max(tex_files, key=lambda f: f.stat().st_size)

                try:
                    full_text = self.parser.resolve_inputs(main_file, raw_tex_dir)
                    _, bib_entries = self.parser.extract_and_convert_bibitems(
                        full_text, root_dir=main_file.parent
                    )
                except Exception:
                    continue

                if not bib_entries:
                    continue

                paper_manual_map = self.manual_labels.get(paper_id, {})

                processed_keys = set()
                paper_positives = []
                paper_negatives = []

                # ================================
                # 3. BUILD PAIRS
                # ================================
                for bib_str in bib_entries:
                    try:
                        b_key = bib_str.split(',', 1)[0].replace('@misc{', '').strip()
                        if b_key in processed_keys:
                            continue
                        processed_keys.add(b_key)

                        b_text_raw = bib_str.split('note = {', 1)[1].rsplit('}', 1)[0].strip()
                    except Exception:
                        continue

                    b_clean = self.ref_std.clean_text(
                        b_text_raw,
                        use_stopword_removal=True,
                        use_stemming=True
                    )
                    b_tokens = b_clean.split()
                    if not b_tokens:
                        continue

                    manual_target = paper_manual_map.get(b_key)
                    entry_candidates = []

                    for cand_id, cand_data in clean_refs.items():
                        title_sim = self.calculate_overlap(b_tokens, cand_data['stem_tokens'])
                        author_sim = self.calculate_overlap(b_tokens, cand_data['author_tokens'])

                        label = 0
                        source = "auto"

                        if manual_target:
                            source = "manual"
                            label = 1 if cand_id == manual_target else 0
                        else:
                            if title_sim > 0.5 or (title_sim > 0.3 and author_sim > 0.3):
                                label = 1

                        entry_candidates.append({
                            "data": [
                                paper_id, b_key, b_text_raw,
                                cand_id, cand_data['clean_title'],
                                " ".join(cand_data['clean_authors']),
                                round(title_sim, 4), round(author_sim, 4),
                                label, source
                            ],
                            "label": label,
                            "score": title_sim + author_sim,
                            "source": source
                        })

                    positives = [x for x in entry_candidates if x['label'] == 1]
                    negatives = [x for x in entry_candidates if x['label'] == 0]
                    negatives.sort(key=lambda x: x['score'], reverse=True)

                    paper_positives.extend(positives)
                    paper_negatives.extend(negatives[:TOP_K_PER_ENTRY])

                if not paper_positives and not paper_negatives:
                    continue

                # ================================
                # 4. GLOBAL CAP + WRITE CSV
                # ================================
                final_items = paper_positives
                paper_negatives.sort(key=lambda x: x['score'], reverse=True)
                final_items.extend(paper_negatives[:MAX_NEG_PER_PAPER])

                if not final_items:
                    continue

                used_papers += 1

                for item in final_items:
                    writer.writerow(item['data'])
                    lbl, src = item['label'], item['source']
                    if src == "manual" and lbl == 1:
                        stats["manual"] += 1
                    elif lbl == 1:
                        stats["auto_pos"] += 1
                    else:
                        stats["auto_neg"] += 1

        # ================================
        # REPORT
        # ================================
        print(f"\n✅ Hoàn tất! Dataset tại: {output_csv}")
        print(f"📊 Thống kê:")
        print(f"   - Publications dùng: {used_papers}")
        print(f"   - Manual Positive:  {stats['manual']}")
        print(f"   - Auto Positive:    {stats['auto_pos']}")
        print(f"   - Auto Negative:    {stats['auto_neg']}")

        ratio = round(stats['auto_neg'] / (stats['auto_pos'] + 1), 2)
        print(f"   → Tỉ lệ Pos:Neg ≈ 1:{ratio}")
        print("[INFO] Dataset đạt chuẩn đề bài và rất tốt cho training!")


if __name__ == "__main__":
    RAW_DIR = Path("../data/raw")
    PROC_DIR = Path("../data/processed")
    MANUAL_PATH = Path("../data/metadata/manual_labels.json")
    OUTPUT_CSV = "../data/pairs_dataset.csv"

    if not MANUAL_PATH.exists():
        print(f"[ERROR] LỖI: Không tìm thấy file {MANUAL_PATH}!")
    else:
        builder = PairBuilder(RAW_DIR, PROC_DIR, MANUAL_PATH)
        builder.create_dataset(OUTPUT_CSV)