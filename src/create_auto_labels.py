import json
import pandas as pd
from pathlib import Path


def create_auto_labels():
    """Tạo auto_labels.json từ pairs_dataset.csv"""
    csv_file = Path("../data/pairs_dataset.csv")
    if not csv_file.exists():
        print("❌ Không tìm thấy pairs_dataset.csv")
        return

    df = pd.read_csv(csv_file)

    # Chỉ lấy auto labels
    auto_df = df[df['label_source'] == 'auto']

    # Nhóm theo paper_id và tạo mapping
    auto_labels = {}
    for paper_id, group in auto_df.groupby('paper_id'):
        # Chỉ lấy positive pairs (label == 1)
        positive_pairs = group[group['label'] == 1]

        if not positive_pairs.empty:
            mapping = {}
            for _, row in positive_pairs.iterrows():
                mapping[row['bib_key']] = row['cand_id']

            if mapping:  # Chỉ thêm nếu có ít nhất một mapping
                auto_labels[paper_id] = mapping

    # Lưu file
    output_file = Path("../data/metadata/auto_labels.json")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(auto_labels, f, indent=4)

    print(f"✅ Đã tạo auto_labels.json với {len(auto_labels)} papers")
    print(f"   Total mappings: {sum(len(v) for v in auto_labels.values())}")


if __name__ == "__main__":
    create_auto_labels()