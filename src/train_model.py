import pandas as pd
import numpy as np
import pickle
import random
import json
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, average_precision_score, confusion_matrix
from typing import Tuple, Dict, List


class ModelTrainer:
    def __init__(self, feature_file: Path):
        self.feature_file = feature_file
        self.model = RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            random_state=42,
            class_weight='balanced',
            n_jobs=-1
        )

        # Lưu thông tin quan trọng cho evaluation sau này
        self.test_info = {
            "manual_test_paper": None,  # ID của manual paper trong Test Set
            "auto_test_paper": None,  # ID của auto paper trong Test Set
            "manual_val_paper": None,  # ID của manual paper trong Val Set
            "auto_val_paper": None  # ID của auto paper trong Val Set
        }

    def load_and_split_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Chia dữ liệu ĐÚNG theo yêu cầu + ƯU TIÊN bài nhiều dữ liệu làm Test:
        - Test: 1 Manual paper (Ưu tiên 2406-14395) + 1 Auto paper
        - Val: 1 Manual paper + 1 Auto paper
        - Train: Còn lại
        """
        print(f"Đang tải dữ liệu từ {self.feature_file}...")
        df = pd.read_csv(self.feature_file)

        # 1. Phân loại Manual vs Auto papers
        manual_flags = df.groupby('paper_id')['label_source'].apply(
            lambda x: (x == 'manual').any()
        )
        manual_papers = manual_flags[manual_flags].index.tolist()
        auto_papers = manual_flags[~manual_flags].index.tolist()

        print(f"   - Manual papers: {len(manual_papers)}")
        print(f"   - Auto papers: {len(auto_papers)}")

        # Kiểm tra điều kiện tối thiểu
        if len(manual_papers) < 2:
            print("[ERROR] CẢNH BÁO: Không đủ 2 manual papers cho Test và Val!")

        # Shuffle để ngẫu nhiên hóa (cho các phần còn lại)
        random.seed(42)
        random.shuffle(manual_papers)
        random.shuffle(auto_papers)

        # 2. Chia theo ĐÚNG yêu cầu
        test_ids = []
        val_ids = []

        # --- [FIX QUAN TRỌNG] CHỌN TEST SET ---
        # Mục tiêu: Ép bài 2406-14395 (nhiều dữ liệu nhất) vào Test Set
        TARGET_MANUAL_TEST = "2406-14395"
        
        # Xử lý Manual Test
        manual_test = None
        if TARGET_MANUAL_TEST in manual_papers:
            manual_test = TARGET_MANUAL_TEST
            manual_papers.remove(TARGET_MANUAL_TEST) # Xóa khỏi danh sách để không lặp
            print(f"   + Đã chọn bài Manual nhiều dữ liệu nhất làm Test: {manual_test}")
        elif manual_papers:
            manual_test = manual_papers.pop(0) # Fallback nếu không tìm thấy bài kia
            print(f"   [WARNING] Không thấy bài {TARGET_MANUAL_TEST}, chọn ngẫu nhiên: {manual_test}")

        if manual_test:
            test_ids.append(manual_test)
            self.test_info["manual_test_paper"] = manual_test

        # Xử lý Auto Test (Lấy ngẫu nhiên)
        if auto_papers:
            auto_test = auto_papers.pop(0)
            test_ids.append(auto_test)
            self.test_info["auto_test_paper"] = auto_test
            print(f"   + Auto Test Paper: {auto_test}")

        # --- CHỌN VALIDATION SET ---
        if manual_papers:
            manual_val = manual_papers.pop(0)
            val_ids.append(manual_val)
            self.test_info["manual_val_paper"] = manual_val
            print(f"   + Manual Val Paper: {manual_val}")

        if auto_papers:
            auto_val = auto_papers.pop(0)
            val_ids.append(auto_val)
            self.test_info["auto_val_paper"] = auto_val
            print(f"   + Auto Val Paper: {auto_val}")

        # --- TRAIN SET ---
        train_ids = manual_papers + auto_papers

        # 3. Tạo split map
        split_map = {}
        for pid in train_ids:
            split_map[pid] = "train"
        for pid in val_ids:
            split_map[pid] = "val"
        for pid in test_ids:
            split_map[pid] = "test"

        # Lưu split.json
        with open("../data/metadata/split.json", "w", encoding='utf-8') as f:
            json.dump(split_map, f, indent=4)

        # Lưu thêm test_info để dùng cho MRR evaluation
        with open("../data/metadata/test_info.json", "w", encoding='utf-8') as f:
            json.dump(self.test_info, f, indent=4)

        print("\n[DONE] Đã lưu thông tin chia tập:")
        print(f"   - split.json: mapping tất cả papers")
        print(f"   - test_info.json: thông tin manual/auto papers trong Test/Val")

        print("\n[INFO] THÔNG TIN CHIA TẬP DỮ LIỆU:")
        print(f"  Test Set (2 papers):")
        if self.test_info["manual_test_paper"]:
            print(f"    • Manual: {self.test_info['manual_test_paper']}")
        if self.test_info["auto_test_paper"]:
            print(f"    • Auto: {self.test_info['auto_test_paper']}")

        print(f"  Val Set (2 papers):")
        if self.test_info["manual_val_paper"]:
            print(f"    • Manual: {self.test_info['manual_val_paper']}")
        if self.test_info["auto_val_paper"]:
            print(f"    • Auto: {self.test_info['auto_val_paper']}")

        print(f"  Train Set: {len(train_ids)} papers")

        # 4. Tạo DataFrames
        train_df = df[df['paper_id'].isin(train_ids)]
        val_df = df[df['paper_id'].isin(val_ids)]
        test_df = df[df['paper_id'].isin(test_ids)]

        # Thêm cột partition để tiện theo dõi
        df['partition'] = df['paper_id'].map(split_map)
        df.to_csv("../data/results/dataset_with_partitions.csv", index=False)

        return train_df, val_df, test_df

    def get_X_y(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
        """Lấy features và labels - TỰ ĐỘNG LẤY TẤT CẢ FEATURE SỐ"""

        # Danh sách các cột KHÔNG PHẢI là feature (cần loại bỏ)
        exclude_cols = [
            'paper_id', 'bib_key', 'cand_id',
            'label', 'label_source', 'partition',
            'bib_text', 'cand_title', 'cand_authors'
        ]

        # Lấy tất cả các cột còn lại trong DataFrame (đây là các feature)
        cols_to_use = [c for c in df.columns if c not in exclude_cols]

        # [FIX] Ép kiểu về numeric để đảm bảo nhận diện đúng
        for col in cols_to_use:
            try:
                df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
            except:
                pass

        # Lọc chỉ lấy các cột dữ liệu số (để an toàn)
        numeric_cols = df[cols_to_use].select_dtypes(include=[np.number]).columns.tolist()

        if not numeric_cols:
            print("[ERROR] LỖI: Không tìm thấy feature columns nào!")
            print(f"Columns available: {df.columns.tolist()}")
            return pd.DataFrame(), pd.Series(), []

        print(f"[DONE] Đã tìm thấy {len(numeric_cols)} features để train.")
        # print(f"List: {numeric_cols}")

        X = df[numeric_cols].fillna(0)
        y = df['label']

        return X, y, numeric_cols
    def evaluate_partition(self, df: pd.DataFrame, set_name: str = "Test") -> Dict:
        """Đánh giá trên một partition với metrics chi tiết"""
        if len(df) == 0:
            print(f"{set_name} set trống!")
            return {}

        X, y, features = self.get_X_y(df)

        if len(X) == 0 or len(y) == 0:
            print(f"Không có dữ liệu để đánh giá {set_name} set")
            return {}

        y_pred = self.model.predict(X)
        y_prob = self.model.predict_proba(X)[:, 1]

        print(f"\n{'=' * 50}")
        print(f"ĐÁNH GIÁ TRÊN TẬP: {set_name.upper()}")
        print(f"{'=' * 50}")
        print(f"Số lượng mẫu: {len(df)}")
        print(f"Số positive (Match): {sum(y == 1)}")
        print(f"Số negative (Non-Match): {sum(y == 0)}")

        # Classification Report
        print("\n📈 Classification Report:")
        print(classification_report(y, y_pred,
                                    target_names=['Non-Match', 'Match'],
                                    digits=4,
                                    zero_division=0))

        # AUC và MAP
        try:
            auc = roc_auc_score(y, y_prob)
            ap = average_precision_score(y, y_prob)
            print(f"[INFO] AUC-ROC: {auc:.4f}")
            print(f"[INFO] MAP (Average Precision): {ap:.4f}")
        except Exception as e:
            print(f"[WARNING] Không thể tính AUC/MAP: {e}")

        # Confusion Matrix
        cm = confusion_matrix(y, y_pred)
        print(f"\n📋 Confusion Matrix:")
        print(f"          Predicted")
        print(f"          Neg  Pos")
        print(f"Actual Neg {cm[0, 0]:4d} {cm[0, 1]:4d}")
        print(f"       Pos {cm[1, 0]:4d} {cm[1, 1]:4d}")

        # Tính Precision@K cho ranking (quan trọng cho MRR)
        if sum(y == 1) > 0:
            # Sắp xếp theo probability giảm dần
            sorted_indices = np.argsort(-y_prob)
            sorted_y = y.iloc[sorted_indices].values

            # Precision@5, @10, @20
            for k in [5, 10, 20, 50]:
                if len(sorted_y) >= k:
                    precision_at_k = sum(sorted_y[:k]) / k
                    print(f"🎯 Precision@{k}: {precision_at_k:.4f}")

        results = {
            "num_samples": len(df),
            "num_positives": int(sum(y == 1)),
            "num_negatives": int(sum(y == 0)),
            "accuracy": float(np.mean(y_pred == y)),
            "precision": float(classification_report(y, y_pred, output_dict=True)['1']['precision']),
            "recall": float(classification_report(y, y_pred, output_dict=True)['1']['recall']),
            "f1": float(classification_report(y, y_pred, output_dict=True)['1']['f1-score'])
        }

        return results

    def evaluate_manual_vs_auto(self, df: pd.DataFrame, set_name: str):
        """Đánh giá riêng biệt manual vs auto papers trong một partition"""
        print(f"\n{'=' * 60}")
        print(f"PHÂN TÍCH CHI TIẾT: {set_name.upper()} SET")
        print(f"{'=' * 60}")

        # Phân loại manual vs auto samples
        manual_samples = df[df['label_source'] == 'manual']
        auto_samples = df[df['label_source'] == 'auto']

        print(f"Manual samples: {len(manual_samples)}")
        print(f"Auto samples: {len(auto_samples)}")

        if len(manual_samples) > 0:
            print("\n[INFO] Manual Samples Evaluation:")
            self.evaluate_partition(manual_samples, f"{set_name} (Manual)")

        if len(auto_samples) > 0:
            print("\n[INFO] Auto Samples Evaluation:")
            self.evaluate_partition(auto_samples, f"{set_name} (Auto)")

    def run(self):
        """Chạy toàn bộ quy trình training và evaluation"""
        print(" BẮT ĐẦU QUÁ TRÌNH TRAINING")
        print("=" * 60)

        # 1. Load và chia dữ liệu
        train_df, val_df, test_df = self.load_and_split_data()

        # 2. Training
        X_train, y_train, features = self.get_X_y(train_df)

        if len(X_train) == 0:
            print("[ERROR] Không có dữ liệu training!")
            return

        print(f"\n... Đang huấn luyện mô hình...")
        print(f"   - Training samples: {len(X_train)}")
        print(f"   - Features: {features}")

        self.model.fit(X_train, y_train)

        # 3. Evaluation chi tiết
        print("\n" + "=" * 60)
        print("ĐÁNH GIÁ MODEL")
        print("=" * 60)

        # Validation Set
        self.evaluate_partition(val_df, "Validation")
        self.evaluate_manual_vs_auto(val_df, "Validation")

        # Test Set
        self.evaluate_partition(test_df, "Test")
        self.evaluate_manual_vs_auto(test_df, "Test")

        # 4. Feature Importance
        print("\n" + "=" * 60)
        print("FEATURE IMPORTANCE")
        print("=" * 60)

        importances = self.model.feature_importances_
        indices = np.argsort(importances)[::-1]

        importance_dict = {}
        print(f"{'Rank':<5} {'Feature':<20} {'Importance':<10}")
        print("-" * 40)
        for rank, idx in enumerate(indices, 1):
            feat_name = features[idx]
            imp_score = importances[idx]
            importance_dict[feat_name] = float(imp_score)
            print(f"{rank:<5} {feat_name:<20} {imp_score:<10.4f}")

        # 5. Save model và kết quả
        print("\n" + "=" * 60)
        print("LƯU KẾT QUẢ")
        print("=" * 60)

        # Save model
        model_path = "../data/models/matcher_model.pkl"
        with open(model_path, "wb") as f:
            pickle.dump(self.model, f)
        print(f"[DONE] Đã lưu model tại: {model_path}")

        # Save training results
        results = {
            "features_used": features,
            "feature_importance": importance_dict,
            "test_set_info": self.test_info,
            "model_params": {
                "n_estimators": self.model.n_estimators,
                "max_depth": self.model.max_depth,
                "random_state": self.model.random_state
            }
        }

        with open("../data/results/training_results.json", "w", encoding='utf-8') as f:
            json.dump(results, f, indent=4)

        print(f"[DONE] Đã lưu kết quả training tại: training_results.json")

        # 6. Hướng dẫn tiếp theo
        print("\n" + "=" * 60)
        print("HƯỚNG DẪN TIẾP THEO")
        print("=" * 60)
        print("[NOTE] Để tính MRR trên Test Set:")
        print(f"   1. Manual test paper: {self.test_info.get('manual_test_paper', 'N/A')}")
        print(f"   2. Auto test paper: {self.test_info.get('auto_test_paper', 'N/A')}")
        print(f"   → MRR sẽ chỉ tính trên manual test paper")
        print("\n[NOTE] Chạy prediction:")
        print("   python predict.py")
        print("\n[NOTE] Chạy MRR evaluation:")
        print("   python evaluate_mrr.py")


if __name__ == "__main__":
    FEATURE_FILE = Path("../data/features_dataset.csv")

    if not FEATURE_FILE.exists():
        print(f"[ERROR] Không tìm thấy file: {FEATURE_FILE}")
        print("   Hãy chạy feature_engineering.py trước!")
    else:
        trainer = ModelTrainer(FEATURE_FILE)
        trainer.run()