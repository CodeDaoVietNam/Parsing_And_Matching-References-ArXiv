import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple
from tabulate import tabulate  # For beautiful tables


class MRREvaluator:
    """Đánh giá MRR với phân tích Manual vs Auto Test Papers"""

    def __init__(self, proc_dir: Path, manual_labels_path: Path,
                 test_info_path: Path = None, split_path: Path = None,
                 auto_labels_path: Path = None):

        self.proc_dir = proc_dir
        self.manual_labels_path = manual_labels_path

        # Load các file config
        self.test_info_path = test_info_path or Path("test_info.json")
        self.split_path = split_path or Path("split.json")
        self.auto_labels_path = auto_labels_path or Path("auto_labels.json")

        # Load dữ liệu
        self.test_info = self._load_test_info()
        self.manual_labels = self._load_manual_labels()
        self.auto_labels = self._load_auto_labels() if self.auto_labels_path.exists() else {}
        self.split_map = self._load_split_map()

        print("[DONE] MRR Evaluator initialized")

    def _load_test_info(self) -> Dict:
        """Load test_info.json"""
        if not self.test_info_path.exists():
            print(f"[WARNING] Không tìm thấy {self.test_info_path}")
            return {}

        with open(self.test_info_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        print("📋 TEST SET CONFIGURATION:")
        print(f"   • Manual test paper: {data.get('manual_test_paper', 'N/A')}")
        print(f"   • Auto test paper: {data.get('auto_test_paper', 'N/A')}")
        print(f"   • Manual val paper: {data.get('manual_val_paper', 'N/A')}")
        print(f"   • Auto val paper: {data.get('auto_val_paper', 'N/A')}")

        return data

    def _load_manual_labels(self) -> Dict:
        """Load manual labels"""
        if not self.manual_labels_path.exists():
            print(f"[ERROR] Không tìm thấy {self.manual_labels_path}")
            return {}

        with open(self.manual_labels_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        print(f"[INFO] Manual labels: {len(data)} papers")
        return data

    def _load_auto_labels(self) -> Dict:
        """Load auto labels (nếu có)"""
        if not self.auto_labels_path.exists():
            print(f"[WARNING] Không tìm thấy auto labels: {self.auto_labels_path}")
            return {}

        with open(self.auto_labels_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        print(f"[INFO] Auto labels: {len(data)} papers")
        return data

    def _load_split_map(self) -> Dict:
        """Load split map"""
        if not self.split_path.exists():
            print(f"[WARNING] Không tìm thấy {self.split_path}")
            return {}

        with open(self.split_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # Thống kê split
        test_papers = [pid for pid, p in data.items() if p == "test"]
        val_papers = [pid for pid, p in data.items() if p == "val"]
        train_papers = [pid for pid, p in data.items() if p == "train"]

        print(f"📈 DATA SPLIT STATISTICS:")
        print(f"   • Train: {len(train_papers)} papers")
        print(f"   • Validation: {len(val_papers)} papers")
        print(f"   • Test: {len(test_papers)} papers")

        return data

    def get_ground_truth_for_paper(self, paper_id: str) -> Dict:
        """Lấy ground truth cho một paper (ưu tiên manual, sau đó auto)"""
        if paper_id in self.manual_labels:
            return self.manual_labels[paper_id]
        elif paper_id in self.auto_labels:
            return self.auto_labels[paper_id]
        else:
            return {}

    def evaluate_single_paper(self, paper_id: str, paper_type: str = "unknown") -> Dict:
        """Đánh giá MRR cho một paper"""
        print(f"\n🔍 Evaluating {paper_type.upper()} paper: {paper_id}")

        # Lấy ground truth
        ground_truth = self.get_ground_truth_for_paper(paper_id)

        if not ground_truth:
            print(f"   [WARNING] No ground truth found for {paper_id}")
            return {
                "paper_id": paper_id,
                "paper_type": paper_type,
                "status": "no_ground_truth",
                "mrr": 0.0,
                "recall_at_5": 0.0,
                "found_count": 0,
                "total_queries": 0,
                "rank_distribution": {},
                "details": []
            }

        # Kiểm tra file predictions
        pred_file = self.proc_dir / paper_id / "pred.json"
        if not pred_file.exists():
            print(f"   [ERROR] No predictions found for {paper_id}")
            return {
                "paper_id": paper_id,
                "paper_type": paper_type,
                "status": "no_predictions",
                "mrr": 0.0,
                "recall_at_5": 0.0,
                "found_count": 0,
                "total_queries": 0,
                "rank_distribution": {},
                "details": []
            }

        # Load predictions
        try:
            with open(pred_file, 'r', encoding='utf-8') as f:
                pred_data = json.load(f)
        except Exception as e:
            print(f"   [ERROR] Error reading predictions: {e}")
            return {
                "paper_id": paper_id,
                "paper_type": paper_type,
                "status": "prediction_error",
                "mrr": 0.0,
                "recall_at_5": 0.0,
                "found_count": 0,
                "total_queries": 0,
                "rank_distribution": {},
                "details": []
            }

        predictions = pred_data.get("prediction", {})

        if not predictions:
            print(f"   [WARNING] Empty predictions for {paper_id}")
            return {
                "paper_id": paper_id,
                "paper_type": paper_type,
                "status": "empty_predictions",
                "mrr": 0.0,
                "recall_at_5": 0.0,
                "found_count": 0,
                "total_queries": 0,
                "rank_distribution": {},
                "details": []
            }

        print(f"   • Ground truth entries: {len(ground_truth)}")
        print(f"   • Prediction entries: {len(predictions)}")

        # Tính MRR
        reciprocal_ranks = []
        found_count = 0
        rank_distribution = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0, ">5": 0}
        
        # [UPDATED] Chỉ xét những bib_key có trong predictions (theo yêu cầu mới)
        valid_queries_count = 0

        for bib_key, true_arxiv_id in ground_truth.items():
            # Nếu key không tồn tại trong file dự đoán -> Bỏ qua (đúng ý thầy: "không cần tính MRR")
            if bib_key not in predictions:
                continue

            valid_queries_count += 1
            candidates = predictions.get(bib_key, [])

            if not candidates:
                reciprocal_rank = 0.0
                rank_distribution[">5"] += 1
            else:
                # Tìm rank của correct match (1-based)
                rank = None
                for i, cand in enumerate(candidates, 1):
                    if cand == true_arxiv_id:
                        rank = i
                        break

                if rank is not None:
                    reciprocal_rank = 1.0 / rank
                    found_count += 1
                    if rank <= 5:
                        rank_distribution[rank] += 1
                    else:
                        rank_distribution[">5"] += 1
                else:
                    reciprocal_rank = 0.0
                    rank_distribution[">5"] += 1

            reciprocal_ranks.append(reciprocal_rank)
            
        # Kiểm tra ngưỡng valid match < 20 (theo yêu cầu thầy)
        if valid_queries_count < 20 and paper_type != "auto":
             print(f"   [WARNING] Paper {paper_id} has only {valid_queries_count} valid entries (< 20). Report logic might consider this invalid.")

        # Tính metrics
        mrr = np.mean(reciprocal_ranks) if reciprocal_ranks else 0.0
        # Mẫu số bây giờ là valid_queries_count thay vì len(ground_truth)
        recall_at_5 = found_count / valid_queries_count if valid_queries_count > 0 else 0.0

        print(f"   • Valid Eval Entries: {valid_queries_count}/{len(ground_truth)} (Filtered missing)")
        print(f"   • Found in top 5: {found_count}/{valid_queries_count}")
        print(f"   • MRR: {mrr:.4f}")
        print(f"   • Recall@5: {recall_at_5:.2%}")

        # In rank distribution
        print(f"   • Rank distribution:")
        for rank, count in rank_distribution.items():
            if count > 0:
                percentage = count / valid_queries_count * 100 if valid_queries_count > 0 else 0
                bar = "█" * int(percentage / 5)
                print(f"     Rank {rank}: {count:2d} {bar} ({percentage:.1f}%)")

        return {
            "paper_id": paper_id,
            "paper_type": paper_type,
            "status": "success",
            "mrr": float(mrr),
            "recall_at_5": float(recall_at_5),
            "found_count": found_count,
            "total_queries": valid_queries_count,
            "rank_distribution": rank_distribution,
            "details": []  # Giảm kích thước output
        }

    def evaluate_test_set(self) -> Dict:
        """Đánh giá toàn bộ Test Set với phân tích chi tiết"""
        print("\n" + "=" * 80)
        print("[INFO] COMPREHENSIVE TEST SET EVALUATION")
        print("=" * 80)

        # Lấy test papers từ split
        test_papers = [pid for pid, p in self.split_map.items() if p == "test"]

        if not test_papers:
            print("[ERROR] No papers found in Test Set!")
            return {}

        print(f"Test papers from split: {test_papers}")

        # Phân loại theo test_info
        manual_test_paper = self.test_info.get("manual_test_paper")
        auto_test_paper = self.test_info.get("auto_test_paper")

        results = {}

        # Đánh giá manual test paper
        if manual_test_paper and manual_test_paper in test_papers:
            manual_result = self.evaluate_single_paper(manual_test_paper, "manual")
            results["manual"] = manual_result

        # Đánh giá auto test paper
        if auto_test_paper and auto_test_paper in test_papers:
            auto_result = self.evaluate_single_paper(auto_test_paper, "auto")
            results["auto"] = auto_result

        # Đánh giá các test papers khác (nếu có)
        other_test_papers = [p for p in test_papers
                             if p not in [manual_test_paper, auto_test_paper]]

        if other_test_papers:
            print(f"\n🔍 Other test papers: {other_test_papers}")
            other_results = []
            for paper_id in other_test_papers:
                result = self.evaluate_single_paper(paper_id, "other")
                other_results.append(result)

            if other_results:
                results["other"] = other_results

        # Tạo báo cáo so sánh
        if "manual" in results and "auto" in results:
            self._print_comparison_table(results["manual"], results["auto"])

        # Tính overall MRR cho test set
        self._calculate_overall_test_mrr(results)

        return results

    def _print_comparison_table(self, manual_result: Dict, auto_result: Dict):
        """In bảng so sánh Manual vs Auto"""
        print("\n" + "=" * 80)
        print("📈 COMPARISON: MANUAL vs AUTO TEST PAPERS")
        print("=" * 80)

        # Tạo table data
        table_data = []

        # Metrics comparison
        metrics = [
            ("MRR", manual_result["mrr"], auto_result["mrr"]),
            ("Recall@5", manual_result["recall_at_5"], auto_result["recall_at_5"]),
            ("Found/Total",
             f"{manual_result['found_count']}/{manual_result['total_queries']}",
             f"{auto_result['found_count']}/{auto_result['total_queries']}")
        ]

        for metric, manual_val, auto_val in metrics:
            if isinstance(manual_val, float) and isinstance(auto_val, float):
                diff = manual_val - auto_val
                diff_percent = (diff / auto_val * 100) if auto_val > 0 else 0
                diff_str = f"{diff:+.4f} ({diff_percent:+.1f}%)"
                table_data.append([metric, f"{manual_val:.4f}", f"{auto_val:.4f}", diff_str])
            else:
                table_data.append([metric, str(manual_val), str(auto_val), "N/A"])

        # Print table
        headers = ["Metric", "Manual Paper", "Auto Paper", "Difference"]
        print(tabulate(table_data, headers=headers, tablefmt="grid"))

        # Analysis
        mrr_diff = manual_result["mrr"] - auto_result["mrr"]

        print("\n📝 ANALYSIS:")
        if abs(mrr_diff) < 0.05:
            print("   [DONE] Model performs similarly on both manual and auto papers")
            print("   → Good generalization capability")
        elif mrr_diff > 0.1:
            print("   [WARNING] Model performs significantly better on manual paper")
            print("   → Possible overfitting to manual labels")
            print("   → Auto labels may be noisy")
        elif mrr_diff < -0.1:
            print("   [WARNING] Model performs better on auto paper")
            print("   → Manual labels may have issues")
            print("   → Model may be biased toward auto patterns")
        else:
            print("   [INFO] Slight performance difference between paper types")
            print(f"   → Manual paper MRR: {manual_result['mrr']:.4f}")
            print(f"   → Auto paper MRR: {auto_result['mrr']:.4f}")

        print("=" * 80)

    def _calculate_overall_test_mrr(self, results: Dict):
        """Tính overall MRR cho toàn bộ Test Set"""
        print("\n" + "=" * 80)
        print("[INFO] OVERALL TEST SET PERFORMANCE")
        print("=" * 80)

        all_reciprocal_ranks = []
        total_found = 0
        total_queries = 0

        # Thu thập dữ liệu từ tất cả results
        for key, result in results.items():
            if isinstance(result, dict) and result.get("status") == "success":
                # Tính từ rank distribution
                rank_dist = result.get("rank_distribution", {})
                for rank, count in rank_dist.items():
                    if isinstance(rank, int) and 1 <= rank <= 5:
                        for _ in range(count):
                            all_reciprocal_ranks.append(1.0 / rank)
                    elif rank == ">5":
                        for _ in range(count):
                            all_reciprocal_ranks.append(0.0)

                total_found += result.get("found_count", 0)
                total_queries += result.get("total_queries", 0)

        if not all_reciprocal_ranks:
            print("[ERROR] No valid evaluation results!")
            return

        # Tính metrics
        overall_mrr = np.mean(all_reciprocal_ranks)
        overall_recall = total_found / total_queries if total_queries > 0 else 0

        print(f"📈 OVERALL METRICS:")
        print(f"   • Mean Reciprocal Rank (MRR): {overall_mrr:.4f}")
        print(f"   • Recall@5: {overall_recall:.2%}")
        print(f"   • Total queries: {total_queries}")
        print(f"   • Found in top 5: {total_found}")

        # Đánh giá chất lượng
        print(f"\n🎯 QUALITY ASSESSMENT:")
        if overall_mrr >= 0.8:
            print("   🏆 EXCELLENT: Model shows strong matching capability")
            print("   → Ready for production use")
        elif overall_mrr >= 0.6:
            print("   [DONE] GOOD: Model performs well")
            print("   → Suitable for most applications")
        elif overall_mrr >= 0.4:
            print("   [WARNING] FAIR: Model needs improvement")
            print("   → Consider feature engineering or more data")
        else:
            print("   [ERROR] POOR: Model requires significant improvement")
            print("   → Review feature selection and model architecture")

        print("=" * 80)

    def save_evaluation_report(self, results: Dict, output_path: Path = None):
        """Lưu báo cáo đánh giá"""
        if not results:
            print("[ERROR] No results to save")
            return

        output_path = output_path or Path("../data/results/mrr_evaluation_report.json")

        report = {
            "evaluation_date": str(pd.Timestamp.now()),
            "test_set_configuration": self.test_info,
            "evaluation_results": results,
            "summary": self._create_summary(results)
        }

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=4, ensure_ascii=False)

        print(f"\n💾 Evaluation report saved to: {output_path}")

    def _create_summary(self, results: Dict) -> Dict:
        """Tạo summary cho report"""
        summary = {
            "manual_test_paper": None,
            "auto_test_paper": None,
            "manual_mrr": 0.0,
            "auto_mrr": 0.0,
            "overall_mrr": 0.0,
            "assessment": ""
        }

        # Extract manual result
        if "manual" in results and results["manual"]["status"] == "success":
            summary["manual_test_paper"] = results["manual"]["paper_id"]
            summary["manual_mrr"] = results["manual"]["mrr"]

        # Extract auto result
        if "auto" in results and results["auto"]["status"] == "success":
            summary["auto_test_paper"] = results["auto"]["paper_id"]
            summary["auto_mrr"] = results["auto"]["mrr"]

        # Calculate overall
        mrr_values = []
        for key, result in results.items():
            if isinstance(result, dict) and result.get("status") == "success":
                mrr_values.append(result["mrr"])

        if mrr_values:
            summary["overall_mrr"] = float(np.mean(mrr_values))

        # Assessment
        if summary["overall_mrr"] >= 0.7:
            summary["assessment"] = "Model performs well and is ready for use"
        elif summary["overall_mrr"] >= 0.5:
            summary["assessment"] = "Model shows acceptable performance"
        else:
            summary["assessment"] = "Model needs improvement"

        return summary


def main():
    """Main function"""
    print("=" * 80)
    print(" MRR EVALUATION PIPELINE")
    print("=" * 80)

    # Đường dẫn
    PROC_DIR = Path("../data/processed")
    MANUAL_FILE = Path("../data/metadata/manual_labels.json")
    TEST_INFO_FILE = Path("../data/metadata/test_info.json")
    SPLIT_FILE = Path("../data/metadata/split.json")
    AUTO_FILE = Path("../data/metadata/auto_labels.json")  # Tạo từ build_pairs.py
    REPORT_FILE = Path("../data/results/mrr_evaluation_report.json")

    # Kiểm tra
    if not PROC_DIR.exists():
        print(f"[ERROR] Thư mục không tồn tại: {PROC_DIR}")
        return

    if not MANUAL_FILE.exists():
        print(f"[ERROR] File không tồn tại: {MANUAL_FILE}")
        return

    print("📁 FILES:")
    print(f"   • Processed data: {PROC_DIR}")
    print(f"   • Manual labels: {MANUAL_FILE} {'+' if MANUAL_FILE.exists() else 'x'}")
    print(f"   • Test info: {TEST_INFO_FILE} {'+' if TEST_INFO_FILE.exists() else 'x'}")
    print(f"   • Split file: {SPLIT_FILE} {'+' if SPLIT_FILE.exists() else 'x'}")
    print(f"   • Auto labels: {AUTO_FILE} {'+' if AUTO_FILE.exists() else 'x (optional)'}")
    print()

    # Tạo evaluator
    evaluator = MRREvaluator(
        proc_dir=PROC_DIR,
        manual_labels_path=MANUAL_FILE,
        test_info_path=TEST_INFO_FILE,
        split_path=SPLIT_FILE,
        auto_labels_path=AUTO_FILE
    )

    # Chạy evaluation
    results = evaluator.evaluate_test_set()

    # Lưu report
    if results:
        evaluator.save_evaluation_report(results, REPORT_FILE)

        # In kết quả cuối cùng cho report
        print("\n" + "=" * 80)
        print("📋 FINAL RESULTS FOR REPORT")
        print("=" * 80)

        if "manual" in results and results["manual"]["status"] == "success":
            manual = results["manual"]
            print(f" MANUAL TEST PAPER ({manual['paper_id']}):")
            print(f"   • MRR: {manual['mrr']:.4f}")
            print(f"   • Recall@5: {manual['recall_at_5']:.2%}")
            print(f"   • Found/Total: {manual['found_count']}/{manual['total_queries']}")

        if "auto" in results and results["auto"]["status"] == "success":
            auto = results["auto"]
            print(f"\n🤖 AUTO TEST PAPER ({auto['paper_id']}):")
            print(f"   • MRR: {auto['mrr']:.4f}")
            print(f"   • Recall@5: {auto['recall_at_5']:.2%}")
            print(f"   • Found/Total: {auto['found_count']}/{auto['total_queries']}")

        print("\n🎯 RECOMMENDATION FOR REPORT:")
        print("   1. Include both manual and auto paper results")
        print("   2. Discuss model generalization capability")
        print("   3. Analyze rank distribution patterns")
        print("   4. Suggest improvements based on MRR score")
        print("=" * 80)

    print("\n[DONE] MRR EVALUATION COMPLETED")


if __name__ == "__main__":
    # Cài đặt: pip install tabulate
    try:
        main()
    except ImportError as e:
        print(f"[ERROR] Missing dependency: {e}")
        print("Install with: pip install tabulate")
    except Exception as e:
        print(f"[ERROR] Error: {e}")
        import traceback

        traceback.print_exc()