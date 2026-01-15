import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import numpy as np

# Cấu hình giao diện
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 12

def load_data():
    """Load dữ liệu từ các file reports"""
    mrr_report_path = Path("../data/results/mrr_evaluation_report.json")
    train_results_path = Path("../data/results/training_results.json")
    
    if not mrr_report_path.exists() or not train_results_path.exists():
        print("[ERROR] Thiếu file báo cáo (mrr_evaluation_report.json hoặc training_results.json)")
        return None, None
        
    with open(mrr_report_path, 'r', encoding='utf-8') as f:
        mrr_data = json.load(f)
        
    with open(train_results_path, 'r', encoding='utf-8') as f:
        train_data = json.load(f)
        
    return mrr_data, train_data

def plot_mrr_comparison(mrr_data, output_dir):
    """Vẽ biểu đồ so sánh MRR giữa Manual và Auto"""
    print("[INFO] Vẽ biểu đồ MRR Comparison...")
    
    results = mrr_data.get("evaluation_results", {})
    if not results:
        print("[WARNING] Không tìm thấy evaluation results")
        return

    manual = results.get("manual", {})
    auto = results.get("auto", {})
    
    # Check status
    if manual.get("status") != "success" or auto.get("status") != "success":
        print("[WARNING] Kết quả đánh giá không đầy đủ (status != success)")
        return

    papers = [manual.get("paper_id", "Manual"), auto.get("paper_id", "Auto")]
    mrrs = [manual.get("mrr", 0), auto.get("mrr", 0)]
    recalls = [manual.get("recall_at_5", 0) * 100, auto.get("recall_at_5", 0) * 100]
    labels = ["Manual Paper", "Auto Paper"] 
    
    df = pd.DataFrame({
        'Paper Type': labels,
        'Paper ID': papers,
        'MRR': mrrs,
        'Recall@5 (%)': recalls
    })
    
    # Plot MRR
    plt.figure(figsize=(8, 6))
    ax = sns.barplot(x='Paper Type', y='MRR', data=df, hue='Paper Type', palette='viridis', legend=False)
    plt.title('MRR Comparison (Manual vs Auto)', fontsize=16, pad=20)
    plt.ylim(0, 1.1)
    
    # Add values
    for i, v in enumerate(mrrs):
        ax.text(i, v + 0.02, f"{v:.4f}", ha='center', fontweight='bold', fontsize=12)
        ax.text(i, v / 2, f"ID: {papers[i]}", ha='center', color='white', fontsize=10)
        
    plt.tight_layout()
    plt.savefig(output_dir / "mrr_comparison.png")
    plt.close()
    print("[DONE] Đã lưu chart: mrr_comparison.png")

def plot_feature_importance(train_data, output_dir):
    """Vẽ Top 15 Feature Importance"""
    print("[INFO] Vẽ biểu đồ Feature Importance...")
    
    importance_dict = train_data.get("feature_importance", {})
    if not importance_dict:
        return

    # Convert to DataFrame
    df = pd.DataFrame(list(importance_dict.items()), columns=['Feature', 'Importance'])
    df = df.sort_values('Importance', ascending=False).head(15)
    
    plt.figure(figsize=(12, 10))
    sns.barplot(x='Importance', y='Feature', data=df, hue='Feature', palette='magma', legend=False)
    plt.title('Top 15 Feature Importance', fontsize=16, pad=20)
    plt.xlabel('Importance Score')
    plt.ylabel('Feature Name')
    
    plt.tight_layout()
    plt.savefig(output_dir / "feature_importance.png")
    plt.close()
    print("[DONE] Đã lưu chart: feature_importance.png")

def plot_rank_distribution(mrr_data, output_dir):
    """Vẽ phân phối Rank (Rank Distribution)"""
    print("[INFO] Vẽ biểu đồ Rank Distribution...")
    
    results = mrr_data.get("evaluation_results", {})
    if not results:
        print("[WARNING] Không có dữ liệu rank")
        return
    
    # Lấy rank distribution từ manual và auto
    manual_ranks = results.get("manual", {}).get("rank_distribution", {})
    auto_ranks = results.get("auto", {}).get("rank_distribution", {})
    
    if not manual_ranks and not auto_ranks:
        print("[WARNING] Không có rank distribution data")
        return
    
    # Tạo DataFrame
    ranks_order = ["1", "2", "3", "4", "5", ">5"]
    manual_counts = [manual_ranks.get(r, 0) for r in ranks_order]
    auto_counts = [auto_ranks.get(r, 0) for r in ranks_order]
    
    df = pd.DataFrame({
        'Rank': ranks_order,
        'Manual Paper': manual_counts,
        'Auto Paper': auto_counts
    })
    
    # Plot grouped bar chart
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(ranks_order))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, manual_counts, width, label='Manual Paper', color='#3498db')
    bars2 = ax.bar(x + width/2, auto_counts, width, label='Auto Paper', color='#2ecc71')
    
    ax.set_xlabel('Rank Position', fontsize=12)
    ax.set_ylabel('Number of Citations', fontsize=12)
    ax.set_title('Rank Distribution: Correct Citation Found at Rank...', fontsize=14, pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(ranks_order)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            if height > 0:
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{int(height)}', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(output_dir / "rank_distribution.png", dpi=150)
    plt.close()
    print("[DONE] Đã lưu chart: rank_distribution.png")

def main():
    FIGURES_DIR = Path("reports/figures")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    
    mrr_data, train_data = load_data()
    
    if mrr_data and train_data:
        plot_mrr_comparison(mrr_data, FIGURES_DIR)
        plot_feature_importance(train_data, FIGURES_DIR)
        plot_rank_distribution(mrr_data, FIGURES_DIR)
        
        print(f"\n Đã hoàn thành visualization! Kiểm tra thư mục: {FIGURES_DIR}")

if __name__ == "__main__":
    main()
