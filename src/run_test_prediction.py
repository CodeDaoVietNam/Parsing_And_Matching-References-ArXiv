from pathlib import Path
from predict import Predictor

def main():
    # Setup paths (Running from src/)
    raw_dir = Path("../data/raw")
    proc_dir = Path("../data/processed")
    
    # Initialize Predictor
    print("🚀 Initializing Predictor for Test Set...")
    predictor = Predictor(
        raw_dir=raw_dir, 
        proc_dir=proc_dir,
        model_path=Path("matcher_model.pkl"),
        manual_labels_path=Path("manual_labels.json"),
        split_path=Path("split.json")
    )
    
    # Test papers from split.json/training_results.json
    test_papers = ['2406-14385', '2406-15046']
    
    print(f"🎯 Processing {len(test_papers)} test papers: {test_papers}")
    
    for paper_id in test_papers:
        paper_dir = proc_dir / paper_id
        if not paper_dir.exists():
            print(f"❌ Missing processed data for {paper_id}")
            continue
            
        print(f"📝 Predicting for {paper_id}...")
        try:
            result = predictor.process_one_paper(paper_dir)
            if result:
                print(f"✅ Success: {paper_id}")
            else:
                print(f"⚠️ No candidates/features for {paper_id}")
        except Exception as e:
            print(f"❌ Error {paper_id}: {e}")

if __name__ == "__main__":
    main()
