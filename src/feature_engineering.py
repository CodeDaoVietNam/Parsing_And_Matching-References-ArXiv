import pandas as pd
import numpy as np
import re
import json
import math
from pathlib import Path
from tqdm import tqdm
from sklearn.feature_extraction.text import TfidfVectorizer
try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None
try:
    import torch
except ImportError:
    torch = None
from typing import Dict, List, Tuple


class FeatureEngineer:
    def __init__(self, processed_dir: Path, use_embeddings: bool = False):
        self.processed_dir = processed_dir
        self.raw_dir = processed_dir.parent / "raw"  # Deduce raw dir
        self.ref_year_map = {}
        self.hierarchy_features_map = {}  # Lưu features từ hierarchy
        self.paper_context_cache = {}  # Cache context citations

        # Load pretrained embedding model (optional)
        self.use_embeddings = use_embeddings
        if use_embeddings:
            if SentenceTransformer:
                try:
                    print("Loading Sentence Transformer model for embeddings...")
                    self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
                    print("✅ Embedding model loaded")
                except Exception as e:
                    print(f"⚠️ Error loading model: {e}")
                    self.use_embeddings = False
                    self.embedding_model = None
            else:
                print("⚠️ SentenceTransformer not installed. Skipping semantic features.")
                self.use_embeddings = False
                self.embedding_model = None

    def build_year_lookup(self):
        """Xây dựng map year từ references.json"""
        if not self.processed_dir.exists():
            return

        print("Building year lookup map from references.json")
        json_files = list(self.processed_dir.rglob("references.json"))

        for json_file in tqdm(json_files, desc="Scanning JSON files"):
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)

                    # Xử lý cả dict và list format
                    if isinstance(data, dict):
                        items = data.items()
                    elif isinstance(data, list):
                        items = enumerate(data)
                    else:
                        continue

                    for key, meta in items:
                        # Lấy ID
                        aid = meta.get('arxivID') or meta.get('doi') or meta.get('paperId') or key
                        if not aid:
                            continue

                        # Lấy năm
                        raw_date = meta.get('submission_date') or meta.get('date') or meta.get('year')
                        year = self._extract_year(str(raw_date))

                        if year > 0:
                            self.ref_year_map[str(aid)] = year

            except Exception as e:
                continue

        print(f"✅ Built year lookup with {len(self.ref_year_map)} entries")

    def extract_hierarchy_features(self):
        """
        Trích xuất features từ hierarchy.json như yêu cầu
        Features dựa trên vị trí citation trong hierarchy
        """
        print("\n📊 Extracting features from hierarchies...")

        hierarchy_files = list(self.processed_dir.rglob("hierarchy.json"))

        for h_file in tqdm(hierarchy_files, desc="Processing hierarchies"):
            try:
                paper_id = h_file.parent.name

                with open(h_file, 'r', encoding='utf-8') as f:
                    hierarchy_data = json.load(f)

                # Lấy thông tin hierarchy
                elements = hierarchy_data.get("elements", {})
                hierarchy = hierarchy_data.get("hierarchy", {})

                if not elements or not hierarchy:
                    continue

                # Phân tích cấu trúc hierarchy
                hierarchy_features = self._analyze_hierarchy_structure(elements, hierarchy)

                # Lưu vào map
                self.hierarchy_features_map[paper_id] = hierarchy_features

            except Exception as e:
                continue

        print(f"✅ Extracted hierarchy features from {len(self.hierarchy_features_map)} papers")

    def _analyze_hierarchy_structure(self, elements: Dict, hierarchy: Dict) -> Dict:
        """
        Phân tích cấu trúc hierarchy để trích features
        """
        features = {}

        # 1. Tính depth của hierarchy
        max_depth = 0
        for version, mapping in hierarchy.items():
            # Tìm chiều sâu bằng cách đếm số level từ leaf đến root
            for child, parent in mapping.items():
                depth = 1
                current = parent
                while current in mapping:
                    current = mapping[current]
                    depth += 1
                max_depth = max(max_depth, depth)

        features['hierarchy_max_depth'] = max_depth

        # 2. Tính số lượng elements theo loại
        total_elements = len(elements)
        text_elements = sum(1 for eid, content in elements.items()
                            if 'elem' in eid and not content.startswith('\\begin{equation'))
        math_elements = sum(1 for eid, content in elements.items()
                            if 'elem' in eid and content.startswith('\\begin{equation'))
        figure_elements = sum(1 for eid, content in elements.items()
                              if 'elem' in eid and ('[FIGURE]' in content or '[TABLE]' in content))

        features['total_elements'] = total_elements
        features['text_elements_ratio'] = text_elements / total_elements if total_elements > 0 else 0
        features['math_elements_ratio'] = math_elements / total_elements if total_elements > 0 else 0
        features['figure_elements_ratio'] = figure_elements / total_elements if total_elements > 0 else 0

        # 3. Tính distribution của section types
        section_types = {}
        for eid, content in elements.items():
            if 'section' in eid or 'chapter' in eid or 'paragraph' in eid:
                # Extract type từ ID
                parts = eid.split('_')
                if len(parts) >= 3:
                    section_type = parts[1]  # chapter, section, subsection, etc.
                    section_types[section_type] = section_types.get(section_type, 0) + 1

        features['section_types_dist'] = section_types

        return features

    def _load_citation_context(self, paper_id: str):
        """Đọc raw tex files để xác định ngữ cảnh trích dẫn"""
        if paper_id in self.paper_context_cache:
            return

        context_map = {}
        paper_dir = self.raw_dir / paper_id / "tex"

        if not paper_dir.exists():
            self.paper_context_cache[paper_id] = {}
            return

        # Đọc tất cả file tex
        full_text = ""
        try:
            files = sorted(list(paper_dir.rglob("*.tex")))
            for f in files:
                try:
                    with open(f, 'r', encoding='utf-8', errors='ignore') as fo:
                        full_text += "\n" + fo.read()
                except:
                    pass
        except:
            pass

        # Xóa comments
        full_text = re.sub(r'(?<!\\)%.*', '', full_text)

        # Tìm các section headers và vị trí của chúng
        section_pattern = re.compile(r'\\(section|chapter|subsection)\*?\{([^}]+)\}')
        sections = []  # List of (index, section_name)
        for match in section_pattern.finditer(full_text):
            sections.append((match.start(), match.group(2)))

        # Tìm các citations
        cite_pattern = re.compile(r'\\cite\{([^}]+)\}')

        for match in cite_pattern.finditer(full_text):
            idx = match.start()
            content = match.group(1)
            keys = [k.strip() for k in content.split(',')]

            # Tìm section gần nhất phía trước
            current_section = "Unknown"
            for sec_idx, sec_name in reversed(sections):
                if sec_idx < idx:
                    current_section = sec_name
                    break

            for k in keys:
                if k not in context_map:
                    context_map[k] = current_section

        self.paper_context_cache[paper_id] = context_map

    def _get_citation_section_category(self, section_name: str) -> str:
        """Map section name sang category chuẩn"""
        s = section_name.lower()
        if 'intro' in s: return 'introduction'
        if 'related' in s or 'background' in s or 'literature' in s: return 'related_work'
        if 'method' in s or 'approach' in s or 'model' in s or 'propos' in s: return 'method'
        if 'experiment' in s or 'result' in s or 'evaluat' in s or 'dataset' in s: return 'experiment'
        if 'discuss' in s: return 'discussion'
        if 'conclu' in s or 'future' in s: return 'conclusion'
        return 'other'

    def _extract_year(self, text: str) -> int:
        """Trích năm từ string"""
        match = re.search(r'(19|20)\d{2}', str(text))
        return int(match.group(0)) if match else 0

    def _extract_year_from_id(self, cand_id: str) -> int:
        """Trích năm từ arXiv ID (format: YYMM.XXXXX)"""
        try:
            # arXiv ID format: YYMM.XXXXX
            match = re.search(r'^(\d{2})\d{2}\.\d+', str(cand_id))
            if match:
                yy = int(match.group(1))
                return 1900 + yy if yy > 50 else 2000 + yy

            # Hoặc format khác
            match = re.search(r'(\d{4})', str(cand_id))
            if match:
                year = int(match.group(1))
                if 1900 <= year <= 2100:
                    return year
        except:
            pass
        return 0

    def _get_jaccard_similarity(self, text1: str, text2: str) -> float:
        """Jaccard similarity dựa trên tokens"""
        tokens1 = set(str(text1).lower().split())
        tokens2 = set(str(text2).lower().split())

        if not tokens1 or not tokens2:
            return 0.0

        intersection = len(tokens1 & tokens2)
        union = len(tokens1 | tokens2)

        return intersection / union if union > 0 else 0.0

    def _get_cosine_similarity(self, text1: str, text2: str, vectorizer=None) -> float:
        """Cosine similarity sử dụng TF-IDF"""
        if vectorizer is None:
            vectorizer = TfidfVectorizer(analyzer='word', stop_words='english')
            vectors = vectorizer.fit_transform([text1, text2])
        else:
            vectors = vectorizer.transform([text1, text2])

        if vectors.shape[0] < 2:
            return 0.0

        # Tính cosine similarity
        cosine_sim = (vectors[0].dot(vectors[1].T)[0, 0] /
                      (np.linalg.norm(vectors[0].toarray()) * np.linalg.norm(vectors[1].toarray()) + 1e-8))

        return float(cosine_sim)

    def _get_author_similarity(self, bib_text: str, cand_authors: str) -> Tuple[float, float]:
        """
        Tính author similarity với nhiều metrics
        Returns: (overlap_ratio, jaccard_sim)
        """
        # Chuẩn hóa authors
        authors1 = set(re.findall(r'[A-Z][a-z]+', str(bib_text)))
        authors2 = set(re.findall(r'[A-Z][a-z]+', str(cand_authors)))

        if not authors2:
            return 0.0, 0.0

        # 1. Overlap ratio: tỷ lệ authors của cand xuất hiện trong bib
        overlap_ratio = len(authors1 & authors2) / len(authors2)

        # 2. Jaccard similarity
        jaccard = len(authors1 & authors2) / len(authors1 | authors2) if (authors1 | authors2) else 0.0

        return overlap_ratio, jaccard

    def _get_semantic_similarity(self, text1: str, text2: str) -> float:
        """Semantic similarity sử dụng embeddings"""
        if not self.use_embeddings or self.embedding_model is None:
            return 0.0

        try:
            # Tính embeddings
            emb1 = self.embedding_model.encode([text1], convert_to_tensor=True)
            emb2 = self.embedding_model.encode([text2], convert_to_tensor=True)

            # Tính cosine similarity
            cos_sim = torch.nn.functional.cosine_similarity(emb1, emb2)

            return float(cos_sim[0])
        except:
            return 0.0

    def _get_text_statistics(self, text: str) -> Dict:
        """Tính các thống kê văn bản"""
        words = str(text).split()
        chars = str(text)

        return {
            'word_count': len(words),
            'char_count': len(chars),
            'avg_word_length': np.mean([len(w) for w in words]) if words else 0,
            'unique_words_ratio': len(set(words)) / len(words) if words else 0,
            'digit_ratio': sum(1 for c in chars if c.isdigit()) / len(chars) if chars else 0,
            'uppercase_ratio': sum(1 for c in chars if c.isupper()) / len(chars) if chars else 0
        }

    def _get_date_features(self, bib_text: str, cand_year: int) -> Dict:
        """Tính các features liên quan đến thời gian"""
        # Trích năm từ bib_text
        bib_year = self._extract_year(bib_text)

        features = {}

        # 1. Year difference
        if bib_year > 0 and cand_year > 0:
            features['year_diff'] = abs(bib_year - cand_year)
            features['year_diff_squared'] = features['year_diff'] ** 2
            features['is_same_year'] = 1 if bib_year == cand_year else 0
            features['bib_is_newer'] = 1 if bib_year > cand_year else 0
        else:
            features['year_diff'] = 10  # Default
            features['year_diff_squared'] = 100
            features['is_same_year'] = 0
            features['bib_is_newer'] = 0

        # 2. Decade matching
        if bib_year > 0 and cand_year > 0:
            bib_decade = math.floor(bib_year / 10) * 10
            cand_decade = math.floor(cand_year / 10) * 10
            features['is_same_decade'] = 1 if bib_decade == cand_decade else 0
            features['decade_diff'] = abs(bib_decade - cand_decade) / 10
        else:
            features['is_same_decade'] = 0
            features['decade_diff'] = 10

        return features

    def _get_string_matching_features(self, text1: str, text2: str) -> Dict:
        """Tính các string matching features"""
        features = {}

        # 1. Basic containment
        text1_lower = str(text1).lower()
        text2_lower = str(text2).lower()

        features['text1_in_text2'] = 1 if text1_lower in text2_lower else 0
        features['text2_in_text1'] = 1 if text2_lower in text1_lower else 0
        features['either_contains'] = 1 if (features['text1_in_text2'] or features['text2_in_text1']) else 0

        # 2. Prefix/Suffix matching
        words1 = text1_lower.split()[:5]  # 5 từ đầu
        words2 = text2_lower.split()[:5]

        features['first_word_match'] = 1 if words1 and words2 and words1[0] == words2[0] else 0
        features['first_two_words_match'] = 1 if (len(words1) >= 2 and len(words2) >= 2 and
                                                  words1[:2] == words2[:2]) else 0

        # 3. Length ratios
        len1 = len(text1_lower)
        len2 = len(text2_lower)

        features['length_ratio'] = min(len1, len2) / max(len1, len2) if max(len1, len2) > 0 else 0
        features['length_diff'] = abs(len1 - len2)
        features['length_diff_normalized'] = features['length_diff'] / max(len1, len2) if max(len1, len2) > 0 else 1

        return features

    def generate_features(self, input_csv: str, output_csv: str):
        """
        Tạo features cho matching task
        Framing: Bài toán là BINARY CLASSIFICATION (match vs non-match)
        Input format: Entry-reference pairs với label 0/1
        """
        print("🚀 Bắt đầu Feature Engineering")
        print("=" * 60)

        # Load data
        df = pd.read_csv(input_csv)
        df.fillna("", inplace=True)
        print(f"📊 Loaded {len(df)} pairs from {input_csv}")
        print(f"   Positive samples (match): {sum(df['label'] == 1)}")
        print(f"   Negative samples (non-match): {sum(df['label'] == 0)}")

        # Build year lookup và hierarchy features
        self.build_year_lookup()
        self.extract_hierarchy_features()

        # Tạo TF-IDF vectorizer chung
        print("\n📈 Creating TF-IDF vectorizer...")
        corpus = list(df['bib_text'].astype(str)) + list(df['cand_title'].astype(str))
        tfidf_vectorizer = TfidfVectorizer(
            analyzer='word',
            stop_words='english',
            max_features=5000,  # Giới hạn để tránh memory issues
            ngram_range=(1, 2)  # Unigrams và bigrams
        )
        tfidf_vectorizer.fit(corpus)

        # Tạo features
        print("\n🔧 Generating features for each pair...")
        feature_rows = []

        for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing pairs"):
            features = {}

            # === 1. TEXT SIMILARITY FEATURES ===
            bib_text = str(row['bib_text'])
            cand_title = str(row['cand_title'])
            cand_authors = str(row['cand_authors'])

            # String matching features
            str_features = self._get_string_matching_features(bib_text, cand_title)
            features.update(str_features)

            # Jaccard similarity
            features['jaccard_sim'] = self._get_jaccard_similarity(bib_text, cand_title)

            # TF-IDF cosine similarity
            features['tfidf_cosine'] = self._get_cosine_similarity(bib_text, cand_title, tfidf_vectorizer)

            # Semantic similarity (nếu có embeddings)
            if self.use_embeddings:
                features['semantic_sim'] = self._get_semantic_similarity(bib_text, cand_title)

            # === 2. AUTHOR FEATURES ===
            author_overlap, author_jaccard = self._get_author_similarity(bib_text, cand_authors)
            features['author_overlap'] = author_overlap
            features['author_jaccard'] = author_jaccard

            # === 3. DATE FEATURES ===
            cand_id = str(row['cand_id'])
            cand_year = self.ref_year_map.get(cand_id, 0)
            if cand_year == 0:
                cand_year = self._extract_year_from_id(cand_id)

            date_features = self._get_date_features(bib_text, cand_year)
            features.update(date_features)

            # === 4. TEXT STATISTICS FEATURES ===
            bib_stats = self._get_text_statistics(bib_text)
            cand_stats = self._get_text_statistics(cand_title)

            features.update({f'bib_{k}': v for k, v in bib_stats.items()})
            features.update({f'cand_{k}': v for k, v in cand_stats.items()})

            # Thêm ratio features
            features['word_count_ratio'] = min(bib_stats['word_count'], cand_stats['word_count']) / \
                                           max(bib_stats['word_count'], cand_stats['word_count']) if \
                max(bib_stats['word_count'], cand_stats['word_count']) > 0 else 0

            # === 5. HIERARCHY FEATURES (QUAN TRỌNG - theo yêu cầu) ===
            paper_id = str(row['paper_id'])
            if paper_id in self.hierarchy_features_map:
                hierarchy_feats = self.hierarchy_features_map[paper_id]
                features['hierarchy_depth'] = hierarchy_feats.get('hierarchy_max_depth', 0)
                features['text_elements_ratio'] = hierarchy_feats.get('text_elements_ratio', 0)
                features['math_elements_ratio'] = hierarchy_feats.get('math_elements_ratio', 0)
                features['figure_elements_ratio'] = hierarchy_feats.get('figure_elements_ratio', 0)

            # === 6. INTERACTION FEATURES ===
            # Tương tác giữa các features
            features['jaccard_tfidf_interaction'] = features['jaccard_sim'] * features['tfidf_cosine']
            
            # === 8. CITATION CONTEXT FEATURES ===
            self._load_citation_context(paper_id)
            context_map = self.paper_context_cache.get(paper_id, {})
            bib_key = str(row['bib_key']).strip()
            
            section_name = context_map.get(bib_key, "Unknown")
            category = self._get_citation_section_category(section_name)
            
            # One-Hot Encoding
            categories = ['introduction', 'related_work', 'method', 'experiment', 'discussion', 'conclusion', 'other']
            for cat in categories:
                features[f'context_is_{cat}'] = 1 if category == cat else 0
            features['author_year_interaction'] = features['author_overlap'] * (1 / (features['year_diff'] + 1))

            # === 7. LABEL và METADATA ===
            features['label'] = int(row['label'])
            features['label_source'] = str(row['label_source'])
            features['paper_id'] = paper_id
            features['bib_key'] = str(row['bib_key'])
            features['cand_id'] = cand_id

            feature_rows.append(features)

        # Tạo DataFrame từ features
        features_df = pd.DataFrame(feature_rows)

        # === DATA ANALYSIS CHO REPORT ===
        print("\n" + "=" * 60)
        print("📊 DATA ANALYSIS FOR REPORT")
        print("=" * 60)

        # Phân tích correlation với label
        numeric_cols = features_df.select_dtypes(include=[np.number]).columns
        numeric_cols = [c for c in numeric_cols if c not in ['label', 'paper_id']]

        correlation_with_label = {}
        for col in numeric_cols:
            corr = np.corrcoef(features_df[col], features_df['label'])[0, 1]
            if not np.isnan(corr):
                correlation_with_label[col] = corr

        # Sắp xếp theo absolute correlation
        sorted_corr = sorted(correlation_with_label.items(), key=lambda x: abs(x[1]), reverse=True)

        print("\n📈 TOP 10 FEATURES CORRELATED WITH LABEL:")
        print("-" * 60)
        for i, (feat, corr) in enumerate(sorted_corr[:10], 1):
            direction = "📈" if corr > 0 else "📉"
            print(f"{i:2d}. {feat:<30} {direction} {corr:+.4f}")

        # Phân tích feature importance bằng mutual information (đơn giản)
        print("\n📊 FEATURE STATISTICS BY LABEL:")
        print("-" * 60)

        # Chọn top 5 features
        top_features = [feat for feat, _ in sorted_corr[:5]]

        for feat in top_features:
            mean_match = features_df[features_df['label'] == 1][feat].mean()
            mean_non_match = features_df[features_df['label'] == 0][feat].mean()
            std_match = features_df[features_df['label'] == 1][feat].std()
            std_non_match = features_df[features_df['label'] == 0][feat].std()

            print(f"\n{feat}:")
            print(f"  Match:     {mean_match:.4f} ± {std_match:.4f}")
            print(f"  Non-match: {mean_non_match:.4f} ± {std_non_match:.4f}")
            print(f"  Diff:      {abs(mean_match - mean_non_match):.4f}")

        # Phân tích hierarchy features
        if any('hierarchy' in col for col in features_df.columns):
            print("\n📐 HIERARCHY FEATURES ANALYSIS:")
            print("-" * 60)
            hierarchy_cols = [col for col in features_df.columns if 'hierarchy' in col]

            for col in hierarchy_cols:
                if col in correlation_with_label:
                    print(f"{col:<25}: corr = {correlation_with_label[col]:+.4f}")

        # Lưu features
        print(f"\n💾 Saving features to {output_csv}")
        features_df.to_csv(output_csv, index=False)

        # Lưu thêm feature analysis cho report
        analysis_report = {
            "total_pairs": len(features_df),
            "positive_pairs": int(sum(features_df['label'] == 1)),
            "negative_pairs": int(sum(features_df['label'] == 0)),
            "feature_correlations": dict(sorted_corr[:20]),
            "top_features": top_features,
            "hierarchy_features_used": [col for col in features_df.columns if 'hierarchy' in col]
        }

        with open("../data/results/feature_analysis_report.json", "w", encoding='utf-8') as f:
            json.dump(analysis_report, f, indent=4)

        # Lưu TF-IDF vectorizer để dùng cho prediction
        import pickle
        with open("../data/models/tfidf_vectorizer.pkl", "wb") as f:
            pickle.dump(tfidf_vectorizer, f)
        print(f"✅ Saved TF-IDF vectorizer to: tfidf_vectorizer.pkl")

        # Lưu feature specifications
        feature_spec = {
            "feature_columns": list(features_df.columns),
            "feature_order": list(features_df.columns),
            "creation_date": str(np.datetime64('now'))
        }

        with open("../data/models/feature_spec.json", "w", encoding='utf-8') as f:
            json.dump(feature_spec, f, indent=4)
        print(f"✅ Saved feature specs to: feature_spec.json")
        print(f"✅ Saved feature analysis to: feature_analysis_report.json")
        print(f"✅ Total features generated: {len(features_df.columns)}")
        print("=" * 60)


if __name__ == "__main__":
    # Cấu hình
    PROC_DIR = Path("../data/processed")
    INPUT_CSV = "../data/pairs_dataset.csv"
    OUTPUT_CSV = "../data/features_dataset.csv"

    # Kiểm tra files
    if not Path(INPUT_CSV).exists():
        print(f"❌ Không tìm thấy file: {INPUT_CSV}")
        print("   Hãy chạy build_pairs.py trước!")
        exit(1)

    # Tạo features với embeddings (optional)
    use_embeddings = True  # Set False nếu không cài được sentence-transformers

    try:
        fe = FeatureEngineer(PROC_DIR, use_embeddings=use_embeddings)
        fe.generate_features(INPUT_CSV, OUTPUT_CSV)

        print("\n🎉 FEATURE ENGINEERING COMPLETED!")
        print("=" * 60)
        print("📝 Cho báo cáo, hãy tham khảo:")
        print("   1. feature_analysis_report.json")
        print("   2. Các correlation và statistics ở trên")
        print("   3. Hierarchy features đã được tích hợp")
        print("=" * 60)

    except Exception as e:
        print(f"❌ Lỗi trong quá trình feature engineering: {e}")
        import traceback

        traceback.print_exc()