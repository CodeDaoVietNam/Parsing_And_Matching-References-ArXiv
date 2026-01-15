import json
import pandas as pd
import numpy as np
import pickle
import re
import sys
import signal
import gc
import time
from pathlib import Path
from tqdm import tqdm
from typing import Dict, List, Tuple, Any
from sklearn.feature_extraction.text import TfidfVectorizer

try:
    from parser import ParserLatex
    from reference_extractor import ReferenceStandardizer
    from feature_engineering import FeatureEngineer
except ImportError:
    from src.parser import ParserLatex
    from src.reference_extractor import ReferenceStandardizer
    from src.feature_engineering import FeatureEngineer


# --- CƠ CHẾ TIMEOUT ---
class TimeoutException(Exception):
    pass


def timeout_handler(signum, frame):
    raise TimeoutException


try:
    signal.signal(signal.SIGALRM, timeout_handler)
    USE_TIMEOUT = True
except AttributeError:
    USE_TIMEOUT = False


class Predictor:
    def __init__(self, raw_dir: Path, proc_dir: Path, model_path: Path,
                 manual_labels_path: Path, split_path: Path):
        self.raw_dir = raw_dir
        self.proc_dir = proc_dir

        # Parser và Reference Standardizer
        self.parser = ParserLatex()
        self.ref_std = ReferenceStandardizer()

        # Feature Engineer (QUAN TRỌNG: phải đồng bộ với training)
        self.feature_engineer = FeatureEngineer(proc_dir, use_embeddings=False)

        # Load model
        print(f"Loading model from {model_path}...")
        with open(model_path, "rb") as f:
            self.model = pickle.load(f)

        # Load feature specifications từ training
        self.feature_columns = self._load_feature_specs()

        # Load TF-IDF vectorizer nếu có
        self.tfidf_vectorizer = self._load_tfidf_vectorizer()

        # Kiểm tra TF-IDF vectorizer
        if self.tfidf_vectorizer is None:
            print("[WARNING] WARNING: TF-IDF vectorizer not found! tfidf_cosine will be 0")
            print("   Run feature_engineering.py first to create tfidf_vectorizer.pkl")

        # Load labels và split
        self.manual_labels = {}
        if manual_labels_path.exists():
            with open(manual_labels_path, 'r') as f:
                self.manual_labels = json.load(f)

        self.split_map = {}
        if split_path.exists():
            with open(split_path, 'r') as f:
                self.split_map = json.load(f)

        # Load test info
        self.test_info = self._load_test_info()

        # Build year lookup
        self.feature_engineer.build_year_lookup()

        print(f"[DONE] Predictor initialized with {len(self.feature_columns)} features")

        # Benchmark
        self.benchmark_performance()

    def _load_feature_specs(self) -> list:
        """Load đúng danh sách và thứ tự features từ training"""
        # 1. Ưu tiên lấy từ model attribute (Sklearn > 1.0)
        if hasattr(self, 'model') and hasattr(self.model, "feature_names_in_"):
            print(f"Loaded feature specs from model: {len(self.model.feature_names_in_)} features")
            return list(self.model.feature_names_in_)

        # 2. Fallback: Load từ file json
        spec_file = Path("../data/models/feature_spec.json")
        if spec_file.exists():
            with open(spec_file, 'r') as f:
                specs = json.load(f)
                features = specs.get('feature_columns', [])
                
                # Filter metadata keys if they accidentally got in
                exclude_keys = {'bib_key', 'cand_id', 'label', 'label_source', 'paper_id'}
                features = [f for f in features if f not in exclude_keys]
                
                print(f"Loaded feature specs: {len(features)} features")
                return features
        else:
            print("[WARNING] feature_spec.json not found, using default features")
            return [
                'jaccard_sim', 'tfidf_cosine', 'author_overlap', 'author_jaccard',
                'year_diff', 'year_diff_squared', 'is_same_year', 'bib_is_newer',
                'is_same_decade', 'decade_diff', 'text1_in_text2', 'text2_in_text1',
                'either_contains', 'first_word_match', 'first_two_words_match',
                'length_ratio', 'length_diff', 'length_diff_normalized',
                'bib_word_count', 'bib_char_count', 'bib_avg_word_length',
                'bib_unique_words_ratio', 'bib_digit_ratio', 'bib_uppercase_ratio',
                'cand_word_count', 'cand_char_count', 'cand_avg_word_length',
                'cand_unique_words_ratio', 'cand_digit_ratio', 'cand_uppercase_ratio',
                'word_count_ratio', 'jaccard_tfidf_interaction', 'author_year_interaction',
                'hierarchy_depth', 'text_elements_ratio', 'math_elements_ratio',
                'figure_elements_ratio'
            ]

    def _load_tfidf_vectorizer(self):
        """Load TF-IDF vectorizer đã được train"""
        vectorizer_file = Path("../data/models/tfidf_vectorizer.pkl")
        if vectorizer_file.exists():
            try:
                with open(vectorizer_file, 'rb') as f:
                    vectorizer = pickle.load(f)
                    print(f"[DONE] Loaded TF-IDF vectorizer with {len(vectorizer.vocabulary_)} features")
                    return vectorizer
            except Exception as e:
                print(f"[ERROR] Error loading TF-IDF vectorizer: {e}")
        return None

    def _load_test_info(self) -> dict:
        """Load test_info.json để biết manual/auto test papers"""
        test_info_file = Path("../data/metadata/test_info.json")
        if test_info_file.exists():
            with open(test_info_file, 'r') as f:
                return json.load(f)
        return {}

    def _load_hierarchy_features(self, paper_id: str) -> dict:
        """Load hierarchy features cho một paper - TÍNH MỘT LẦN"""
        hierarchy_file = self.proc_dir / paper_id / "hierarchy.json"
        if not hierarchy_file.exists():
            return {}

        try:
            with open(hierarchy_file, 'r', encoding='utf-8') as f:
                hierarchy_data = json.load(f)

            elements = hierarchy_data.get("elements", {})
            hierarchy = hierarchy_data.get("hierarchy", {})

            if not elements or not hierarchy:
                return {}

            # Tính các hierarchy features giống trong training
            features = {}

            # 1. Tính depth của hierarchy
            max_depth = 0
            for version, mapping in hierarchy.items():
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
            if total_elements == 0:
                return features

            text_elements = sum(1 for eid, content in elements.items()
                                if 'elem' in eid and not content.startswith('\\begin{equation'))
            math_elements = sum(1 for eid, content in elements.items()
                                if 'elem' in eid and content.startswith('\\begin{equation'))
            figure_elements = sum(1 for eid, content in elements.items()
                                  if 'elem' in eid and ('[FIGURE]' in content or '[TABLE]' in content))

            features['text_elements_ratio'] = text_elements / total_elements if total_elements > 0 else 0
            features['math_elements_ratio'] = math_elements / total_elements if total_elements > 0 else 0
            features['figure_elements_ratio'] = figure_elements / total_elements if total_elements > 0 else 0

            return features

        except Exception as e:
            print(f"Error loading hierarchy for {paper_id}: {e}")
            return {}

    def _extract_year_from_arxiv_id(self, cand_id: str) -> int:
        """
        Trích xuất năm từ arXiv ID hỗ trợ dải format rộng:
        - Format tập dữ liệu của bạn: 2406-14361 -> 2024
        - Format chuẩn arXiv: 2406.12345 -> 2024
        - Format cũ: math/0606692 -> 2006
        """
        cand_str = str(cand_id).lower().strip()
        # 1. Hỗ trợ cả dấu "." và "-" (Dùng [.-])
        # Regex: (\d{2})(\d{2})[.-]\d+ 
        # Ví dụ: '2406-14361' hoặc '2406.12345'
        new_pattern = r'(?:arxiv:)?(\d{2})\d{2}[.-]\d+'
        new_match = re.search(new_pattern, cand_str)
        
        if new_match:
            yy = int(new_match.group(1))
            # Quy tắc arXiv: 91-99 là 19xx, 00-50 là 20xx
            return 1900 + yy if yy > 50 else 2000 + yy
            
        # 2. Xử lý định dạng cũ (subject/YYMMNNN) như math/0606692
        old_pattern = r'/(\d{2})\d{2}\d+'
        old_match = re.search(old_pattern, cand_str)

        if old_match:
            yy = int(old_match.group(1))
            return 1900 + yy if yy > 80 else 2000 + yy
        # 3. Fallback: Nếu có năm 4 chữ số bất kỳ (19xx hoặc 20xx)

        year_match = re.search(r'(19|20)\d{2}', cand_str)
        if year_match:
            return int(year_match.group(0))

        return 0

    def _candidate_blocking(self, bib_text: str, clean_refs: Dict,
                            top_k: int = 100) -> List[str]:
        """
        Blocking strategy: Chọn top K candidates có similarity cao nhất
        để giảm số lượng cần xử lý bởi model nặng
        """
        if not clean_refs:
            return []

        # Tính Jaccard similarity nhanh cho tất cả candidates
        scores = []
        bib_tokens = set(str(bib_text).lower().split())

        for cand_id, cand_data in clean_refs.items():
            cand_title = cand_data.get('clean_title', '')
            cand_tokens = set(str(cand_title).lower().split())

            if not bib_tokens or not cand_tokens:
                score = 0.0
            else:
                intersection = len(bib_tokens & cand_tokens)
                union = len(bib_tokens | cand_tokens)
                score = intersection / union if union > 0 else 0.0

            scores.append((cand_id, score))

        # Sắp xếp theo score giảm dần
        scores.sort(key=lambda x: x[1], reverse=True)

        # Lấy top K, nhưng đảm bảo lấy cả những cái có score > 0
        top_candidates = []
        for cand_id, score in scores[:top_k * 2]:  # Lấy nhiều hơn để filter
            if score > 0.05 or len(top_candidates) < top_k:
                top_candidates.append(cand_id)
            if len(top_candidates) >= top_k:
                break

        return top_candidates

    def _calculate_features_for_pair_optimized(self, bib_text: str, cand_title: str,
                                               cand_authors: str, cand_id: str,
                                               paper_id: str, hierarchy_features: Dict,
                                               tfidf_bib_vector=None, tfidf_cand_vector=None) -> dict:
        """Tính features tối ưu (tránh tính toán lặp)"""
        features = {}

        # Chuẩn hóa text
        bib_lower = str(bib_text).lower()
        cand_lower = str(cand_title).lower()

        # === 1. TEXT SIMILARITY (tính toán hiệu quả) ===
        # Token sets (tính một lần)
        bib_tokens = set(bib_lower.split())
        cand_tokens = set(cand_lower.split())

        # Jaccard similarity
        if bib_tokens and cand_tokens:
            intersection = len(bib_tokens & cand_tokens)
            union = len(bib_tokens | cand_tokens)
            features['jaccard_sim'] = intersection / union
        else:
            features['jaccard_sim'] = 0.0

        # String containment
        features['text1_in_text2'] = 1 if bib_lower in cand_lower else 0
        features['text2_in_text1'] = 1 if cand_lower in bib_lower else 0
        features['either_contains'] = 1 if (features['text1_in_text2'] or features['text2_in_text1']) else 0

        # First word matching
        words1 = bib_lower.split()[:2]
        words2 = cand_lower.split()[:2]

        features['first_word_match'] = 1 if words1 and words2 and words1[0] == words2[0] else 0
        features['first_two_words_match'] = 1 if (len(words1) >= 2 and len(words2) >= 2 and
                                                  words1[:2] == words2[:2]) else 0

        # Length features
        len_bib = len(bib_lower)
        len_cand = len(cand_lower)
        max_len = max(len_bib, len_cand)

        features['length_ratio'] = min(len_bib, len_cand) / max_len if max_len > 0 else 0
        features['length_diff'] = abs(len_bib - len_cand)
        features['length_diff_normalized'] = features['length_diff'] / max_len if max_len > 0 else 1

        # === 2. AUTHOR FEATURES ===
        # Extract author names (chỉ làm một lần)
        bib_authors = set(re.findall(r'\b[A-Z][a-z]+\b', str(bib_text)))
        cand_authors_set = set(re.findall(r'\b[A-Z][a-z]+\b', str(cand_authors)))

        if cand_authors_set:
            features['author_overlap'] = len(bib_authors & cand_authors_set) / len(cand_authors_set)
            union_size = len(bib_authors | cand_authors_set)
            features['author_jaccard'] = len(bib_authors & cand_authors_set) / union_size if union_size > 0 else 0.0
        else:
            features['author_overlap'] = 0.0
            features['author_jaccard'] = 0.0

        # === 3. DATE FEATURES ===
        # Trích năm từ bib_text
        bib_year_match = re.search(r'(19|20)\d{2}', str(bib_text))
        bib_year = int(bib_year_match.group(0)) if bib_year_match else 0

        # Trích năm từ candidate (ưu tiên từ map, sau đó từ ID)
        cand_year = self.feature_engineer.ref_year_map.get(str(cand_id), 0)
        if cand_year == 0:
            cand_year = self._extract_year_from_arxiv_id(cand_id)

        # Tính date features
        if bib_year > 0 and cand_year > 0:
            features['year_diff'] = abs(bib_year - cand_year)
            features['year_diff_squared'] = features['year_diff'] ** 2
            features['is_same_year'] = 1 if bib_year == cand_year else 0
            features['bib_is_newer'] = 1 if bib_year > cand_year else 0

            # Decade features
            bib_decade = (bib_year // 10) * 10
            cand_decade = (cand_year // 10) * 10
            features['is_same_decade'] = 1 if bib_decade == cand_decade else 0
            features['decade_diff'] = abs(bib_decade - cand_decade) / 10
        else:
            features['year_diff'] = 10
            features['year_diff_squared'] = 100
            features['is_same_year'] = 0
            features['bib_is_newer'] = 0
            features['is_same_decade'] = 0
            features['decade_diff'] = 10

        # === 4. TEXT STATISTICS FEATURES ===
        # Bib text statistics
        bib_words = str(bib_text).split()
        bib_chars = str(bib_text)

        features['bib_word_count'] = len(bib_words)
        features['bib_char_count'] = len(bib_chars)
        features['bib_avg_word_length'] = np.mean([len(w) for w in bib_words]) if bib_words else 0
        features['bib_unique_words_ratio'] = len(set(bib_words)) / len(bib_words) if bib_words else 0
        features['bib_digit_ratio'] = sum(1 for c in bib_chars if c.isdigit()) / len(bib_chars) if bib_chars else 0
        features['bib_uppercase_ratio'] = sum(1 for c in bib_chars if c.isupper()) / len(bib_chars) if bib_chars else 0

        # Candidate text statistics
        cand_words = str(cand_title).split()
        cand_chars = str(cand_title)

        features['cand_word_count'] = len(cand_words)
        features['cand_char_count'] = len(cand_chars)
        features['cand_avg_word_length'] = np.mean([len(w) for w in cand_words]) if cand_words else 0
        features['cand_unique_words_ratio'] = len(set(cand_words)) / len(cand_words) if cand_words else 0
        features['cand_digit_ratio'] = sum(1 for c in cand_chars if c.isdigit()) / len(cand_chars) if cand_chars else 0
        features['cand_uppercase_ratio'] = sum(1 for c in cand_chars if c.isupper()) / len(
            cand_chars) if cand_chars else 0

        # Word count ratio
        max_word_count = max(features['bib_word_count'], features['cand_word_count'])
        features['word_count_ratio'] = min(features['bib_word_count'],
                                           features['cand_word_count']) / max_word_count if max_word_count > 0 else 0

        # === 5. HIERARCHY FEATURES (đã tính sẵn) ===
        if hierarchy_features:
            features['hierarchy_depth'] = hierarchy_features.get('hierarchy_max_depth', 0)
            features['text_elements_ratio'] = hierarchy_features.get('text_elements_ratio', 0)
            features['math_elements_ratio'] = hierarchy_features.get('math_elements_ratio', 0)
            features['figure_elements_ratio'] = hierarchy_features.get('figure_elements_ratio', 0)
        else:
            features['hierarchy_depth'] = 0
            features['text_elements_ratio'] = 0
            features['math_elements_ratio'] = 0
            features['figure_elements_ratio'] = 0

        # === 6. TF-IDF SIMILARITY (nếu có vectorizer) ===
        if self.tfidf_vectorizer:
            try:
                # Dùng vector đã tính sẵn nếu có
                if tfidf_bib_vector is not None and tfidf_cand_vector is not None:
                    tfidf_bib = tfidf_bib_vector
                    tfidf_cand = tfidf_cand_vector
                else:
                    # Fallback (chậm)
                    tfidf_bib = self.tfidf_vectorizer.transform([bib_text])
                    tfidf_cand = self.tfidf_vectorizer.transform([cand_title])

                # Cosine similarity
                dot_product = tfidf_bib.dot(tfidf_cand.T)[0, 0]
                norm_bib = np.sqrt(tfidf_bib.multiply(tfidf_bib).sum())
                norm_cand = np.sqrt(tfidf_cand.multiply(tfidf_cand).sum())

                if norm_bib > 0 and norm_cand > 0:
                    features['tfidf_cosine'] = dot_product / (norm_bib * norm_cand)
                else:
                    features['tfidf_cosine'] = 0.0
            except Exception as e:
                features['tfidf_cosine'] = 0.0
        else:
            features['tfidf_cosine'] = 0.0

        # === 7. INTERACTION FEATURES ===
        features['jaccard_tfidf_interaction'] = features['jaccard_sim'] * features['tfidf_cosine']
        features['author_year_interaction'] = features['author_overlap'] * (1 / (features['year_diff'] + 1))

        return features

    def _ensure_feature_order(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """Đảm bảo đúng thứ tự features như training"""
        # Thêm các cột thiếu
        for col in self.feature_columns:
            if col not in features_df.columns:
                features_df[col] = 0.0

        # Xóa các cột thừa
        extra_cols = set(features_df.columns) - set(self.feature_columns)
        if extra_cols:
            features_df = features_df.drop(columns=list(extra_cols))

        # Sắp xếp đúng thứ tự
        return features_df[self.feature_columns]

    def process_one_paper(self, p_dir: Path):
        """Xử lý một paper với tối ưu hiệu suất"""
        paper_id = p_dir.name

        # 1. Load và tính hierarchy features MỘT LẦN
        hierarchy_features = self._load_hierarchy_features(paper_id)

        # 2. Load references
        ref_json_path = p_dir / "references.json"
        if not ref_json_path.exists():
            print(f"  [WARNING] No references.json for {paper_id}")
            return None

        clean_refs = self.ref_std.load_and_clean_references(ref_json_path)
        if not clean_refs:
            print(f"  [WARNING] No clean references for {paper_id}")
            return None

        # 3. Load BibTeX từ raw data
        raw_tex_dir = self.raw_dir / paper_id / "tex"
        if not raw_tex_dir.exists():
            print(f"  [WARNING] No tex directory for {paper_id}")
            return None

        tex_files = list(raw_tex_dir.rglob("*.tex"))
        if not tex_files:
            print(f"  [WARNING] No .tex files for {paper_id}")
            return None

        # Tìm main file
        main_file = max(tex_files, key=lambda f: f.stat().st_size)

        # Kiểm tra kích thước file
        if main_file.stat().st_size > 10 * 1024 * 1024:
            print(f"  [WARNING] File too large for {paper_id}: {main_file.stat().st_size / 1024 / 1024:.1f}MB")
            return None

        # Parse và extract BibTeX
        try:
            full_text = self.parser.resolve_inputs(main_file, raw_tex_dir)
            _, bib_entries = self.parser.extract_and_convert_bibitems(full_text, root_dir=main_file.parent)
        except Exception as e:
            print(f"  [ERROR] Error parsing BibTeX for {paper_id}: {e}")
            return None

        if not bib_entries:
            print(f"  [WARNING] No BibTeX entries for {paper_id}")
            return None

        # Giới hạn số lượng BibTeX entries
        if len(bib_entries) > 100:  # Giảm từ 200 xuống 100
            bib_entries = bib_entries[:100]

        # 4. Parse BibTeX entries
        parsed_bib_entries = []
        for bib_str in bib_entries:
            try:
                b_key = bib_str.split(',', 1)[0].replace('@misc{', '').strip()
                b_text_raw = bib_str.split('note = {', 1)[1].rsplit('}', 1)[0].strip()[:500]  # Giảm từ 1000 xuống 500
                parsed_bib_entries.append((b_key, b_text_raw))
            except:
                continue

        if not parsed_bib_entries:
            return None

        # 5. Xử lý từng BibTeX entry với blocking
        paper_predictions = {}

        total_predictions = 0
        total_time = 0

        # 5. Pre-calculate TF-IDF vectors for candidates if vectorizer exists
        candidate_vectors = {}
        if self.tfidf_vectorizer:
            try:
                # Prepare all candidate titles
                all_cand_ids = list(clean_refs.keys())
                all_cand_titles = [clean_refs[cid].get('clean_title', '') for cid in all_cand_ids]
                
                # Batch transform (much faster than individual transforms)
                tfidf_matrix = self.tfidf_vectorizer.transform(all_cand_titles)
                
                # Store manually
                for idx, cid in enumerate(all_cand_ids):
                    candidate_vectors[cid] = tfidf_matrix[idx]
            except Exception as e:
                print(f"  [WARNING] Error pre-calculating candidate vectors: {e}")

        for b_key, b_text_raw in tqdm(parsed_bib_entries, desc=f"  Processing {paper_id}", leave=False):
            start_time = time.time()
            
            # Pre-calculate bib vector once per loop
            bib_vector = None
            if self.tfidf_vectorizer:
                try:
                    bib_vector = self.tfidf_vectorizer.transform([b_text_raw])
                except:
                    pass

            # Blocking: chỉ lấy top 50-100 candidates có similarity cao
            top_candidates = self._candidate_blocking(b_text_raw, clean_refs, top_k=50)

            if not top_candidates:
                continue

            # Tính features cho tất cả candidates cùng lúc
            candidate_features = []
            candidate_ids = []

            for cand_id in top_candidates[:50]:  # Giới hạn 50 candidates sau blocking
                cand_data = clean_refs.get(cand_id)
                if not cand_data:
                    continue

                features = self._calculate_features_for_pair_optimized(
                    bib_text=b_text_raw,
                    cand_title=cand_data.get('clean_title', ''),
                    cand_authors=" ".join(cand_data.get('clean_authors', [])),
                    cand_id=cand_id,
                    paper_id=paper_id,
                    hierarchy_features=hierarchy_features,  # Truyền vào, không tính lại
                    tfidf_bib_vector=bib_vector,     # Vector đã tính
                    tfidf_cand_vector=candidate_vectors.get(cand_id) # Vector đã tính
                )

                candidate_features.append(features)
                candidate_ids.append(cand_id)

            if not candidate_features:
                continue

            # Dự đoán
            try:
                features_df = pd.DataFrame(candidate_features)
                features_df = self._ensure_feature_order(features_df)

                # Dự đoán với model
                scores = self.model.predict_proba(features_df)[:, 1]

                # Kết hợp scores với candidate IDs
                scored_candidates = list(zip(candidate_ids, scores))
                scored_candidates.sort(key=lambda x: x[1], reverse=True)

                # Lấy top 5
                top_5 = [cand_id for cand_id, _ in scored_candidates[:5]]
                paper_predictions[b_key] = top_5

                total_predictions += 1

            except Exception as e:
                continue

            total_time += time.time() - start_time

        if total_predictions > 0:
            avg_time = total_time / total_predictions
            print(f"  [DONE] Generated {len(paper_predictions)} predictions for {paper_id} ({avg_time:.2f}s/entry)")

        # 6. Tạo kết quả
        partition = self.split_map.get(paper_id, "unlabeled")
        groundtruth = self.manual_labels.get(paper_id, {})

        if paper_predictions:
            return {
                "partition": partition,
                "groundtruth": groundtruth,
                "prediction": paper_predictions
            }

        return None

    def run_prediction(self):
        """Chạy prediction trên tất cả papers trong split"""
        # Chỉ xử lý papers có trong split
        paper_ids_in_split = list(self.split_map.keys())
        print(f"[INFO] Will process {len(paper_ids_in_split)} papers from split.json")

        processed_count = 0
        error_count = 0

        for paper_id in tqdm(paper_ids_in_split, desc="Predicting"):
            p_dir = self.proc_dir / paper_id

            if not p_dir.exists():
                tqdm.write(f"[WARNING] Paper {paper_id} not found in processed directory")
                error_count += 1
                continue

            try:
                if USE_TIMEOUT:
                    signal.alarm(120)  # Tăng timeout lên 120 giây

                result = self.process_one_paper(p_dir)

                if USE_TIMEOUT:
                    signal.alarm(0)

                if result and result['prediction']:
                    output_path = p_dir / "pred.json"
                    with open(output_path, 'w', encoding='utf-8') as f:
                        json.dump(result, f, indent=4)
                    processed_count += 1
                    tqdm.write(f"[DONE] Saved predictions for {paper_id}")
                else:
                    tqdm.write(f"[WARNING] No predictions for {paper_id}")
                    error_count += 1

                # Giải phóng bộ nhớ
                gc.collect()

            except TimeoutException:
                tqdm.write(f"⏰ TIMEOUT: {paper_id}")
                error_count += 1
            except Exception as e:
                tqdm.write(f"[ERROR] ERROR {paper_id}: {str(e)[:100]}")
                error_count += 1

        print(f"\n[INFO] PREDICTION SUMMARY:")
        print(f"   [DONE] Successfully processed: {processed_count}")
        print(f"   [ERROR] Errors/Timeouts: {error_count}")
        print(f"   📁 Total papers in split: {len(paper_ids_in_split)}")

        # Đặc biệt in thông tin test papers
        print(f"\n🔍 TEST PAPERS INFO:")
        manual_test = self.test_info.get("manual_test_paper")
        auto_test = self.test_info.get("auto_test_paper")

        if manual_test:
            pred_file = self.proc_dir / manual_test / "pred.json"
            if pred_file.exists():
                print(f"   • Manual test paper: {manual_test} + PREDICTIONS EXIST")
            else:
                print(f"   • Manual test paper: {manual_test} x NO PREDICTIONS")

        if auto_test:
            pred_file = self.proc_dir / auto_test / "pred.json"
            if pred_file.exists():
                print(f"   • Auto test paper: {auto_test} + PREDICTIONS EXIST")
            else:
                print(f"   • Auto test paper: {auto_test} x NO PREDICTIONS")

    def benchmark_performance(self):
        """Benchmark để kiểm tra hiệu suất"""
        import time

        # Test với một paper nhỏ
        test_paper = list(self.proc_dir.iterdir())[0]

        print("🧪 BENCHMARKING PERFORMANCE")
        print("=" * 50)

        # Test blocking strategy
        start = time.time()
        ref_json_path = test_paper / "references.json"
        clean_refs = self.ref_std.load_and_clean_references(ref_json_path)

        if clean_refs:
            test_text = "This is a test paper about machine learning"
            candidates = self._candidate_blocking(test_text, clean_refs, top_k=100)

            blocking_time = time.time() - start
            print(f"[INFO] Blocking Strategy:")
            print(f"   • Total candidates: {len(clean_refs)}")
            print(f"   • After blocking: {len(candidates)}")
            print(f"   • Blocking time: {blocking_time:.3f}s")
            print(f"   • Reduction: {100 - (len(candidates) / len(clean_refs) * 100):.1f}%")

        # Test feature calculation
        if candidates and len(candidates) > 0:
            start = time.time()
            features = self._calculate_features_for_pair_optimized(
                bib_text=test_text,
                cand_title="Machine Learning Review",
                cand_authors="John Smith, Jane Doe",
                cand_id=candidates[0],
                paper_id=test_paper.name,
                hierarchy_features={}
            )

            feature_time = time.time() - start
            print(f"\n⚡ Feature Calculation:")
            print(f"   • Features calculated: {len(features)}")
            print(f"   • Calculation time: {feature_time:.3f}s")
            print(f"   • Avg time per feature: {feature_time / len(features) * 1000:.1f}ms")

        print("=" * 50)


def main():
    """Main function"""
    RAW_DIR = Path("../data/raw")
    PROC_DIR = Path("../data/processed")
    MODEL_PATH = Path("../data/models/matcher_model.pkl")
    MANUAL_PATH = Path("../data/metadata/manual_labels.json")
    SPLIT_PATH = Path("../data/metadata/split.json")

    print("=" * 70)
    print(" BẮT ĐẦU PREDICTION PIPELINE")
    print("=" * 70)

    # Kiểm tra files
    required_files = [MODEL_PATH, SPLIT_PATH]
    missing_files = [f for f in required_files if not f.exists()]

    if missing_files:
        print("[ERROR] THIẾU FILE QUAN TRỌNG:")
        for f in missing_files:
            print(f"   - {f.name}")
        print("\n📋 Hãy chạy các bước sau:")
        print("   1. python train_model.py để tạo model và split.json")
        print("   2. python feature_engineering.py để tạo feature specs và TF-IDF")
        print("   3. Đảm bảo có file matcher_model.pkl")
        return

    print("[DONE] Tất cả file cần thiết đã sẵn sàng")
    print(f"   Model: {MODEL_PATH}")
    print(f"   Split: {SPLIT_PATH}")
    print(f"   Processed data: {PROC_DIR}")
    print()

    # Tạo predictor và chạy
    try:
        predictor = Predictor(RAW_DIR, PROC_DIR, MODEL_PATH, MANUAL_PATH, SPLIT_PATH)
        predictor.run_prediction()

        print("\n" + "=" * 70)
        print(" PREDICTION COMPLETED!")
        print("=" * 70)
        print("\n📝 TIẾP THEO:")
        print("   Chạy: python evaluate_mrr.py")
        print("   Để tính MRR và đánh giá model")
        print("=" * 70)

    except Exception as e:
        print(f"\n[ERROR] ERROR in prediction pipeline: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()