import json
import re
import unicodedata
from pathlib import Path
from typing import Dict,List,Any
# Import NLTK cho xử lý ngôn ngữ nâng cao
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer


class ReferenceStandardizer:
    """
    Class chịu trách nhiệm chuẩn hóa references.json.
    Phiên bản nâng cao: Stop-word removal, Stemming, Abbreviation expansion.
    """

    def __init__(self):
        # 1. Regex giữ lại chữ, số và khoảng trắng
        self.punctuation_re = re.compile(r'[^\w\s\d]')

        # 2. Tải NLTK data (chỉ tải lần đầu)
        try:
            self.stop_words = set(stopwords.words('english'))
        except LookupError:
            nltk.download('stopwords')
            self.stop_words = set(stopwords.words('english'))

        # 3. Stemmer (Cắt đuôi từ: algorithms -> algorithm)
        self.stemmer = PorterStemmer()

        # 4. Dictionary mở rộng từ viết tắt phổ biến trong bài báo
        self.abbreviations = {
            'proc': 'proceedings',
            'int': 'international',
            'conf': 'conference',
            'symp': 'symposium',
            'trans': 'transactions',
            'j': 'journal',
            'vol': 'volume',
            'no': 'number',
            'pp': 'pages',
            'ed': 'editor',
            'eds': 'editors',
            'dept': 'department',
            'tech': 'technical',
            'rep': 'report',
            'univ': 'university'
        }

    def expand_abbreviations(self, text: str) -> str:
        """Thay thế từ viết tắt bằng từ đầy đủ"""
        words = text.split()
        return " ".join([self.abbreviations.get(w, w) for w in words])

    def clean_text(self, text: str, use_stopword_removal=False, use_stemming=False) -> str:
        """
        Chuẩn hóa văn bản: Lowercase, bỏ dấu, bỏ ký tự lạ, (option) bỏ stopword, (option) stemming.
        """
        if not text: return ""

        # 1. Lowercase & Normalize
        text = text.lower()
        text = unicodedata.normalize('NFD', text)
        text = "".join([c for c in text if unicodedata.category(c) != 'Mn'])

        # 2. Thay thế dấu câu bằng khoảng trắng
        text = self.punctuation_re.sub(' ', text)

        # 3. Mở rộng từ viết tắt (Trước khi tách từ)
        # Lưu ý: Vì đã xóa dấu chấm ở bước 2 nên "proc." thành "proc" -> khớp dict
        text = self.expand_abbreviations(text)

        # 4. Tách từ để xử lý sâu hơn
        words = text.split()

        # 5. Stop-word Removal (Optional)
        if use_stopword_removal:
            words = [w for w in words if w not in self.stop_words]

        # 6. Stemming (Optional)
        if use_stemming:
            words = [self.stemmer.stem(w) for w in words]

        # Ghép lại thành chuỗi
        return " ".join(words)

    def normalize_authors(self, authors: List[str]) -> List[str]:
        """
        Chuẩn hóa tên tác giả: Không dùng stemming/stopword cho tên người.
        """
        clean_authors = []
        for author in authors:
            # Tên người chỉ cần clean cơ bản
            clean_name = self.clean_text(author, use_stopword_removal=False, use_stemming=False)
            if clean_name:
                clean_authors.append(clean_name)
        return clean_authors

    def parse_year(self, date_str: str) -> int:
        if not date_str: return 0
        try:
            match = re.search(r'(\d{4})', str(date_str))
            if match: return int(match.group(1))
            return 0
        except ValueError:
            return 0

    def load_and_clean_references(self, json_path: Path) -> Dict[str, Any]:
        """
        Hàm chính: Load -> Clean -> Tokenize -> Return.
        Tạo ra 2 bộ tokens:
        - title_tokens: Giữ nguyên từ gốc (để đọc hiểu).
        - stem_tokens: Đã cắt đuôi và bỏ stopword (để so sánh ML chính xác).
        """
        cleaned_refs = {}
        if not json_path.exists(): return {}

        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                raw_data = json.load(f)

            iterator = []
            if isinstance(raw_data, dict):
                iterator = raw_data.items()
            elif isinstance(raw_data, list):
                for item in raw_data:
                    if not isinstance(item, dict): continue
                    aid = item.get('arxivId') or item.get('paperId') or item.get('doi')
                    if aid: iterator.append((str(aid), item))

            for arxiv_id, meta in iterator:
                if not isinstance(meta, dict): continue

                raw_title = meta.get('title', '')
                raw_authors = meta.get('authors', [])
                if raw_authors and isinstance(raw_authors[0], dict):
                    raw_authors_list = [a.get('name', '') for a in raw_authors]
                else:
                    raw_authors_list = raw_authors

                raw_date = meta.get('submission_date') or meta.get('date') or meta.get('year', '')

                # --- XỬ LÝ ---
                # 1. Clean cơ bản (cho hiển thị và so sánh nhẹ)
                clean_title_basic = self.clean_text(raw_title, use_stopword_removal=False, use_stemming=False)

                # 2. Clean nâng cao (cho Feature Engineering - Jaccard/Cosine)
                # Bật Stopword + Stemming để tối ưu hóa việc so sánh
                clean_title_advanced = self.clean_text(raw_title, use_stopword_removal=True, use_stemming=True)

                clean_authors = self.normalize_authors(raw_authors_list)
                year = self.parse_year(raw_date)

                # Tokenize
                title_tokens = clean_title_basic.split()
                stem_tokens = clean_title_advanced.split()  # Đây là feature mạnh nhất

                all_authors_text = " ".join(clean_authors)
                author_tokens = list(set(all_authors_text.split()))

                cleaned_refs[arxiv_id] = {
                    "clean_title": clean_title_basic,
                    "title_tokens": title_tokens,
                    "stem_tokens": stem_tokens,  # <--- Mới: Dùng để tính similarity
                    "clean_authors": clean_authors,
                    "author_tokens": author_tokens,
                    "year": year,
                    "raw_title": raw_title,
                    "raw_authors": raw_authors_list
                }

        except Exception as e:
            print(f"Error processing {json_path}: {e}")
            return {}

        return cleaned_refs


if __name__ == "__main__":
    # 1. Cấu hình đường dẫn (Tự động tìm file nếu ID 2406-14361 không có)
    base_dir = Path("../data/processed")
    target_id = "2406-14361"
    file_path = base_dir / target_id / "references.json"

    # Logic dự phòng: Nếu không thấy file đích, tìm file bất kỳ để test
    if not file_path.exists():
        print(f"File '{file_path}' không tồn tại. Đang tìm file ngẫu nhiên trong {base_dir}...")
        all_refs = list(base_dir.rglob("references.json"))
        if all_refs:
            file_path = all_refs[0]  # Lấy file đầu tiên tìm thấy
        else:
            print("Không tìm thấy bất kỳ file references.json nào!")
            exit()

    print(f"Đang xử lý file: {file_path}")

    # 2. Khởi tạo và Chạy
    extractor = ReferenceStandardizer()
    clean_data = extractor.load_and_clean_references(file_path)

    print(f"Đã tải thành công {len(clean_data)} references.")

    # 3. In kết quả kiểm tra chi tiết (Inspection Report)
    if clean_data:
        # Lấy mẫu đầu tiên (hoặc random)
        first_id = list(clean_data.keys())[0]
        sample = clean_data[first_id]

        print("\n" + "=" * 60)
        print(f"BÁO CÁO KIỂM TRA DỮ LIỆU: ID {first_id}")
        print("=" * 60)

        print("1. SO SÁNH TITLE:")
        print(f"   Raw:      '{sample['raw_title']}'")
        print(f"   Basic:    '{sample['clean_title']}'")
        print(f"   Stemmed:  {sample['stem_tokens']}")
        # Stemmed phải thấy: 'proceedings' -> 'proceed', 'networks' -> 'network'

        print("-" * 60)

        print("2. SO SÁNH AUTHORS:")
        print(f"   Raw:      {sample['raw_authors']}")
        print(f"   Clean:    {sample['clean_authors']}")
        print(f"   Tokens:   {sample['author_tokens']}")
        # Tokens phải là tập hợp từ đơn lẻ: {'vaswani', 'a', 'shazeer', ...}

        print("-" * 60)

        print(f"3. METADATA KHÁC:")
        print(f" Year:     {sample['year']}")

        print("=" * 60)

        # Test nhanh tính năng mở rộng từ viết tắt
        print("\nTEST TÍNH NĂNG MỞ RỘNG TỪ VIẾT TẮT (Abbreviation):")
        test_abbr = "Proc. of Int. Conf. on AI"
        expanded = extractor.clean_text(test_abbr, use_stopword_removal=True, use_stemming=True)
        print(f"   Input:  '{test_abbr}'")
        print(f"   Output: '{expanded}'")
        # Mong đợi: 'proceed intern confer ai' (đã stem và expand)