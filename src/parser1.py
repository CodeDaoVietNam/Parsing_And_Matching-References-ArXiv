import re
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Tuple, Union
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
import nltk
from nltk.tokenize import sent_tokenize


class ParserLatex:
    # [UPDATE] Nhận paper_id vào class để tạo ID chuẩn theo yêu cầu Note 2
    def __init__(self, paper_id_prefix: str = ""):
        self.paper_id_prefix = paper_id_prefix

        # Regex pattern
        self.input_pattern = re.compile(r'\\(?:input|include)\{([^}]+)\}')
        self.header_pattern = re.compile(r'\\(chapter|section|subsection|subsubsection|paragraph|subparagraph)\*?\s*\{([^}]+)\}')
        self.figure_pattern = re.compile(
            r'\\begin\{(figure|table|algorithm)\*?\}(.*?)\\end\{(figure|table|algorithm)\*?\}', re.DOTALL)
        self.bibitem_pattern = re.compile(r'\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}(.*?)(?=\\bibitem|$)', re.DOTALL)
        # THÊM DÒNG NÀY - regex để phát hiện môi trường list
        self.list_pattern = re.compile(r'(\\begin\{itemize\}|\\begin\{enumerate\})', re.IGNORECASE)
        self.global_elements = {}
        self.element_id_map = {}
        self.element_counter = 0
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt', quiet=True)
        # Thêm pattern cho các môi trường toán học phổ biến
        self.math_environments = ["equation", "align", "gather", "multline", "eqnarray",
                                  "displaymath", "math", "displaystyle", "array"]

    def _generate_element_id(self, content: str) -> str:
        """
        Tạo ID duy nhất cho element, đảm bảo deduplication đúng
        """
        content_clean = content.strip()
        if not content_clean: return ""

        # Làm sạch triệt để để so sánh (giống nhau sau khi clean thì coi là trùng)
        content_for_hash = self._normalize_for_dedup(content_clean)
        content_hash = hashlib.md5(content_for_hash.encode('utf-8')).hexdigest()

        if content_hash not in self.global_elements:
            self.element_counter += 1
            self.global_elements[content_hash] = content_clean

            # Thêm prefix Paper ID vào element ID
            if self.paper_id_prefix:
                id_str = f"{self.paper_id_prefix}_elem_{self.element_counter}"
            else:
                id_str = f"elem_{self.element_counter}"

            self.element_id_map[content_hash] = id_str
            return id_str
        return self.element_id_map[content_hash]

    def _normalize_for_dedup(self, content: str) -> str:
        """
        Chuẩn hóa nội dung để so sánh deduplication
        Áp dụng các bước làm sạch để loại bỏ khác biệt formatting
        """
        # 1. Lowercase
        content = content.lower()

        # 2. Xóa khoảng trắng thừa, newlines
        content = re.sub(r'\s+', ' ', content)

        # 3. Xóa punctuation không cần thiết (giữ lại cho công thức toán)
        # Chỉ áp dụng cho text, không áp dụng cho math
        if not content.startswith('\\begin{equation'):
            content = re.sub(r'[^\w\s\$\\\{\}\(\)\[\]\=\+\-\*/]', '', content)

        # 4. Chuẩn hóa khoảng trắng xung quanh các ký tự đặc biệt
        content = re.sub(r'\s*([\=\+\-\*/])\s*', r'\1', content)

        return content.strip()

    def _clean_bib_text(self, text: str) -> str:
        text = re.sub(r'\\(textbf|textit|emph|textsc|texttt)\{([^}]+)\}', r'\2', text)
        text = re.sub(r'\\(newblock|url|doi|bibinfo)\{.*?\}', ' ', text)
        text = re.sub(r'\\(newblock|bf|it|em)', ' ', text)
        text = re.sub(r'[\{\}]', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def resolve_inputs(self, file_path: Path, root_dir: Path, visited: set = None) -> str:
        if visited is None: visited = set()
        file_resolve = file_path.resolve()
        if file_resolve in visited: return ""
        visited.add(file_resolve)

        if not file_path.exists():
            if file_path.with_suffix('.tex').exists():
                file_path = file_path.with_suffix('.tex')
            else:
                return ""
        if file_path.is_dir(): return ""

        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()

            def replace_input(match):
                sub_filename = match.group(1)
                sub_path = root_dir / sub_filename
                return self.resolve_inputs(sub_path, root_dir, visited)

            return self.input_pattern.sub(replace_input, content)
        except Exception:
            return ""

    def extract_and_convert_bibitems(self, text: str, root_dir: Path = None) -> Tuple[str, List[str]]:
        raw_entries = []

        found_in_text = False
        bib_env_match = re.search(r'\\begin\{thebibliography\}.*?\\end\{thebibliography\}', text, re.DOTALL)
        bib_content = ""
        if bib_env_match:
            bib_content = bib_env_match.group(0)
            text = text.replace(bib_content, '')
            found_in_text = True

        if not found_in_text and root_dir:
            bbl_files = list(root_dir.glob("*.bbl"))
            if bbl_files:
                try:
                    with open(bbl_files[0], 'r', encoding='utf-8', errors='ignore') as f:
                        bib_content = f.read()
                        found_in_text = True
                except:
                    pass

        if found_in_text:
            for match in self.bibitem_pattern.finditer(bib_content):
                key = match.group(1).strip()
                raw_info = match.group(2).strip()
                clean_info = self._clean_bib_text(raw_info)
                if len(clean_info) > 5:
                    raw_entries.append((key, clean_info))

        if not raw_entries and root_dir:
            bib_files = list(root_dir.glob("*.bib"))
            for bib_file in bib_files:
                try:
                    content = bib_file.read_text(encoding='utf-8', errors='ignore')
                    entries = re.findall(r'@\w+\s*\{([^,]+),(.*?)(?=@\w+\s*\{|$)', content, re.DOTALL)
                    for key, raw_body in entries:
                        title_match = re.search(r'(?:title|TITLE)\s*=\s*[\{"](.*?)(?<!\\)[\}"]', raw_body, re.DOTALL)
                        if title_match:
                            clean_title = self._clean_bib_text(title_match.group(1))
                            raw_entries.append((key.strip(), clean_title))
                except:
                    pass

        final_bib_entries = []
        content_map = {}
        key_replacement = {}

        for key, content in raw_entries:
            content_sig = hashlib.md5(content.lower().replace(" ", "").encode('utf-8')).hexdigest()
            if content_sig in content_map:
                primary_key = content_map[content_sig]
                if key != primary_key:
                    key_replacement[key] = primary_key
            else:
                content_map[content_sig] = key
                entry_str = f"@misc{{{key}, note = {{{content}}}}}"
                final_bib_entries.append(entry_str)

        if key_replacement:
            for old_k, new_k in key_replacement.items():
                pattern = re.compile(r'(\\cite\{.*?)(\b' + re.escape(old_k) + r'\b)(.*?\})')
                text = pattern.sub(r'\1' + new_k + r'\3', text)

        text = re.sub(r'\\bibliographystyle\{[^}]+\}', '', text)
        text = re.sub(r'\\bibliography\{[^}]+\}', '', text)
        text = re.sub(r'\\addbibresource\{[^}]+\}', '', text)

        return text, final_bib_entries

    # def clean_text(self, text: str) -> str:
    #     # 1. Xóa comments
    #     text = re.sub(r'(?<!\\)%.*', '', text)
    #
    #     # 2. Cắt bỏ Preamble & Post-content
    #     if "\\begin{document}" in text:
    #         text = text.split("\\begin{document}", 1)[1]
    #
    #     # 3. Xóa Metadata rác (ICML/IEEE/RevTeX)
    #     text = re.sub(r'\\twocolumn\[.*?\]', '', text, flags=re.DOTALL)
    #     text = re.sub(r'\\icml[a-zA-Z]+\{.*?\}', ' ', text)
    #     text = re.sub(r'\\print[a-zA-Z]+(\{.*?\})?', '', text)
    #     # [MỚI] Xóa widetext (thường gặp trong file của bạn)
    #     text = re.sub(r'\\begin\{widetext\}.*?\\end\{widetext\}', '', text, flags=re.DOTALL)
    #
    #     if "\\end{document}" in text:
    #         text = text.split("\\end{document}", 1)[0]
    #
    #     # 4. Xóa các lệnh cấu trúc chuẩn
    #     text = re.sub(r'\\(maketitle|tableofcontents|listoffigures|listoftables)', '', text)
    #     text = re.sub(r'\\(begin|end)\{abstract\}', '', text)
    #     text = re.sub(r'\\(begin|end)\{tcolorbox\}', '', text)
    #     text = re.sub(r'\\label\{[^}]+\}', '', text)
    #     text = re.sub(r'\\bibliographystyle\{[^}]+\}', '', text)
    #     text = re.sub(r'\\bibliography\{[^}]+\}', '', text)
    #
    #     # -----------------------------------------------------------
    #     # [FIX MỚI - QUAN TRỌNG] Xóa sạch khối Code Hình/Bảng (Bao gồm cả dấu *)
    #     # Thêm dấu \*? vào regex để bắt cả table* và table
    #     remove_envs = ["tikzpicture", "tabular", "minipage", "algorithm", "algorithmic", "table", "figure", "equation",
    #                    "align"]
    #     for env in remove_envs:
    #         # Regex này tìm \begin{env*}... \end{env*} và xóa sạch
    #         pattern = r'\\begin\{' + env + r'\*?\}.*?\\end\{' + env + r'\*?\}'
    #         text = re.sub(pattern, ' ', text, flags=re.DOTALL)
    #     # -----------------------------------------------------------
    #
    #     # 5. MATH NORMALIZATION
    #     text = re.sub(r'\\\((.*?)\\\)', r'$\1$', text, flags=re.DOTALL)
    #     text = re.sub(r'\\\[(.*?)\\\]', r'\\begin{equation}\1\\end{equation}', text, flags=re.DOTALL)
    #     text = re.sub(r'\$\$(.*?)\$\$', r'\\begin{equation}\1\\end{equation}', text, flags=re.DOTALL)
    #
    #     # 6. UNWRAP TEXT STYLING
    #     for _ in range(3):
    #         text = re.sub(
    #             r'\\(textbf|textit|emph|textsc|texttt|underline)\*?\{([^}]+)\}', r'\2',
    #             text)
    #     # 7. Xử lý rác còn lại (Cleanup cuối cùng)
    #     text = re.sub(r'\\cite\{[^}]+\}', '', text)
    #
    #     # [MỚI] Xóa các tàn dư của table/figure params (VD: table[htbp!])
    #     text = re.sub(r'(table|figure|algorithm)\[.*?\]', ' ', text)
    #
    #     # [MỚI] Xóa các từ khóa môi trường bị lọt lưới (chỉ còn chữ, mất lệnh)
    #     text = re.sub(r'\b(center|itemize|enumerate|tabular|widetext)\b', ' ', text)
    #
    #     text = re.sub(r'\\(item|vskip|hskip|vspace|hspace|centering|raggedright|url)', ' ', text)
    #     text = re.sub(r'\\[a-zA-Z]+', ' ', text)  # Xóa lệnh đơn lẻ còn sót
    #     text = re.sub(r'[\{\}]', '', text)  # Xóa ngoặc nhọn thừa
    #     text = re.sub(r'\s+', ' ', text).strip()  # Gộp khoảng trắng
    #
    #     return text

    def parse_hierarchy(self, text: str) -> Dict:
        levels = {'document': 0, 'chapter': 1, 'section': 2, 'subsection': 3,
                  'subsubsection': 4, 'paragraph': 5, 'subparagraph': 6}
        root = {"type": "document", "title": "root", "children": [], "content_ids": []}
        stack = [(0, root)]
        matches = list(self.header_pattern.finditer(text))
        last_pos = 0
        IGNORE_TITLES = ["references", "bibliography"]
        for match in matches:
            content_text = text[last_pos:match.start()]
            if content_text.strip():
                self._process_mixed_content(content_text, stack[-1][1])

            level_name = match.group(1)
            title = match.group(2)
            if any(ign in title.lower() for ign in IGNORE_TITLES):
                last_pos = match.end()
                continue

            current_level = levels.get(level_name, 6)
            new_node = {"type": level_name, "title": title, "children": [], "content_ids": []}
            while stack and stack[-1][0] >= current_level: stack.pop()
            stack[-1][1]["children"].append(new_node)
            stack.append((current_level, new_node))
            last_pos = match.end()

        if last_pos < len(text):
            self._process_mixed_content(text[last_pos:], stack[-1][1])
        return root

    def _process_mixed_content(self, text: str, parent_node: Dict):
        # Nếu không có môi trường list, xử lý toàn bộ text như một block
        if not self.list_pattern.search(text):
            parent_node["content_ids"].extend(self._process_block_content(text))
            return

        # Chia cắt dựa trên môi trường list
        parts = self.list_pattern.split(text)

        # Phần đầu tiên (trước khi có list)
        if parts[0].strip():
            parent_node["content_ids"].extend(self._process_block_content(parts[0]))

        # Xử lý các list
        for i in range(1, len(parts), 2):
            if i + 1 >= len(parts):
                break

            list_type = "itemize" if "itemize" in parts[i].lower() else "enumerate"
            list_content = parts[i + 1]

            # Tạo node list
            list_node = {"type": list_type, "title": list_type, "children": [], "content_ids": []}

            # Tách các item trong list
            # Tìm \item trong list_content
            items = re.split(r'\\item\s*', list_content)

            # Bỏ qua phần đầu tiên (nếu rỗng hoặc chỉ có khoảng trắng)
            for item_idx, item_text in enumerate(items):
                if item_idx == 0 and not item_text.strip():
                    continue

                item_text = item_text.strip()
                if not item_text:
                    continue

                # Loại bỏ \end{itemize} hoặc \end{enumerate} nếu có
                item_text = re.sub(r'\\end\{(itemize|enumerate)\}.*', '', item_text, flags=re.DOTALL)

                # Tạo node item
                item_node = {"type": "item", "title": f"Item {item_idx}", "children": [],
                             "content_ids": self._process_block_content(item_text)}
                list_node["children"].append(item_node)

            parent_node["children"].append(list_node)

        # Xử lý phần còn lại sau list (nếu có)
        last_idx = len(parts) - 1
        if last_idx > 0 and parts[last_idx].strip() and last_idx % 2 == 0:
            parent_node["content_ids"].extend(self._process_block_content(parts[last_idx]))

    def _process_block_content(self, text: str) -> List[str]:
        ids = []
        figures = []
        maths = []

        # 1. Tách Figure/Table với THÔNG TIN TYPE RÕ RÀNG
        def save_fig(match):
            fig_type = match.group(1).lower()  # 'figure', 'table', hoặc 'algorithm'
            fig_content = match.group(2)
            # CHUẨN HÓA: Chỉ lấy caption và loại bỏ LaTeX markup
            caption_match = re.search(r'\\caption\{([^}]*)\}', fig_content, re.DOTALL)
            caption = caption_match.group(1) if caption_match else "No caption"
            # Lưu với format chuẩn
            fig_data = f"[{fig_type.upper()}] {self._clean_text_sentence(caption)}"
            figures.append(fig_data)
            return f"__{fig_type.upper()}_BLOCK_{len(figures) - 1}__"

        text = self.figure_pattern.sub(save_fig, text)

        # 2. Tách Math Blocks và CHUẨN HÓA
        math_pattern_str = r'\\begin\{(' + '|'.join(self.math_environments) + r')\*?\}.*?\\end\{\1\*?\}'
        math_pattern = re.compile(math_pattern_str, re.DOTALL)

        def save_math(match):
            math_content = match.group(0)
            # CHUẨN HÓA: Xóa label, chỉ giữ công thức
            math_content = re.sub(r'\\label\{[^}]*\}', '', math_content)
            math_content = re.sub(r'\\begin\{equation\}', '', math_content)
            math_content = re.sub(r'\\end\{equation\}', '', math_content)
            math_content = re.sub(r'\s+', ' ', math_content).strip()
            maths.append(math_content)
            return f"__MATH_BLOCK_{len(maths) - 1}__"

        text = math_pattern.sub(save_math, text)

        # 3. Tách câu với NLTK
        try:
            sentences = sent_tokenize(text)
        except:
            sentences = re.split(r'(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\?|\!)\s', text)

        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue

            # Xử lý FIGURE/TABLE BLOCK
            fig_match = re.search(r'__(FIGURE|TABLE|ALGORITHM)_BLOCK_(\d+)__', sent)
            if fig_match:
                idx = int(fig_match.group(2))
                elem_id = self._generate_element_id(figures[idx])
                ids.append(elem_id)
                continue

            # Xử lý MATH BLOCK
            math_match = re.search(r'__MATH_BLOCK_(\d+)__', sent)
            if math_match:
                idx = int(math_match.group(1))
                # Chuẩn hóa công thức toán về format thống nhất
                normalized_math = f"\\begin{{equation}}{maths[idx]}\\end{{equation}}"
                elem_id = self._generate_element_id(normalized_math)
                ids.append(elem_id)
                continue

            # Xử lý CÂU VĂN BẢN - LÀM SẠCH KỸ
            sent_clean = self._clean_text_sentence(sent)
            if len(sent_clean) > 10:  # Ngưỡng cao hơn để loại bỏ fragment
                # Kiểm tra xem có phải chỉ là LaTeX commands không
                if not re.match(r'^[\\\{\}\[\]\$\^_\&\s]*$', sent_clean):
                    elem_id = self._generate_element_id(sent_clean)
                    ids.append(elem_id)

        return ids

    def export_json(self, hierarchies: Dict) -> Dict:
        """
        [CẬP NHẬT] Xuất JSON theo đúng format Listing 1 (Child -> Parent map)
        """
        final_elements = {v: self.global_elements[k] for k, v in self.element_id_map.items()}

        # Thêm tiêu đề của các node cấu trúc (Document, Section...) vào elements
        # Vì elements phải chứa cả nội dung leaf lẫn tiêu đề section
        flat_hierarchies = {}

        for version, root_node in hierarchies.items():
            # Dictionary lưu quan hệ: {Child_ID: Parent_ID}
            child_to_parent_map = {}

            # Hàm đệ quy để duyệt cây và làm phẳng
            def flatten_node(node, parent_id):
                # Tạo ID cho node cấu trúc hiện tại (nếu chưa có)
                # Dùng title + type để tạo hash unique cho node cấu trúc
                node_title = node.get("title", "")
                node_type = node.get("type", "")

                # Nếu là root, ta đặt ID cố định hoặc generate
                if node_type == 'document':
                    current_id = f"{self.paper_id_prefix}_root" if self.paper_id_prefix else "root"
                else:
                    # Tạo ID cho section/subsection dựa trên title
                    # (Lưu ý: Cách này đơn giản, thực tế có thể cần counter để tránh trùng title)
                    content_hash = hashlib.md5(f"{node_type}_{node_title}".encode('utf-8')).hexdigest()[:10]
                    current_id = f"{self.paper_id_prefix}_{node_type}_{content_hash}"

                # 1. Lưu nội dung node này vào bảng Elements
                final_elements[current_id] = node_title

                # 2. Lưu quan hệ Con -> Cha vào Hierarchy (trừ Root không có cha)
                if parent_id:
                    child_to_parent_map[current_id] = parent_id

                # 3. Xử lý các content_ids (Leaf nodes: Câu văn, hình ảnh...)
                # Chúng là con trực tiếp của node hiện tại
                for leaf_id in node.get("content_ids", []):
                    child_to_parent_map[leaf_id] = current_id

                # 4. Đệ quy xuống các node con (Subsections, Itemizes...)
                for child_node in node.get("children", []):
                    flatten_node(child_node, current_id)

            # Bắt đầu làm phẳng từ Root
            flatten_node(root_node, None)  # Root không có cha

            flat_hierarchies[version] = child_to_parent_map

        return {
            "elements": final_elements,
            "hierarchy": flat_hierarchies
        }

    def _clean_figure_content(self, content: str) -> str:
        """Làm sạch nội dung figure/table"""
        # Xóa caption và label
        content = re.sub(r'\\caption\{[^}]*\}', '', content)
        content = re.sub(r'\\label\{[^}]*\}', '', content)
        # Xóa comments
        content = re.sub(r'(?<!\\)%.*', '', content)
        # Xóa khoảng trắng thừa
        content = re.sub(r'\s+', ' ', content).strip()
        return content

    def _normalize_math_block(self, math_content: str) -> str:
        """Chuẩn hóa khối công thức toán"""
        # 1. Xóa label
        math_content = re.sub(r'\\label\{[^}]*\}', '', math_content)

        # 2. Chuẩn hóa các dạng display math về \begin{equation}...\end{equation}
        # Nếu đã là equation environment thì giữ nguyên
        if not math_content.startswith('\\begin{equation'):
            # Chuyển \[...\] hoặc $$...$$ về equation
            math_content = re.sub(r'\\\[(.*?)\\\]', r'\\begin{equation}\1\\end{equation}',
                                  math_content, flags=re.DOTALL)
            math_content = re.sub(r'\$\$(.*?)\$\$', r'\\begin{equation}\1\\end{equation}',
                                  math_content, flags=re.DOTALL)

        # 3. Xóa comments
        math_content = re.sub(r'(?<!\\)%.*', '', math_content)

        # 4. Chuẩn hóa khoảng trắng
        math_content = re.sub(r'\s+', ' ', math_content).strip()

        return math_content

    def _clean_text_sentence(self, text: str) -> str:
        """Làm sạch câu văn bản cho leaf node - TRIỆT ĐỂ"""
        # Loại bỏ các lệnh LaTeX không cần thiết
        text = re.sub(r'\\(textbf|textit|emph|textsc|texttt|underline)\{([^}]+)\}', r'\2', text)
        text = re.sub(r'\\label\{[^}]*\}', '', text)
        text = re.sub(r'\\ref\{[^}]*\}', '', text)
        text = re.sub(r'\\cite\{[^}]*\}', '', text)

        # Loại bỏ các thẻ figure/table với parameters
        text = re.sub(r'figure\[.*?\]', '', text)
        text = re.sub(r'table\[.*?\]', '', text)

        # Loại bỏ các commands formatting
        text = re.sub(r'\\(centering|raggedright|hspace|vspace|noindent)', '', text)

        # Loại bỏ comments
        text = re.sub(r'(?<!\\)%.*', '', text)

        # Loại bỏ các ký tự LaTeX đặc biệt nhưng GIỮ LẠI công thức toán
        # Chỉ áp dụng cho phần không phải công thức toán
        if not ('$' in text or '\\begin{equation}' in text):
            text = re.sub(r'[{}]', '', text)

        # Loại bỏ khoảng trắng thừa
        text = re.sub(r'\s+', ' ', text).strip()

        return text

    def normalize_math_early(self, text: str) -> str:
        """
        Chuẩn hóa toán học TRƯỚC KHI xử lý hierarchy
        Đây là bước chuẩn hóa độc lập, không làm sạch văn bản
        """
        # 1. Inline math: \(...\) → $...$
        text = re.sub(r'\\\((.*?)\\\)', r'$\1$', text, flags=re.DOTALL)

        # 2. Display math: \[...\] → \begin{equation}...\end{equation}
        text = re.sub(r'\\\[(.*?)\\\]', r'\\begin{equation}\1\\end{equation}', text, flags=re.DOTALL)

        # 3. $$...$$ → \begin{equation}...\end{equation}
        text = re.sub(r'\$\$(.*?)\$\$', r'\\begin{equation}\1\\end{equation}', text, flags=re.DOTALL)

        # 4. Các môi trường toán học khác: đảm bảo format thống nhất
        for env in self.math_environments:
            if env != 'equation':  # equation đã chuẩn
                pattern = r'\\begin\{' + env + r'\*?\}(.*?)\\end\{' + env + r'\*?\}'
                replacement = r'\\begin{equation}\1\\end{equation}'
                text = re.sub(pattern, replacement, text, flags=re.DOTALL)

        return text

    def clean_text(self, text: str) -> str:
        """
        Làm sạch văn bản SAU KHI đã chuẩn hóa toán học
        Không chuẩn hóa toán học ở đây nữa
        """
        # 1. Xóa comments
        text = re.sub(r'(?<!\\)%.*', '', text)

        # 2. Cắt bỏ Preamble & Post-content
        if "\\begin{document}" in text:
            text = text.split("\\begin{document}", 1)[1]

        # 3. Xóa Metadata rác
        text = re.sub(r'\\twocolumn\[.*?\]', '', text, flags=re.DOTALL)
        text = re.sub(r'\\print[a-zA-Z]+(\{.*?\})?', '', text)

        # Xóa môi trường widetext nhưng giữ nội dung
        text = re.sub(r'\\begin\{widetext\}', '', text)
        text = re.sub(r'\\end\{widetext\}', '', text)

        if "\\end{document}" in text:
            text = text.split("\\end{document}", 1)[0]

        # 4. Xóa các lệnh cấu trúc KHÔNG dùng cho Hierarchy
        text = re.sub(r'\\(maketitle|tableofcontents|listoffigures|listoftables)', '', text)
        text = re.sub(r'\\(begin|end)\{abstract\}', '', text)
        text = re.sub(r'\\label\{[^}]+\}', '', text)
        text = re.sub(r'\\bibliographystyle\{[^}]+\}', '', text)
        text = re.sub(r'\\bibliography\{[^}]+\}', '', text)

        # 5. Xóa các môi trường GÂY NHIỄU (giữ figure/table/math cho parser)
        remove_envs = ["tikzpicture", "tabular", "minipage", "algorithmic"]
        for env in remove_envs:
            pattern = r'\\begin\{' + env + r'\*?\}.*?\\end\{' + env + r'\*?\}'
            text = re.sub(pattern, ' ', text, flags=re.DOTALL)

        # 6. UNWRAP TEXT STYLING (giữ lại section/subsection)
        for _ in range(3):
            text = re.sub(
                r'\\(textbf|textit|emph|textsc|texttt|underline)\*?\{([^}]+)\}', r'\2',
                text)

        # 7. Xử lý rác còn lại
        text = re.sub(r'\\cite\{[^}]+\}', '', text)

        # 8. Xóa tham số của table/figure nhưng GIỮ LẠI lệnh \begin
        text = re.sub(r'(?<=\\begin\{figure\})\s*\[.*?\]', '', text)
        text = re.sub(r'(?<=\\begin\{table\})\s*\[.*?\]', '', text)

        # 9. Xóa các lệnh Spacing/Formatting
        text = re.sub(r'\\(item|vskip|hskip|vspace|hspace|centering|raggedright|url|noindent)', ' ', text)

        # 10. GIỮ LẠI các lệnh cấu trúc quan trọng
        keep_cmds = r'(chapter|section|subsection|subsubsection|paragraph|subparagraph|begin|end|item)'
        text = re.sub(r'\\(?!' + keep_cmds + r')[a-zA-Z]+', ' ', text)

        text = re.sub(r'\s+', ' ', text).strip()

        return text


def process_single_paper(paper_dir: Path, output_root: Path) -> str:
    try:
        paper_id = paper_dir.name
        paper_output_dir = output_root / paper_id
        paper_output_dir.mkdir(parents=True, exist_ok=True)

        for f_name in ["metadata.json", "references.json"]:
            src_file = paper_dir / f_name
            if src_file.exists(): shutil.copy2(src_file, paper_output_dir / f_name)

        tex_dir = paper_dir / "tex"
        if not tex_dir.exists(): return f"Skipped (PDF-only): {paper_id}"

        parser = ParserLatex(paper_id_prefix=paper_id)

        versions_hierarchy = {}
        has_content = False
        all_bib_entries = []

        version_dirs = sorted([d for d in tex_dir.iterdir() if d.is_dir()])
        for version_dir in version_dirs:
            tex_files = list(version_dir.rglob("*.tex"))
            if not tex_files: continue
            real_main_file = None
            for f in tex_files:
                try:
                    if "\\begin{document}" in f.read_text(encoding='utf-8', errors='ignore'):
                        real_main_file = f;
                        break
                except:
                    continue
            if not real_main_file and tex_files:
                real_main_file = max(tex_files, key=lambda f: f.stat().st_size)
            if not real_main_file: continue

            full_text = parser.resolve_inputs(real_main_file, version_dir)
            full_text, bib_entries = parser.extract_and_convert_bibitems(full_text, root_dir=version_dir)
            all_bib_entries.extend(bib_entries)

            # QUAN TRỌNG: Chuẩn hóa toán học TRƯỚC
            full_text = parser.normalize_math_early(full_text)

            # Làm sạch văn bản (không chuẩn hóa toán ở đây)
            clean_text = parser.clean_text(full_text)

            # Parse hierarchy
            versions_hierarchy[version_dir.name.split("v")[-1]] = parser.parse_hierarchy(clean_text)
            has_content = True

        if has_content:
            final_output = parser.export_json(versions_hierarchy)
            with open(paper_output_dir / "hierarchy.json", "w", encoding="utf-8") as f:
                json.dump(final_output, f, ensure_ascii=False, indent=4)

            unique_bibs = sorted(list(set(all_bib_entries)))
            if unique_bibs:
                with open(paper_output_dir / "refs.bib", "w", encoding="utf-8") as f:
                    f.write("\n\n".join(unique_bibs))
            return f"Success: {paper_id}"
        else:
            return f"Empty: {paper_id}"
    except Exception as e:
        return f"Error {paper_dir.name}: {str(e)}"


def main_batch_processing():
    import sys
    if len(sys.argv) > 1:
        OUTPUT_DIR = Path(sys.argv[1])
    else:
        OUTPUT_DIR = Path("../data/processed")

    INPUT_DIR = Path("../data/raw")
    if not INPUT_DIR.exists(): return

    all_papers = [p for p in INPUT_DIR.iterdir() if p.is_dir()]
    with ProcessPoolExecutor() as executor:
        futures = {executor.submit(process_single_paper, p, OUTPUT_DIR): p.name for p in all_papers}
        for _ in tqdm(as_completed(futures), total=len(all_papers)): pass


if __name__ == "__main__":
    main_batch_processing()