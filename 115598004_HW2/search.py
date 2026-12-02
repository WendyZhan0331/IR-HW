
"""讀取倒排索引，解析使用者查詢並依相關度排序文件。"""

import math
import re
import sqlite3
import fnmatch
import heapq
import jellyfish
import nltk
from pathlib import Path
from collections import Counter, defaultdict
from nltk.corpus import stopwords as nltk_stopwords
from nltk.stem import PorterStemmer
from typing import TypedDict

if __package__:
    from . import config
else:
    import config

BASE = Path(__file__).resolve().parent
# TOKEN 擷取一般英文／Unicode 詞語，允許詞中包含連字號或撇號。
TOKEN = re.compile(r"[^\W_]+(?:[-'’][^\W_]+)*", re.UNICODE)
# 倒排索引每行中的文件編號、詞頻及詞語出現位置。
POSTING = re.compile(rb"(\d{5}), (\d+): <([^>]*)>")
# 查詢語法的詞法規則；順序讓較特殊的運算式先被辨識。
LEX = re.compile(
    r'\s+|"[^"]*"|(?:SUBSTR|SPELL|SOUND)\([^()]*\)'
    r'|NEAR/\d+|[()]|[^\s()"]+', re.I
)

STOPWORDS = set()

if config.REMOVE_STOPWORDS:
    try:
        STOPWORDS = set(nltk_stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords")
        STOPWORDS = set(nltk_stopwords.words("english"))

STEMMER = PorterStemmer() if config.APPLY_STEMMING else None


class SearchResult(TypedDict):
    doc_id: str
    rank: int
    similarity_score: float


def normalize_token(token):
    """依照索引設定正規化單一詞項；停用詞回傳 None。"""
    word = token.casefold()

    if config.REMOVE_STOPWORDS and word in STOPWORDS:
        return None

    return STEMMER.stem(word) if STEMMER else word


def tokenize(text):
    """套用與 HW1 相同的停用詞移除及 stemming 後回傳查詢詞。"""
    words = []

    for match in TOKEN.finditer(text):
        word = normalize_token(match.group())
        if word is not None:
            words.append(word)

    return words


def tokenize_phrase(text):
    """回傳正規化片語詞項及其原始 token 位置。"""
    words = []
    positions = []

    for position, match in enumerate(TOKEN.finditer(text)):
        word = normalize_token(match.group())
        if word is not None:
            words.append(word)
            positions.append(position)

    return words, positions


def weight(tf, idf):
    """計算對數詞頻與 IDF 的乘積，作為 TF-IDF 權重。"""
    return (1 + math.log10(tf)) * idf if tf > 0 else 0


def grams(word, n=3):
    """將詞語拆成長度為 n 的連續字元片段，供近似比對使用。"""
    if len(word) < n:
        return {word}
    return {word[i:i+n] for i in range(len(word)-n+1)}


class SearchEngine:
    def __init__(self, folder):
        """載入索引文件與 SQLite 快取，準備搜尋所需的狀態。"""
        self.folder = Path(folder)
        self.path = self.folder / "postings.txt"

        # 三個索引檔需位於同一目錄；資料不完整時立即回報錯誤。
        for name in ("postings.txt", "dictionary.tsv", "documents.tsv"):
            if not (self.folder / name).is_file():
                raise FileNotFoundError(f"找不到 {name}")

        # 讀取文件清單（略過標題列），用於文件總數及 NOT 查詢。
        with (self.folder / "documents.tsv").open(
            encoding="utf-8-sig"
        ) as f:
            next(f)
            self.docids = {
                line.split("\t", 1)[0]
                for line in f if line.strip()
            }

        self.N = len(self.docids)
        # terms 儲存詞語在 postings.txt 的位置；norms 儲存文件向量長度；
        # meta 用來判斷快取是否仍對應目前的索引檔。
        self.db = sqlite3.connect(
            self.folder / "search_cache_bonus.sqlite3"
        )

        self.db.execute(
            "CREATE TABLE IF NOT EXISTS terms "
            "(term TEXT PRIMARY KEY, df INTEGER, offset INTEGER)"
        )
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS norms "
            "(docid TEXT PRIMARY KEY, norm REAL)"
        )
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS meta "
            "(key TEXT PRIMARY KEY, value TEXT)"
        )

        # 檔案大小、修改時間與文件數組成索引簽章；變動時重建快取。
        stat = self.path.stat()
        signature = f"{stat.st_size}:{stat.st_mtime_ns}:{self.N}:bonus-v2"
        old = self.db.execute(
            "SELECT value FROM meta WHERE key='signature'"
        ).fetchone()

        if not old or old[0] != signature:
            self.build_cache(signature)

        # postings 與位置資訊採用按需讀取，並分別以字典快取。
        self.norms = dict(self.db.execute("SELECT * FROM norms"))
        self.file = self.path.open("rb")
        self.post_cache = {}
        self.pos_cache = {}
        self.ngram_index = None
        self.vocabulary = None
        self.phonetic_index = None
        self.rewrites = []

        count = self.db.execute(
            "SELECT COUNT(*) FROM terms"
        ).fetchone()[0]

        print(f"Documents: {self.N:,}")
        print(f"Dictionary Terms: {count:,}")
        print("Index loaded successfully.\n")

    # 1. 建立快取
    def build_cache(self, signature):
        """掃描倒排索引，建立詞語位移表及每份文件的向量長度。"""
        print("Building search cache...")
        squared = defaultdict(float)
        batch = []

        with self.db:
            self.db.execute("DELETE FROM terms")
            self.db.execute("DELETE FROM norms")

            # 以二進位逐行讀取，記下每個詞條在檔案中的起始位移，
            # 之後即可 seek 到指定詞條，而不必載入整份索引。
            with self.path.open("rb") as f:
                while True:
                    offset = f.tell()
                    line = f.readline()
                    if not line:
                        break

                    head, sep, _ = line.partition(b": <")
                    if not sep:
                        raise ValueError("Postings 格式錯誤")

                    term, df = head.rsplit(b", ", 1)
                    df = int(df)
                    batch.append((term.decode("utf-8"), df, offset))

                    if len(batch) >= 4000:
                        self.db.executemany(
                            "INSERT INTO terms VALUES (?, ?, ?)", batch
                        )
                        batch.clear()

                    # 對每個出現的詞計算文件權重平方，最後加總後開根號，
                    # 得到文件向量的長度（用於餘弦相似度）。
                    idf = math.log10(self.N / df) if df else 0

                    if idf:
                        for m in POSTING.finditer(line):
                            docid = m[1].decode("ascii")
                            tf = int(m[2])
                            squared[docid] += weight(tf, idf) ** 2

            if batch:
                self.db.executemany(
                    "INSERT INTO terms VALUES (?, ?, ?)", batch
                )

            self.db.executemany(
                "INSERT INTO norms VALUES (?, ?)",
                ((doc, math.sqrt(v)) for doc, v in squared.items())
            )

            self.db.execute(
                "INSERT OR REPLACE INTO meta VALUES ('signature', ?)",
                (signature,)
            )

        print("Search cache created.\n")

    # 2. 讀取 TF 或 Positions
    def get_postings(self, term, positions=False):
        """讀取詞語的倒排資料；可回傳詞頻或詞語在文件中的位置。"""
        cache = self.pos_cache if positions else self.post_cache

        # 先查記憶體快取，避免重複讀取索引檔。
        if term in cache:
            return cache[term]

        row = self.db.execute(
            "SELECT df, offset FROM terms WHERE term=?", (term,)
        ).fetchone()

        if not row:
            # 詞語不在字典中時以空結果快取，避免反覆查詢資料庫。
            cache[term] = (0, {})
            return cache[term]

        df, offset = row
        self.file.seek(offset)
        line = self.file.readline()

        # postings 行格式為「文件 ID、詞頻、位置清單」；
        # 片語／NEAR 搜尋需要位置，其餘搜尋只需要詞頻。
        if positions:
            data = {
                m[1].decode("ascii"): [
                    int(p) for p in m[3].split(b",") if p.strip()
                ]
                for m in POSTING.finditer(line)
            }
        else:
            data = {
                m[1].decode("ascii"): int(m[2])
                for m in POSTING.finditer(line)
            }

        cache[term] = (df, data)
        return df, data

    def get_df(self, term):
        """查詢詞語的文件頻率（包含該詞的文件數）。"""
        row = self.db.execute(
            "SELECT df FROM terms WHERE term=?", (term,)
        ).fetchone()
        return row[0] if row else 0

    # 3. N-gram Index
    def build_ngram(self):
        """建立 N-gram 到詞彙表的反向索引，供模糊候選搜尋使用。"""
        if self.ngram_index is not None:
            return

        print("Building N-gram Index...")

        self.vocabulary = [
            row[0] for row in self.db.execute("SELECT term FROM terms")
        ]

        index = defaultdict(set)

        # 每個詞會被加入其所有字元片段對應的集合。
        for word in self.vocabulary:
            for gram in grams(word):
                index[gram].add(word)

        self.ngram_index = index
        print("N-gram Index ready.\n")

    def ngram_candidates(self, text):
        """找出包含輸入文字所有 N-gram 的候選詞。"""
        self.build_ngram()

        # 短於 n 的文字沒有足夠片段可縮小範圍，只能檢查整個詞彙表。
        if len(text) < 3:
            return self.vocabulary

        lists = [
            self.ngram_index.get(g, set())
            for g in grams(text)
        ]

        if not lists or not all(lists):
            return set()

        return set.intersection(*lists)

    # 4. Wildcard / Substring
    def expand(self, pattern, substring=False):
        """將萬用字元或子字串模式展開成符合條件的索引詞。"""
        pattern = pattern.casefold()

        if substring:
            if not pattern:
                raise ValueError("SUBSTR 不能為空")

            # 先用 N-gram 篩選候選詞，再做完整子字串檢查。
            candidates = self.ngram_candidates(pattern)
            matches = [w for w in candidates if pattern in w]
        else:
            # 使用模式中最長的固定片段找候選詞，再由 fnmatch 驗證整個模式。
            fixed = max(re.split(r"[*?]", pattern), key=len)
            candidates = self.ngram_candidates(fixed)
            matches = [
                w for w in candidates
                if fnmatch.fnmatchcase(w, pattern)
            ]

        # 限制展開規模，避免查詢過寬時產生過多詞與文件。
        if len(matches) > 5000:
            raise ValueError("匹配詞超過 5000，請縮小查詢範圍")

        return sorted(matches)

    # 5. Phrase Search
    def phrase_docs(self, terms, positions=None):
        """回傳依照指定順序且位置連續出現所有詞語的文件。"""
        data = [self.get_postings(t, True)[1] for t in terms]

        if not data:
            return set()

        if positions is None:
            positions = list(range(len(terms)))

        # 先取所有詞都出現的文件，再比較它們的位置是否連續。
        common = set(data[0])

        for d in data[1:]:
            common &= set(d)

        result = set()

        for doc in common:
            # 使用原始 token 位移，保留被移除停用詞留下的位置間隔。
            starts = {p - positions[0] for p in data[0][doc]}

            for position, postings in zip(positions[1:], data[1:]):
                starts &= {p - position for p in postings[doc]}

                if not starts:
                    break

            if starts:
                result.add(doc)

        return result

    # 6. Proximity Search
    def near_docs(self, first, second, distance):
        """回傳兩個詞在同一文件中相距不超過指定距離的文件。"""
        a = self.get_postings(first, True)[1]
        b = self.get_postings(second, True)[1]
        result = set()

        for doc in a.keys() & b.keys():
            left = sorted(a[doc])
            right = sorted(b[doc])
            i = j = 0

            # 兩份位置清單已排序，用雙指標比較，避免逐一比對所有位置組合。
            while i < len(left) and j < len(right):
                diff = abs(left[i] - right[j])

                if 0 < diff <= distance:
                    result.add(doc)
                    break

                if left[i] < right[j]:
                    i += 1
                else:
                    j += 1

        return result

    # 7. Spell Correction：比較候選詞，不再直接返回錯字
    def spell_correct(self, word):
        """以 N-gram 篩選候選詞，再用編輯距離與詞頻決定修正結果。"""
        word = word.casefold()
        self.build_ngram()

        # 搜尋共享 N-gram 的候選詞
        candidates = {word} if self.get_df(word) else set()

        for gram in grams(word):
            candidates.update(self.ngram_index.get(gram, set()))

        options = []

        # 排除長度差異過大的詞，並只保留編輯距離不超過 2 的候選詞。
        for candidate in candidates:
            if abs(len(candidate) - len(word)) > 2:
                continue

            distance = jellyfish.levenshtein_distance(
                word, candidate
            )

            if distance <= 2:
                df = self.get_df(candidate)
                if df:
                    options.append((candidate, distance, df))

        if not options:
            raise ValueError(f"找不到 {word} 的拼字候選")

        original_df = self.get_df(word)

        # 尋找距離最近的其他拼法
        alternatives = [
            x for x in options if x[0] != word
        ]

        if not alternatives:
            corrected = word
        else:
            min_distance = min(x[1] for x in alternatives)

            nearest = [
                x for x in alternatives
                if x[1] == min_distance
            ]

            # 距離相同，優先選較常見的詞
            best = max(nearest, key=lambda x: (x[2], x[0]))
            candidate, distance, candidate_df = best

            # 如果原詞也存在，只有當候選詞明顯
            # 更常見時才取代，避免過度修正。
            if original_df and candidate_df < original_df * 10:
                corrected = word
            else:
                corrected = candidate

        self.rewrites.append(
            f"Correction: {word} -> {corrected}"
        )
        self.rewrites.append(
            f"Effective Query: {corrected}"
        )

        return corrected

    # 8. Phonetic Correction：搜尋同音候選詞的聯集
    def sound_correct(self, word):
        """以 Metaphone 找出近似發音詞，並依距離與詞頻選出候選集合。"""
        word = word.casefold()

        if not re.fullmatch(r"[a-z]+", word):
            raise ValueError("SOUND 只支援英文字母")

        # 同音索引只在首次需要時建立，之後重複使用。
        if self.phonetic_index is None:
            print("Building Phonetic Index...")

            index = defaultdict(list)

            for term, df in self.db.execute(
                "SELECT term, df FROM terms"
            ):
                if re.fullmatch(r"[a-z]+", term):
                    code = jellyfish.metaphone(term)

                    if code:
                        index[code].append((term, df))

            self.phonetic_index = index
            print("Phonetic Index ready.\n")

        code = jellyfish.metaphone(word)
        choices = self.phonetic_index.get(code, [])

        # 只保留距離合理的同音候選詞
        options = []

        for candidate, df in choices:
            distance = jellyfish.levenshtein_distance(
                word, candidate
            )

            if distance <= 3:
                options.append((candidate, distance, df))

        if not options:
            raise ValueError(f"找不到 {word} 的發音候選")

        # 編輯距離小者優先，接著看 DF
        options.sort(key=lambda x: (x[1], -x[2], x[0]))

        # 避免過多候選詞，最多選 10 個
        selected = [x[0] for x in options[:10]]

        self.rewrites.append(
            f"Metaphone Code: {code}"
        )
        self.rewrites.append(
            "Phonetic Candidates: " + ", ".join(selected)
        )
        self.rewrites.append(
            "Effective Query: " + " OR ".join(selected)
        )

        return selected

    # 9. Query Parser
    def parse(self, query):
        """將查詢字串切成 token，並依運算子優先序建立查詢語法樹。"""
        tokens = []
        end = 0

        # 確認每個字元都被詞法規則涵蓋，避免非法字元被靜默忽略。
        for m in LEX.finditer(query):
            if m.start() != end:
                raise ValueError("查詢語法錯誤")

            end = m.end()

            if not m.group().isspace():
                tokens.append(m.group())

        if end != len(query) or not tokens:
            raise ValueError("查詢不可為空或包含非法字元")

        self.tokens = tokens
        self.i = 0
        self.rewrites = []

        # 由最低優先序的 OR 開始遞迴解析，其他解析函式逐層處理優先運算式。
        node = self.parse_or()

        if self.i != len(tokens):
            raise ValueError(
                f"多餘的查詢內容：{tokens[self.i]}"
            )

        return node

    def peek(self):
        """查看目前 token；若已到結尾則回傳 None。"""
        return self.tokens[self.i] if self.i < len(self.tokens) else None

    def take(self):
        """取出目前 token 並將解析位置往前移一格。"""
        token = self.peek()
        self.i += 1
        return token

    def parse_or(self):
        """解析 OR；其優先序低於 AND。"""
        node = self.parse_and()

        while self.peek() and self.peek().upper() == "OR":
            self.take()
            node = ("OR", node, self.parse_and())

        return node

    def parse_and(self):
        """解析 AND 運算式。"""
        node = self.parse_group()

        while self.peek() and self.peek().upper() == "AND":
            self.take()
            node = ("AND", node, self.parse_group())

        return node

    def parse_group(self):
        # 保留原本一般多詞查詢採 OR 的行為
        """解析一組連續查詢詞；一般空白分隔的詞預設以 OR 串接。"""
        node = self.parse_near()

        while (
            self.peek() is not None
            and self.peek() != ")"
            and self.peek().upper() not in ("AND", "OR")
        ):
            node = ("OR", node, self.parse_near())

        return node

    def parse_near(self):
        """解析 NEAR/k，並確認兩側都是單一詞項且距離至少為 1。"""
        node = self.parse_unary()

        while self.peek() and re.fullmatch(
            r"NEAR/\d+", self.peek(), re.I
        ):
            k = int(self.take().split("/")[1])
            right = self.parse_unary()

            if k < 1 or node[0] != "TERM" or right[0] != "TERM":
                raise ValueError("NEAR/k 兩側必須是單字，k >= 1")

            node = ("NEAR", node[1], right[1], k)

        return node

    def parse_unary(self):
        """解析 NOT、括號、片語、特殊函式、萬用字元或一般詞項。"""
        t = self.peek()

        if t is None or t == ")" or t.upper() in ("AND", "OR"):
            raise ValueError("缺少查詢詞或括號不完整")

        if t.upper() == "NOT":
            self.take()
            return ("NOT", self.parse_unary())

        if t == "(":
            self.take()
            node = self.parse_or()

            if self.peek() != ")":
                raise ValueError("缺少右括號")

            self.take()
            return node

        self.take()

        # 雙引號內容成為片語；特殊函式在解析階段即轉成索引詞清單。
        if t.startswith('"'):
            words, positions = tokenize_phrase(t[1:-1])
            if not words:
                raise ValueError("空片語")
            return ("PHRASE", words, positions)

        m = re.fullmatch(r"SUBSTR\(([^()]*)\)", t, re.I)
        if m:
            return ("EXPAND", self.expand(m[1], True))

        m = re.fullmatch(r"SPELL\(([^()]*)\)", t, re.I)
        if m:
            words = tokenize(m[1])
            if len(words) != 1:
                raise ValueError("SPELL 必須輸入單字")
            return ("TERM", self.spell_correct(words[0]))

        m = re.fullmatch(r"SOUND\(([^()]*)\)", t, re.I)
        if m:
            words = tokenize(m[1])
            if len(words) != 1:
                raise ValueError("SOUND 必須輸入單字")
            return ("EXPAND", self.sound_correct(words[0]))

        if "*" in t or "?" in t:
            if not re.fullmatch(r"[\w'’*?\-]+", t):
                raise ValueError("Wildcard 格式錯誤")
            return ("EXPAND", self.expand(t))

        words = tokenize(t)
        if not words:
            raise ValueError(f"無效查詢詞：{t}")

        node = ("TERM", words[0])

        for w in words[1:]:
            node = ("OR", node, ("TERM", w))

        return node

    # 10. 找候選文件
    def candidates(self, node):
        """依查詢語法樹遞迴計算符合條件的文件 ID 集合。"""
        kind = node[0]

        if kind == "TERM":
            return set(self.get_postings(node[1])[1])

        if kind == "EXPAND":
            docs = set()
            for term in node[1]:
                docs.update(self.get_postings(term)[1])
            return docs

        if kind == "PHRASE":
            return self.phrase_docs(node[1], node[2])

        if kind == "NEAR":
            return self.near_docs(node[1], node[2], node[3])

        if kind == "NOT":
            return self.docids - self.candidates(node[1])

        # 布林運算透過集合交集（AND）或聯集（OR）合併子查詢結果。
        a = self.candidates(node[1])
        b = self.candidates(node[2])

        return a & b if kind == "AND" else a | b

    def positive_terms(self, node):
        """收集查詢中用於相關度計分的正向詞項，忽略 NOT 子樹。"""
        kind = node[0]

        if kind == "TERM":
            return [node[1]]

        if kind in ("EXPAND", "PHRASE"):
            return node[1]

        if kind == "NEAR":
            return [node[1], node[2]]

        if kind == "NOT":
            return []

        return (
            self.positive_terms(node[1])
            + self.positive_terms(node[2])
        )

    # 11. TF-IDF + Cosine Similarity
    def search(self, query, top_k=0):
        """執行查詢並以 TF-IDF 餘弦相似度排序；top_k 為 0 時回傳全部。"""
        # 每次搜尋清空詞頻／位置快取，避免舊查詢佔用太多記憶體。
        self.post_cache.clear()
        self.pos_cache.clear()

        # 先解析查詢並取得布林條件候選文件，再建立正向詞項的查詢向量。
        tree = self.parse(query)
        candidates = self.candidates(tree)
        qtf = Counter(self.positive_terms(tree))

        if not candidates or not qtf:
            return []

        qnorm2 = 0
        dot = defaultdict(float)

        # 計算查詢向量長度及查詢與各候選文件向量的內積。
        for term, tfq in qtf.items():
            df, postings = self.get_postings(term)

            if not df:
                continue

            idf = math.log10(self.N / df)
            qw = weight(tfq, idf)
            qnorm2 += qw * qw

            if qw == 0:
                continue

            for doc, tfd in postings.items():
                if doc in candidates:
                    dot[doc] += qw * weight(tfd, idf)

        if qnorm2 == 0:
            return []

        qnorm = math.sqrt(qnorm2)

        # 餘弦相似度 = 內積 /（查詢向量長度 × 文件向量長度）。
        results = [
            (doc, dot[doc] / (qnorm * self.norms[doc]))
            for doc in candidates
            if dot[doc] > 0 and self.norms.get(doc, 0) > 0
        ]

        if top_k > 0:
            return heapq.nlargest(
                top_k,
                results,
                key=lambda x: (x[1], -int(x[0]))
            )

        results.sort(key=lambda x: (-x[1], x[0]))
        return results

    def close(self):
        """關閉索引檔與 SQLite 資料庫連線。"""
        self.file.close()
        self.db.close()


def search_documents(
    query: str,
    top_k: int = 10,
    index_dir: str | Path | None = None,
) -> list[SearchResult]:
    """Return ranked search results using the existing HW2 search engine."""
    if not isinstance(query, str):
        raise TypeError("query must be a string")
    if not query.strip():
        raise ValueError("query cannot be empty")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer")

    engine = SearchEngine(index_dir or config.INDEX_DIR)
    try:
        raw_results = engine.search(query.strip(), top_k)
        return [
            {
                "doc_id": doc_id,
                "rank": rank,
                "similarity_score": score,
            }
            for rank, (doc_id, score) in enumerate(raw_results, start=1)
        ]
    finally:
        engine.close()


# 12. 自動輸出 TXT
def save_results(query, results, rewrites=None):
    """列印並儲存查詢結果；若檔名已存在則加流水號避免覆寫。"""
    folder = BASE / "search_results"
    folder.mkdir(exist_ok=True)

    # 移除檔名不允許的字元，並限制長度；保留原始查詢在檔案內容中。
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", query)
    name = re.sub(r"\s+", "_", name).strip(" ._")[:70] or "query"

    if name.upper() in {"CON", "PRN", "AUX", "NUL"}:
        name = "query_" + name

    path = folder / f"{name}.txt"
    i = 2

    # 避免覆蓋先前執行產生的相同查詢結果。
    while path.exists():
        path = folder / f"{name}_{i}.txt"
        i += 1

    lines = [
        "========== Search Results ==========",
        f"Query: {query}"
    ]

    if rewrites:
        lines.extend(rewrites)

    lines += [
        f"Total Results: {len(results)}",
        "",
        "Rank\tDocID\tSimilarity"
    ]

    lines += [
        f"{i}\t{doc}\t{score:.6f}"
        for i, (doc, score) in enumerate(results, 1)
    ]

    content = "\n".join(lines)
    print(content)
    path.write_text(content + "\n", encoding="utf-8")
    print(f"\nResults saved to: {path}\n")


# 13. Main
def main():
    """讀取設定檔參數，啟動互動式或單次搜尋流程。"""
    # 建立搜尋引擎；不論正常結束或遇到中斷，都在 finally 關閉資源。
    engine = SearchEngine(config.INDEX_DIR)

    print("========== IR Search Engine ==========")
    print("Basic: Free Text, AND, OR")
    print("Complex: Boolean, Phrase, NEAR, Wildcard, Substring")
    print("Correction: SPELL(word), SOUND(word)")
    print("Ranking: TF-IDF + Cosine Similarity")
    print("Top-k: heapq")
    print("Default: ALL results")
    print("Auto Save: ENABLED")
    print("Type exit to quit.\n")

    try:
        while True:
            if config.QUERY is not None:
                query = config.QUERY
            else:
                # 互動模式下，EOF 或 Ctrl-C 會結束輸入迴圈。
                try:
                    query = input("Enter Query: ").strip()
                except (EOFError, KeyboardInterrupt):
                    break

            if query.lower() in ("exit", "quit", "q"):
                break

            if query:
                # 查詢錯誤僅顯示訊息，讓互動模式可繼續接受下一個查詢。
                try:
                    results = engine.search(query, config.TOP_K)
                    save_results(query, results, engine.rewrites)
                except ValueError as e:
                    print(f"Query Error: {e}\n")

            if config.QUERY is not None:
                break
    finally:
        engine.close()


if __name__ == "__main__":
    main()