
import math
import re
import sqlite3
import argparse
import fnmatch
import heapq
import jellyfish
from pathlib import Path
from collections import Counter, defaultdict

BASE = Path(__file__).resolve().parent
TOKEN = re.compile(r"[^\W_]+(?:[-'’][^\W_]+)*", re.UNICODE)
POSTING = re.compile(rb"(\d{5}), (\d+): <([^>]*)>")
LEX = re.compile(
    r'\s+|"[^"]*"|(?:SUBSTR|SPELL|SOUND)\([^()]*\)'
    r'|NEAR/\d+|[()]|[^\s()"]+', re.I
)


def tokenize(text):
    return [m.group().casefold() for m in TOKEN.finditer(text)]


def weight(tf, idf):
    return (1 + math.log10(tf)) * idf if tf > 0 else 0


def grams(word, n=3):
    if len(word) < n:
        return {word}
    return {word[i:i+n] for i in range(len(word)-n+1)}


class SearchEngine:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.path = self.folder / "postings.txt"

        for name in ("postings.txt", "dictionary.tsv", "documents.tsv"):
            if not (self.folder / name).is_file():
                raise FileNotFoundError(f"找不到 {name}")

        with (self.folder / "documents.tsv").open(
            encoding="utf-8-sig"
        ) as f:
            next(f)
            self.docids = {
                line.split("\t", 1)[0]
                for line in f if line.strip()
            }

        self.N = len(self.docids)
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

        stat = self.path.stat()
        signature = f"{stat.st_size}:{stat.st_mtime_ns}:{self.N}:bonus-v2"
        old = self.db.execute(
            "SELECT value FROM meta WHERE key='signature'"
        ).fetchone()

        if not old or old[0] != signature:
            self.build_cache(signature)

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
        print("Building search cache...")
        squared = defaultdict(float)
        batch = []

        with self.db:
            self.db.execute("DELETE FROM terms")
            self.db.execute("DELETE FROM norms")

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
        cache = self.pos_cache if positions else self.post_cache

        if term in cache:
            return cache[term]

        row = self.db.execute(
            "SELECT df, offset FROM terms WHERE term=?", (term,)
        ).fetchone()

        if not row:
            cache[term] = (0, {})
            return cache[term]

        df, offset = row
        self.file.seek(offset)
        line = self.file.readline()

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
        row = self.db.execute(
            "SELECT df FROM terms WHERE term=?", (term,)
        ).fetchone()
        return row[0] if row else 0

    # 3. N-gram Index
    def build_ngram(self):
        if self.ngram_index is not None:
            return

        print("Building N-gram Index...")

        self.vocabulary = [
            row[0] for row in self.db.execute("SELECT term FROM terms")
        ]

        index = defaultdict(set)

        for word in self.vocabulary:
            for gram in grams(word):
                index[gram].add(word)

        self.ngram_index = index
        print("N-gram Index ready.\n")

    def ngram_candidates(self, text):
        self.build_ngram()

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
        pattern = pattern.casefold()

        if substring:
            if not pattern:
                raise ValueError("SUBSTR 不能為空")

            candidates = self.ngram_candidates(pattern)
            matches = [w for w in candidates if pattern in w]
        else:
            fixed = max(re.split(r"[*?]", pattern), key=len)
            candidates = self.ngram_candidates(fixed)
            matches = [
                w for w in candidates
                if fnmatch.fnmatchcase(w, pattern)
            ]

        if len(matches) > 5000:
            raise ValueError("匹配詞超過 5000，請縮小查詢範圍")

        return sorted(matches)

    # 5. Phrase Search
    def phrase_docs(self, terms):
        data = [self.get_postings(t, True)[1] for t in terms]

        if not data:
            return set()

        common = set(data[0])

        for d in data[1:]:
            common &= set(d)

        result = set()

        for doc in common:
            starts = set(data[0][doc])

            for i, d in enumerate(data[1:], 1):
                starts &= {p-i for p in d[doc]}

                if not starts:
                    break

            if starts:
                result.add(doc)

        return result

    # 6. Proximity Search
    def near_docs(self, first, second, distance):
        a = self.get_postings(first, True)[1]
        b = self.get_postings(second, True)[1]
        result = set()

        for doc in a.keys() & b.keys():
            left = sorted(a[doc])
            right = sorted(b[doc])
            i = j = 0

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
        word = word.casefold()
        self.build_ngram()

        # 搜尋共享 N-gram 的候選詞
        candidates = {word} if self.get_df(word) else set()

        for gram in grams(word):
            candidates.update(self.ngram_index.get(gram, set()))

        options = []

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
        word = word.casefold()

        if not re.fullmatch(r"[a-z]+", word):
            raise ValueError("SOUND 只支援英文字母")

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
        tokens = []
        end = 0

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

        node = self.parse_or()

        if self.i != len(tokens):
            raise ValueError(
                f"多餘的查詢內容：{tokens[self.i]}"
            )

        return node

    def peek(self):
        return self.tokens[self.i] if self.i < len(self.tokens) else None

    def take(self):
        token = self.peek()
        self.i += 1
        return token

    def parse_or(self):
        node = self.parse_and()

        while self.peek() and self.peek().upper() == "OR":
            self.take()
            node = ("OR", node, self.parse_and())

        return node

    def parse_and(self):
        node = self.parse_group()

        while self.peek() and self.peek().upper() == "AND":
            self.take()
            node = ("AND", node, self.parse_group())

        return node

    def parse_group(self):
        # 保留原本一般多詞查詢採 OR 的行為
        node = self.parse_near()

        while (
            self.peek() is not None
            and self.peek() != ")"
            and self.peek().upper() not in ("AND", "OR")
        ):
            node = ("OR", node, self.parse_near())

        return node

    def parse_near(self):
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

        if t.startswith('"'):
            words = tokenize(t[1:-1])
            if not words:
                raise ValueError("空片語")
            return ("PHRASE", words)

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
        kind = node[0]

        if kind == "TERM":
            return set(self.get_postings(node[1])[1])

        if kind == "EXPAND":
            docs = set()
            for term in node[1]:
                docs.update(self.get_postings(term)[1])
            return docs

        if kind == "PHRASE":
            return self.phrase_docs(node[1])

        if kind == "NEAR":
            return self.near_docs(node[1], node[2], node[3])

        if kind == "NOT":
            return self.docids - self.candidates(node[1])

        a = self.candidates(node[1])
        b = self.candidates(node[2])

        return a & b if kind == "AND" else a | b

    def positive_terms(self, node):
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
        self.post_cache.clear()
        self.pos_cache.clear()

        tree = self.parse(query)
        candidates = self.candidates(tree)
        qtf = Counter(self.positive_terms(tree))

        if not candidates or not qtf:
            return []

        qnorm2 = 0
        dot = defaultdict(float)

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
        self.file.close()
        self.db.close()


# 12. 自動輸出 TXT
def save_results(query, results, rewrites=None):
    folder = BASE / "search_results"
    folder.mkdir(exist_ok=True)

    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", query)
    name = re.sub(r"\s+", "_", name).strip(" ._")[:70] or "query"

    if name.upper() in {"CON", "PRN", "AUX", "NUL"}:
        name = "query_" + name

    path = folder / f"{name}.txt"
    i = 2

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
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", default=str(BASE / "result"))
    parser.add_argument("--query", default=None)
    parser.add_argument("--top-k", type=int, default=0)
    args = parser.parse_args()

    engine = SearchEngine(args.index)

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
            if args.query is not None:
                query = args.query
            else:
                try:
                    query = input("Enter Query: ").strip()
                except (EOFError, KeyboardInterrupt):
                    break

            if query.lower() in ("exit", "quit", "q"):
                break

            if query:
                try:
                    results = engine.search(query, args.top_k)
                    save_results(query, results, engine.rewrites)
                except ValueError as e:
                    print(f"Query Error: {e}\n")

            if args.query is not None:
                break
    finally:
        engine.close()


if __name__ == "__main__":
    main()