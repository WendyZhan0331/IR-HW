import argparse
import gzip
import heapq
import re
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path
import nltk
from nltk.stem import PorterStemmer
from nltk.corpus import stopwords as nltk_stopwords

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
import warnings
warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

TOKEN_RE = re.compile(r"[^\W_]+(?:[-'’][^\W_]+)*", re.UNICODE)


# 選擇性預處理開關
stopwords = True
stemming = True  

if stopwords:
    try:
        STOPWORDS = set(nltk_stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords")
        STOPWORDS = set(nltk_stopwords.words("english"))


stemmer = None

if stemming:
    stemmer = PorterStemmer()


def warc_records(path):
    opener = gzip.open if str(path).lower().endswith('.gz') else open
    with opener(path, 'rb') as stream:
        while True:
            line = stream.readline()
            if not line:
                break
            if not line.startswith(b'WARC/'):
                continue
            headers = {}
            while True:
                line = stream.readline()
                if not line:
                    return
                if line.strip() == b'':
                    break
                if b':' in line:
                    name, value = line.split(b':', 1)
                    headers[name.decode('latin-1').lower()] = value.strip().decode('latin-1')
            try:
                length = int(headers.get('content-length', '0'))
            except ValueError:
                continue
            content = stream.read(length)
            if len(content) != length:
                return
            if headers.get('warc-type', '').lower() == 'response':
                yield headers, content


def extract_text(content):
    # A WARC response stores an HTTP header section before the HTML payload.
    split = re.search(rb'\r?\n\r?\n', content)
    if not split:
        return None
    http_headers = content[:split.start()].decode('latin-1', errors='replace')
    body = content[split.end():]
    ct = re.search(r'(?im)^content-type:\s*([^\r\n]+)', http_headers)
    if not ct or 'html' not in ct.group(1).lower():
        return None
    if re.search(r'(?im)^transfer-encoding:\s*chunked', http_headers):
        return None  # Skip HTTP chunked pages rather than corrupt token positions.
    enc = re.search(r'(?i)charset\s*=\s*["\']?([\w.\-]+)', ct.group(1))
    declared_encoding = enc.group(1) if enc else None
    if not declared_encoding:
        meta = re.search(rb'(?i)charset\s*=\s*[\"\']?([a-z0-9._-]+)', body[:8192])
        if meta:
            declared_encoding = meta.group(1).decode('ascii', errors='ignore')
    try:
        html = body.decode(declared_encoding or 'utf-8', errors='replace')
    except (LookupError, ValueError):
        html = body.decode('utf-8', errors='replace')
    soup = BeautifulSoup(html, 'lxml')
    for tag in soup(['script', 'style', 'noscript', 'template', 'svg']):
        tag.decompose()
    # Includes title and other rendered text; excludes raw HTML attributes and scripts.
    return soup.get_text(' ', strip=True)


def write_segment(postings, temp_dir, number):
    path = Path(temp_dir) / f'segment_{number:05d}.tsv'
    with path.open('w', encoding='utf-8', newline='\n') as output:
        for term, doc_id in sorted(postings):
            positions = postings[(term, doc_id)]
            output.write(f'{term}\t{doc_id}\t{",".join(map(str, positions))}\n')
    return path


def merge_segments(segment_paths, output_dir):
    dictionary_path = output_dir / 'dictionary.tsv'
    postings_path = output_dir / 'postings.txt'
    # Each segment is sorted by (term, docID), so merge is memory efficient.
    handles = [p.open('r', encoding='utf-8') for p in segment_paths]
    try:
        merged = heapq.merge(*handles)
        with dictionary_path.open('w', encoding='utf-8') as df, postings_path.open('w', encoding='utf-8') as pf:
            df.write('term\tdf\n')
            current = None
            count = 0
            previous_doc = None
            positions_acc = []
            first_posting = True
            term_buffer = None

            def emit_doc():
                nonlocal count, first_posting, positions_acc
                if previous_doc is None:
                    return
                count += 1
                if not first_posting:
                    term_buffer.write('; ')
                term_buffer.write(f'{previous_doc}, {len(positions_acc)}: <{", ".join(positions_acc)}>')
                first_posting = False
                positions_acc = []

            def emit_term():
                if current is None:
                    return
                emit_doc()
                term_buffer.seek(0)
                pf.write(f'{current}, {count}: <')
                shutil.copyfileobj(term_buffer, pf)
                pf.write('>\n')
                term_buffer.close()
                df.write(f'{current}\t{count}\n')

            # postings format: term, df: <doc, tf: <pos...>; ...>
            # Buffer one term on disk as needed so DF can precede its postings.
            for line in merged:
                term, doc_id, positions = line.rstrip('\n').split('\t', 2)
                if term != current:
                    emit_term()
                    current = term
                    previous_doc = None
                    count = 0
                    first_posting = True
                    term_buffer = tempfile.SpooledTemporaryFile(mode='w+t', max_size=1024*1024, encoding='utf-8')
                if previous_doc is not None and doc_id != previous_doc:
                    emit_doc()
                if previous_doc != doc_id:
                    previous_doc = doc_id
                positions_acc.extend(positions.split(','))
            emit_term()
    finally:
        for handle in handles:
            handle.close()
    return dictionary_path, postings_path


def build(args):
    input_path = Path(args.input)
    if not input_path.is_file():
        raise SystemExit(f'Input not found: {input_path}')
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    processed, indexed, skipped, failed = 0, 0, 0, 0
    rows = {}
    segment_paths = []
    seen_docs = set()
    with tempfile.TemporaryDirectory(prefix='warc_index_') as temp_dir, (output_dir / 'documents.tsv').open('w', encoding='utf-8') as docs:
        docs.write('doc_id\turl\ttokens\n')
        for headers, content in warc_records(input_path):
            processed += 1
            doc_id = headers.get('warc-trec-id')
            if not doc_id or doc_id in seen_docs:
                skipped += 1
                continue
            seen_docs.add(doc_id)
            doc_id = doc_id[-5:]  # 只保留最後五位數
            try:
                text = extract_text(content)
                if text is None:
                    skipped += 1
                    continue
                tokens = [m.group().casefold() for m in TOKEN_RE.finditer(text)]
                if not tokens:
                    skipped += 1
                    continue
                by_term = defaultdict(list)

                for position, token in enumerate(tokens, start=1):

                    # Stopword Removal
                    if stopwords and token in STOPWORDS:
                        continue

                    # Stemming
                    if stemming:
                        token = stemmer.stem(token)

                    by_term[token].append(position)

                for term, positions in by_term.items():
                    rows[(term, doc_id)] = positions
                url = headers.get('warc-target-uri', '').replace('\t', ' ')
                docs.write(f'{doc_id}\t{url}\t{len(tokens)}\n')
                indexed += 1
            except Exception as e:
                failed += 1
                if failed <= 5:
                    print(f'[Warning] {doc_id}: {e}')
            if len(rows) >= args.segment_size:
                segment_paths.append(write_segment(rows, temp_dir, len(segment_paths)))
                rows.clear()
            if args.limit and processed >= args.limit:
                break
            if processed % 1000 == 0:
                print(f'Read {processed:,} records; indexed {indexed:,}; skipped {skipped:,}; errors {failed:,}', flush=True)
        if rows:
            segment_paths.append(write_segment(rows, temp_dir, len(segment_paths)))
        if segment_paths:
            dictionary_path, postings_path = merge_segments(segment_paths, output_dir)
        else:
            dictionary_path = output_dir / 'dictionary.tsv'
            postings_path = output_dir / 'postings.txt'
            dictionary_path.write_text('term\tdf\n', encoding='utf-8')
            postings_path.write_text('', encoding='utf-8')
    print(f'Finished: records={processed:,}, indexed={indexed:,}, skipped={skipped:,}, errors={failed:,}')
    print('Dictionary:', dictionary_path)
    print('Postings:', postings_path)
    print('Documents:', output_dir / 'documents.tsv')


def lookup(term, output_dir):
    term = term.casefold()
    for p in [Path(output_dir) / 'dictionary.tsv', Path(output_dir) / 'postings.txt']:
        if not p.exists():
            raise SystemExit(f'Missing {p}; build the index first.')
        with p.open('r', encoding='utf-8') as stream:
            for line in stream:
                prefix = term + ('\t' if p.name == 'dictionary.tsv' else ', ')
                if line.startswith(prefix):
                    print(f'{p.name}: {line.strip()[:2000]}')
                    break
            else:
                print(f'{p.name}: {term} not found')


def main():
    parser = argparse.ArgumentParser(description='ClueWeb09 positional inverted index')
    parser.add_argument('--input', help='Path to 06.warc or 06.warc.gz')
    parser.add_argument('--output', default='index_output', help='Output folder')
    parser.add_argument('--limit', type=int, default=0, help='Only process first N WARC responses for testing')
    parser.add_argument('--segment-size', type=int, default=100000, help='Max term/doc postings in memory per segment')
    parser.add_argument('--lookup', help='Find the postings of a single term')
    args = parser.parse_args()
    if args.lookup:
        lookup(args.lookup, args.output)
    elif args.input:
        build(args)
    else:
        parser.error('--input is required when not doing --lookup')


if __name__ == "__main__":
    import sys

    if stopwords and stemming:
        output_folder = "result_stopwords_stemming"
    elif stopwords:
        output_folder = "result_stopwords"
    elif stemming:
        output_folder = "result_stemming"
    else:
        output_folder = "result"

    if len(sys.argv) == 1:
        sys.argv.extend([
            "--input", "06.warc",
            "--output", output_folder
        ])

    main()