# IR-HW

## 執行方式

HW1 與 HW2 的執行設定分別放在各自資料夾的 `config.py`，修改設定後直接執行程式，不需要傳入命令列參數：

```bash
python 115598004_HW1/main.py
python 115598004_HW2/search.py
```

### HW1

編輯 [115598004_HW1/config.py](115598004_HW1/config.py)：

- `MODE`：`"build"` 建立索引，或 `"lookup"` 查詢單一詞項。
- `INPUT_PATH`、`OUTPUT_DIR`：輸入 WARC 檔與索引輸出資料夾。
- `LIMIT`：處理記錄數上限；`0` 表示不限制。
- `SEGMENT_SIZE`：每個索引分段的詞項／文件數量上限。
- `LOOKUP_TERM`：`MODE` 為 `"lookup"` 時要查詢的詞項。
- `REMOVE_STOPWORDS`、`APPLY_STEMMING`：控制英文停用詞移除與 Porter stemming。

### HW2

編輯 [115598004_HW2/config.py](115598004_HW2/config.py)：

- `INDEX_DIR`：索引檔所在資料夾。
- `QUERY`：設定查詢字串時執行一次；設為 `None` 則進入互動搜尋。
- `TOP_K`：回傳結果數；`0` 表示回傳全部結果。
- `REMOVE_STOPWORDS`、`APPLY_STEMMING`：查詢前處理設定，需與 HW1 `config.py` 中的值一致。

#### Python 搜尋 API

HW2 搜尋功能可由其他模組呼叫，回傳項目包含 `doc_id`、`rank` 和 `similarity_score`。由於 HW2 資料夾名稱以數字開頭，可用 `importlib` 載入：

```python
from importlib import import_module

search_documents = import_module(
    "115598004_HW2.search"
).search_documents

results = search_documents("comput", top_k=5)
```

`top_k` 必須是正整數；空白查詢會拋出 `ValueError`，沒有匹配文件則回傳空清單。測試封裝結果與原搜尋排序一致：

```bash
.venv/bin/python -m unittest 115598004_HW2.test_search
```