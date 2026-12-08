# 离线数据格式

所有数据文件采用 UTF-8 编码的 JSONL：每一行是一个完整 JSON 对象，行与行之间互不依赖。未知的标量字段使用 `null`，列表在已知为空时使用 `[]`，不要用空字符串表示未知值。

## 论文语料 JSONL

建议路径：`data/corpus/papers.jsonl`。

```json
{
  "paper_id": "arxiv:1706.03762",
  "title": "Attention Is All You Need",
  "abstract": "...",
  "authors": ["Ashish Vaswani", "Noam Shazeer"],
  "year": 2017,
  "venue": "NeurIPS",
  "doi": null,
  "arxiv_id": "1706.03762",
  "keywords": ["transformer", "attention"],
  "references": ["paper:referenced-id"],
  "citations": ["paper:citing-id"],
  "metadata": {}
}
```

字段约束：

- `paper_id: string`：必填、非空、语料内唯一的稳定标识。
- `title: string`：必填论文标题。
- `abstract: string | null`：可选摘要。
- `authors: list[string]`：作者姓名列表。
- `year: integer | null`：发表年份。
- `venue: string | null`：会议、期刊或预印本平台。
- `doi: string | null`：DOI 标识。
- `arxiv_id: string | null`：不带 `arxiv:` 前缀的 arXiv ID。
- `keywords: list[string]`：关键词列表。
- `references: list[string]`：本论文引用的论文 `paper_id`。
- `citations: list[string]`：引用本论文的论文 `paper_id`。
- `metadata: object`：数据源等小型扩展元数据，不保存正文。

引用图采用 `source -> target`：表示 source 论文引用 target 论文。因此 `references(source)` 返回 target，`citations(target)` 返回 source。

## 检索任务 JSONL

建议路径：`data/tasks/tasks.jsonl`。

```json
{
  "task_id": "task-000001",
  "question": "Which papers introduced and extended transformer attention?",
  "relevant_paper_ids": ["arxiv:1706.03762"],
  "relevance_grades": null,
  "query_type": null
}
```

字段约束：

- `task_id: string`：必填、非空、任务集内唯一。
- `question: string`：必填、非空的原始检索问题。
- `relevant_paper_ids: list[string]`：人工或数据集标注的相关论文 ID。
- `relevance_grades: object | null`：可选 graded qrels，键为 paper ID，值为非负有限数；正 grade 的 ID 必须与 `relevant_paper_ids` 一致。
- `query_type: string | null`：可选的显式 query 类型；外部数据未提供时保持 `null`，不得自动猜测。

`relevant_paper_ids` 将作为 Recall@K、Hit@K、MRR、NDCG 和后续环境 Reward 的离线真值。本阶段只定义格式，不生成正式数据。

## Action JSON 协议

Action 必须是单个 JSON 对象，必须包含 `action`。字段区分大小写，不允许携带当前动作未声明的字段，也不会自动修复空查询、非法方向或错误类型。

```text
RewriteQuery    = {"action":"RewriteQuery", "query":string}
KeywordSearch   = {"action":"KeywordSearch", "query":string, "top_k"?:positive_integer}
SemanticSearch  = {"action":"SemanticSearch", "query":string, "top_k"?:positive_integer}
Rerank          = {"action":"Rerank", "candidate_ids":non_empty_list[string], "top_k"?:positive_integer}
ExpandCitation  = {"action":"ExpandCitation", "paper_id":string, "direction":"references"|"citations"}
ReadPaper       = {"action":"ReadPaper", "paper_id":string}
Stop            = {"action":"Stop", "candidate_ids"?:list[string]}
```
