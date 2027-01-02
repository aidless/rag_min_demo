# 五问：rag_min_demo（`2026-12-04`）

题面：`.agent-memory/prompts/five-questions.md`。本轮**只审不改**：不改项目源码、不提交、不 push；底物 commit `96f8779`，`git status --porcelain` 仅见 `?? presentation.py`（未跟踪，未碰）。资源闸 `python3 scripts/resource-guard.py --check` 返回 `rc=1`；`python3 ../scripts/resource-guard.py --once --json` 给出 `/ 已用 90.83% > 90.0%` 与 `CPU Tctl 91.0°C ≥ 88.0°C`，之后所有重活均以 `nice -n 10` 降规模。

verifier（全部本轮实跑，cwd=`rag_min_demo` 除非另注）：
- `nice -n 10 env PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q tests/` → `25 passed in 0.53s`，`pytest_rc=0`。
- `nice -n 10 env PYTHONDONTWRITEBYTECODE=1 make eval` → `25 passed in 0.56s`，`make_rc=0`。
- `nice -n 10 env PYTHONDONTWRITEBYTECODE=1 python3 rag_demo.py` → `=> recall@3 = 5/5, MRR = 1.000`，`rag_demo_pipeline_rc=0`。
- `nice -n 10 env PYTHONDONTWRITEBYTECODE=1 python3 tools/rerank_ndcg.py` → `RERANK/nDCG GATE PASS`，`rerank_rc=0`。
- `nice -n 10 env PYTHONDONTWRITEBYTECODE=1 python3 tools/confidence_gate.py` → `CONFIDENCE GATE PASS`，`conf_rc=0`。
- `nice -n 10 env PYTHONDONTWRITEBYTECODE=1 python3 ../scripts/five_questions.py --selftest` → `fq_selftest_rc=0`（末三行 `PASS 有产物无登记 → UNREG`、`PASS 无产物无登记 → TODO`、`PASS 无标记文件不算项目`）。

---

## 1. 把这段代码的性能提升 100 倍。 <!-- 来源: `.agent-memory/prompts/five-questions.md:29` -->

**裁决：不采纳（同一 CLI 达不到 `100` 倍；换常驻进程形态才有量级收益）。** 理由：真实瓶颈是解释器启动与每次重建索引，不是检索热循环；把目标数当结果会违反题面通用约束第 `1` 条（来源: `.agent-memory/prompts/five-questions.md:14-15`）。

**基线（本轮实跑，subprocess 墙钟，中位数）：**

| 命令 | 样本 | 中位 | 最小 | 最大 | 出处 |
|---|---|---|---|---|---|
| `python3 rag_demo.py --query "分块太大有什么坏处"` | `n=9` | `50.7ms` | `47.4ms` | `85.8ms` | 来源: `nice -n 10 env PYTHONDONTWRITEBYTECODE=1 python3 - <<'PY' ... subprocess.run([...]) ...` 本轮输出 |
| `python3 rag_demo.py` | `n=5` | `54.1ms` | `52.2ms` | `55.9ms` | 来源: 同上计时脚本本轮输出 |
| `python3 -m pytest -q tests/` | `n=3` | `4152.0ms` | `4108.4ms` | `4935.0ms` | 来源: 同上计时脚本本轮输出（pytest 进程启动占大头） |
| `python3 -c pass` | `n=9` | `58.1ms` | `54.0ms` | `68.0ms` | 来源: `nice -n 10 env PYTHONDONTWRITEBYTECODE=1 python3 - <<'PY' ... ["python3","-c","pass"] ...` 本轮输出 |

- 单次查询峰值内存：`/usr/bin/time -f 'elapsed=%e s maxrss=%M KB' nice -n 10 env PYTHONDONTWRITEBYTECODE=1 python3 rag_demo.py --query "分块太大有什么坏处" >/dev/null` → `elapsed=0.10 s maxrss=14320 KB`（来源: 本轮命令输出）。
- 吞吐与 `100` 倍目标：`python3 -c 'print(f"target_100x_ms={50.7/100:.3f} throughput_qps={1000/50.7:.1f}")'` → `target_100x_ms=0.507 throughput_qps=19.7`（来源: 本轮命令输出）；`0.507ms` 低于同机解释器启动同量级，同一 CLI 不可达。
- 瓶颈 profile：`python3 -m cProfile -o /tmp/ragdemo.prof rag_demo.py --query "分块太大有什么坏处"` → `10194 function calls ... in 0.057 seconds`；`rag_demo.py:148(run_pipeline)` 累计 `0.029s`，`rag_demo.py:82(__init__)` 累计 `0.022s`，`argparse.py:1776(__init__)` 累计 `0.019s`，`rag_demo.py:94(_vec)` 自身 `0.006s`（来源: `pstats.Stats('/tmp/ragdemo.prof').strip_dirs().sort_stats('cumtime'|'tottime')` 本轮输出）。
- 复杂度依据：`bigrams()` 在 `rag_demo.py:76-78` 为 `O(L)`；`TfidfIndex.__init__()` 在 `rag_demo.py:82-92` 为 `O(总二元组)`；`cosine()`/`bm25()` 在 `rag_demo.py:104-126` 为 `O(chunk数 × 查询二元组数)`；`retrieve()` 在 `rag_demo.py:133-145` 每次现算。
- 真实可达：进程内热检索 `nice -n 10 env PYTHONDONTWRITEBYTECODE=1 python3 - <<'PY' ... R.retrieve(q,chunks,index) × 200 ...` → `median=154.1us min=99.1us max=219.8us chunks=10 vocab=1098`（来源: 本轮命令输出）。`python3 -c 'print(f"cli_over_inproc={50.7/0.1541:.0f}x")'` → `cli_over_inproc=329x`（来源: 本轮命令输出），但这是**改成常驻进程 + 预建索引**后的调用形态变化，不是同一 CLI 的微优化；本轮不改，故记为做不到。

## 2. 删掉一半代码，同时保留所有功能。 <!-- 来源: `.agent-memory/prompts/five-questions.md:33` -->

**裁决：不采纳（可安全删除实测仅 `2` 行，删一半必然砍测试、功能或冻结面）。** 理由：测试全绿且死符号近乎为零，行数大头是实验 harness 与回归测试，不是冗余（来源: 本轮 `wc -l` / AST / `pytest` 输出）。

- 功能没少的判据：改前 `nice -n 10 env PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q tests/` → `25 passed in 0.53s`（来源: 本轮命令输出）；冻结基线 `tests/test_baseline.py:16-22` 断言 `hits == 5` 且 `abs(mrr - 1.0) < 1e-9`，本轮 `python3 rag_demo.py` 输出 `recall@3 = 5/5, MRR = 1.000`（来源: 本轮命令输出）。
- 行数实测：`git ls-files '*.py' | sort | xargs wc -l` → `4476 total`，共 `32` 个跟踪 Python 文件（来源: `git ls-files '*.py' | wc -l` 本轮输出 `32`）。
- 分层行数：`wc -l rag_demo.py tools/*.py tests/*.py bline/*.py bline/corpus/*.py` → `rag_demo.py 204`、`tools/*.py 793`（由 `174+148+123+193+155` 得出）、`tests/*.py 609`（由 `22+115+33+149+168+122` 得出）、`bline/*.py + bline/corpus/*.py 2870`，合计 `4476`（来源: 本轮 `wc -l` 逐文件输出）。
- 死符号 AST：`DEF_CLASS_TOTAL=165`、`UNREFERENCED=1`，唯一命中 `bline/w4_ablation.py:161:Index.doc_len`（`grep -n 'doc_len' rag_min_demo` 只命中定义处）（来源: 本轮 AST 扫描与 grep 输出）。
- 可安全删除比例：`python3 -c 'print(f"dead_frac={2/4476*100:.3f}pct")'` → `dead_frac=0.045pct`（`doc_len` 定义 `2` 行，来源: `bline/w4_ablation.py:161-162`）；离一半差 `2236` 行，只能来自测试/实验 harness/功能，按题面通用约束第 `2` 条作废（来源: `.agent-memory/prompts/five-questions.md:16-17`）。
- 冻结边界：`rag_demo.py` 与 `docs/` 被 `README.md:118-119` 与 `FINAL_ACCEPTANCE.md:9` 标为只读冻结；本轮不动。

## 3. 找出所有潜在的边界条件和逻辑漏洞。 <!-- 来源: `.agent-memory/prompts/five-questions.md:38` -->

**裁决：采纳（六类已扫，发现 `5` 个真漏洞，均由本轮最小输入复现；只审不改故未修）。** 理由：空语料崩溃、无限循环、全局状态污染和错行匹配都能让结果错或进程挂住，不是“更优雅”问题（来源: 下列 `path:line` 与复现输出）。

**逐类枚举（方法 → 结论）：**

| 类别 | 查了什么 | 结论 | 证据 |
|---|---|---|---|
| 输入域 | 空 docs 目录、单行/短查询、表问答行选择 | 空语料未处理；表行匹配把短字符串当子串 | `rag_demo.py:92`、`tools/table_qa.py:87-95`；见 3.1/3.4 |
| 并发 | 共享可变 `chunk_tokens_global` 与 `index` 的对应关系 | 无锁、无传参，任何交错调用都会污染 BM25 | `rag_demo.py:114,129,139,142`；见 3.3 |
| 失败注入 | 无 LLM、畸形排列、坏文件 | `RankGPT` 正确 fail-closed；文件读取错误会炸全链路 | `tools/rankgpt_rerank.py:76-88`、`rag_demo.py:38-42`；见 3.5/3.6 |
| 资源上限 | `chunk_text` 的 `overlap >= max_chars`、单次峰值内存 | 单句超长时不死循环保护缺失；峰值 `14320 KB`（`/usr/bin/time` 本轮输出） | `rag_demo.py:67-69`；见 3.2 |
| 时序 | 先建 index、后改全局，再检索 | BM25 取的是**调用时**全局，不是建索引时的输入 | `rag_demo.py:129,139`；见 3.3 |
| 权限 | 不可读 `.md`、断链 `.md` | 无逐文件异常隔离，一个坏文件使整批解析失败 | `rag_demo.py:38-42`；见 3.5 |

**3.1 空语料除零崩溃** — `rag_demo.py:92`：`avg_len = sum(self.lens) / n`。
- 复现：`python3 - <<'PY' ... d=tempfile.mkdtemp(prefix='rag-empty-'); print("docs=",R.parse_docs(d)); R.TfidfIndex([]) ... PY`。
- 输出：`docs= []`；`ZeroDivisionError: division by zero`；traceback 末行 `File ".../rag_demo.py", line 92, in __init__`（来源: 本轮命令输出）。
- 不修理由（本轮只审不改）：修法应为显式 `ValueError("empty corpus")` 或在 `run_pipeline()` 前置断言；verifier 为空目录必须可读报错且无 traceback（来源: `rag_demo.py:148-158`）。

**3.2 `overlap >= max_chars` 时死循环** — `rag_demo.py:67-69`：`cur = cur[max_chars - overlap:]`。
- 复现：`timeout 2s nice -n 10 env PYTHONDONTWRITEBYTECODE=1 python3 -c 'import rag_demo as R; R.chunk_text("A"*500, max_chars=10, overlap=10)'`。
- 输出：`timeout_rc=124`（来源: 本轮命令输出）；当偏移为 `0` 时 `cur` 不变，循环不断 append。
- 不修理由：修法为参数断言 `0 <= overlap < max_chars`，并在循环内验证 `len(cur)` 严格下降；verifier 为同输入立刻 `ValueError` 而不是超时（来源: `rag_demo.py:56-72`）。

**3.3 全局 `chunk_tokens_global` 污染 BM25** — `rag_demo.py:114,129,139,142`。
- 复现一（共享状态缺失）：`R.chunk_tokens_global=[]; R.retrieve("分块",chunks,index)` → `KeyError: KeyError(1)`，traceback 定位 `rag_demo.py:142, in <genexpr>`，`bmax = max(bm[i] for i in cand) or 1.0`（来源: 本轮命令输出）。
- 复现二（时序污染/错分）：`toks=[R.bigrams("RAG 分块策略 分块太大")]; R.chunk_tokens_global=toks; idx=R.TfidfIndex(toks); ... R.chunk_tokens_global=[R.bigrams("番茄炒蛋怎么做")]; idx.bm25(q)` → `correct_bm25= [(1.4285714285714286, 0)]`、`stale_bm25  = [(0.0, 0)]`（来源: 本轮命令输出）。
- 不修理由：修法是把 `chunk_tokens` 存进 `TfidfIndex` 实例并删掉全局（无复制成本，只用引用）；verifier 为两份 index 交错调用时 BM25 分数不变（来源: `rag_demo.py:81-92,133-145`）。

**3.4 表问答按子串选行，错答“Anna”为“Ann”** — `tools/table_qa.py:87-95`：`if str(cell).lower() in q: return row`。
- 复现：`python3 - <<'PY' ... from tools.table_qa import answer; t={"columns":["name","city"],"rows":[["Ann","Beijing"],["Anna","Shanghai"]]}; print(answer(t,"anna 的城市")) ... PY`。
- 输出：`('Beijing', {'cols': ['city'], 'agg': None, 'filter': {'name': 'Ann'}, 'target': 'city'})`（来源: 本轮命令输出）；期望 `Shanghai`。
- 不修理由：修法为等值/边界匹配（或最长值优先）并把 `filter` 写入真实命中行；verifier 为该 fixture 必须返回 `Shanghai`（来源: `tools/table_qa.py:83-96,146-155`）。

**3.5 单个坏文件使整批解析失败** — `rag_demo.py:38-42`。
- 断链复现：`os.symlink('/nonexistent/secret.md', d/'broken.md'); R.parse_docs(d)` → `FileNotFoundError: [Errno 2] No such file or directory: '/data2/tmp/rag-link-i4g2sudr/broken.md'`（来源: 本轮命令输出）。
- 权限复现：`os.chmod(f,0); R.parse_docs(d)`（本机 `id -u` → `1000`）→ `PermissionError: [Errno 13] Permission denied: '/data2/tmp/rag-perm-nwkbxe82/private.md'`（来源: 本轮命令输出）。
- 不修理由：修法为逐文件 `try/except OSError` 汇总为可读错误或跳过并计数；verifier 为坏文件不影响其余文档、错误列表含 `path:line`（来源: `rag_demo.py:36-49`）。

**3.6 失败注入中已查且有防线的部分（不是漏洞）** — `tools/rankgpt_rerank.py:76-88`。
- 复现：`listwise_rerank("q",["a","b"])` → `NoLLMError: 未注入 llm_fn：本仓无 LLM，拒绝伪造排序结果`；`parse_permutation("[1] > [1]",2)` → `None`（来源: 本轮命令输出）。
- 结论：未接 LLM 时 fail-closed 成立，与 `README.md:62-64`、`PREREG.md:40-42` 一致（来源: 文件原文）。

## 4. 假设你有无限时间，重新审视整个技术方案。 <!-- 来源: `.agent-memory/prompts/five-questions.md:41` -->

**裁决：采纳（只采纳设计结论，未实施）。** 理由：当前最贵的决定不是“用了字二元组”，而是把索引输入藏在模块全局、并把冻结小样本当质量保证；这两点直接制造了 3.3 和 5/5 不可外推的后果（来源: `rag_demo.py:129`、`README.md:58-60`）。

- 当前方案最贵的一个决定：`run_pipeline()` 在 `rag_demo.py:156-158` 写全局 `chunk_tokens_global`，而 `retrieve()` 在 `rag_demo.py:133-145` 隐式读它；`tests/test_baseline.py:16-22` 只守 `hits == 5` 与 `mrr ≈ 1.0`，不守状态隔离（来源: 文件原文）。
- 如果今天重做：`TfidfIndex` 构造时接收并持有 `tokens` 引用，`retrieve(query, chunks, index)` 只用 `index`；配置用不可变 dataclass 替代 `MAX_CHARS/OVERLAP/CANDIDATES/W_COS/W_BM25/TOP_K`（`rag_demo.py:18-23`）；测试分两层——边界单测 + 冻结集成，golden 集继续冻结（来源: `rag_demo.py:18-32`、`tests/test_baseline.py:1-22`）。
- 真该改 vs 只是更优雅：真该改＝移除全局（3.3 已实锤错分）；只是更优雅＝插件化 retriever/服务化 API（当前 `4476` 行、`32` 个 Python 文件，`wc -l` 本轮输出，服务化无实测收益）（来源: 本轮 `wc -l` 输出）。
- 迁移成本与回滚点：核心 `rag_demo.py` 为 `204` 行，`tools/` 为 `793` 行，`tests/` 为 `609` 行（来源: 本轮 `wc -l` 输出）；25 个测试须保持全绿（来源: `25 passed in 0.53s`，本轮 `pytest` 输出）；回滚点＝单个本地 commit 的 `git revert`，本轮不动源码。
- 与第 1/2 条交叉：把全局改成实例引用不增加拷贝，进程内检索仍为 `median=154.1us`（来源: 本轮 `R.retrieve × 200` 输出），不推翻第 1 条；也不新增/删除功能，不推翻第 2 条（来源: 本轮 `4476 total`，`wc -l` 输出）。

## 5. 以顶级工程师的标准，把这个项目重新打磨一遍。 <!-- 来源: `.agent-memory/prompts/five-questions.md:45` -->

**裁决：采纳（只列有判据的差距，未实施）。** 理由：现有 CI 与冻结测试确实存在，但本轮发现的崩溃/错分没有任何回归测试覆盖，且错误不可读（来源: 下列命令输出与 `path:line`）。

| # | 现状证据 | 差距 | 改法 | 验证方式 |
|---|---|---|---|---|
| 5.1 | `grep -R -n -E 'chunk_text\|TfidfIndex\(\|chunk_tokens_global' tests/` 本轮无输出；`pytest` 仍 `25 passed in 0.53s` | 3.1/3.2/3.3 三类真漏洞零测试覆盖 | 先补 `tests/test_boundaries.py` 的空语料/`overlap>=max_chars`/双 index 交错三例 | 修前红、修后绿，且原 `25 passed` 不缩水 |
| 5.2 | `rag_demo.py:92` 抛 `ZeroDivisionError`，`rag_demo.py:38-42` 抛 `FileNotFoundError`/`PermissionError`（本轮复现输出） | 错误处理不可读、不可聚合 | 显式 `ValueError("empty corpus")`；逐文件收集 `OSError` 后统一报错 | 同输入不再有 traceback；错误文本含失败路径 |
| 5.3 | `rag_demo.py:114,129,139,142` 隐式全局；`stale_bm25=0.0` vs `correct_bm25=1.4285714285714286`（本轮输出） | 命名与边界不清，调用顺序改变结果 | tokens 收进 `TfidfIndex`，删 `chunk_tokens_global` | 两 index 交错调用分数稳定；`grep` 无全局命中 |
| 5.4 | `tools/table_qa.py:87-95` 把 `Ann` 当 `anna` 命中（本轮 `answer()` 输出） | 行选择用子串而非边界匹配 | 最长值优先 + 等值/边界匹配 | `answer(t,"anna 的城市")` 必须返回 `Shanghai` |

- 已查且无有判据差距：CI 在 `.github/workflows/checks.yml:2,9-17` 对 `push/pull_request` 跑 `python -m pytest tests -q`，矩阵 `3.10/3.12`；本轮 `make eval` 与 `pytest` 全绿（来源: 本轮命令输出）。README 的 `25 passed`、`5/5`、`MRR = 1.000` 与本轮实跑一致（来源: `README.md:24-26,51-54` 与本轮命令输出）。零依赖声明与工具链可独立运行（来源: `tools/rerank_ndcg.py` / `tools/confidence_gate.py` 本轮 `rc=0`）。
- 一次打磨只做能验证的部分：本轮只审不改，上述四项全部进待办；不写“更优雅”但无判据的建议（来源: `.agent-memory/prompts/five-questions.md:45-48`）。

---

## 待办 / 未做

- **做不到**：第 1 条同一 CLI 的 `100` 倍目标；卡在解释器启动同量级与每次重建索引，目标 `0.507ms`（来源: 本轮计时与 `python3 -c 'print(50.7/100)'` 输出）。常驻进程形态的 `329x` 只是可测上界，本轮未实现（来源: 本轮 `R.retrieve × 200` 与 `python3 -c 'print(50.7/0.1541)'` 输出）。
- **未做（只审不改）**：第 2 条未删任何代码（可安全删除 `2` 行来源: `bline/w4_ablation.py:161-162`）；第 3 条 3.1–3.5 未修；第 4 条实例索引重构未做；第 5 条 5.1–5.4 未做。
- **未测量**：真并发线程压测、超大语料、Windows/CRLF；卡在资源闸 `rc=1` 与 AGENTS.md 第 17 条禁本地长跑（来源: 本轮 `resource-guard.py --check` 输出）。并发结论来自确定性全局注入而非多线程竞态（来源: 3.3 本轮复现输出）。
- **未碰**：`?? presentation.py`（来源: 本轮 `git status --porcelain` 输出）、`rag_demo.py`、`docs/`、`bline/`、`tests/`、`.github/`；没有 commit、没有 push。
- **工作区卫生**：`rag_min_demo/notes/` 为本轮新建目录，报告是本轮唯一新增项目文件（来源: `mkdir -p rag_min_demo/notes` 本轮 `mkdir_rc=0` 与 git status 输出）。

一句话：这个项目最值得先做的一件事——**先补边界单测，再把 `chunk_tokens_global` 收进 `TfidfIndex` 并修掉空语料除零与 `overlap >= max_chars` 死循环**，因为这三处会让程序在真实输入下崩溃、挂住或静默错分（来源: `rag_demo.py:92,67-69,114,129,139,142` 与本轮复现输出）。
