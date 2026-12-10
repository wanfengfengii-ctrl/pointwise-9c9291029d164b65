# tagorder

只读一遍源卷、把「追加 + 区间翻序」标签带压制成可独立查询成品的 Python 库。
成品通过调用者提供的 `read(offset, length)` 回调冷开查询，源卷在成品生成后
即可删除；查询也可以在另一个进程进行。

## 接口

```python
import tagorder

length = tagorder.pack(chunks, append)   # chunks: 非空 bytes-like 分片（≤64 KiB）
                                         # append(blob): 成品输出回调
value  = tagorder.at(read, i)            # 第 i 枚标签；越界返回 None
n      = tagorder.count(read, code, l, r)  # [l, r) 内 code 出现次数；区间非法抛 ValueError
```

- `pack` 成功返回最终逻辑长度；任何格式问题抛 `ValueError`，且 `append`
  从未被调用。同一源卷在 64 KiB 内任意非空分片下产出字节完全相同的成品。
- `at` / `count` 的 `read` 只读取成品，不依赖源卷。
- 拒收不会污染进程，之后可继续 `pack` 其他卷。

## 源卷格式（小端）

| 部分 | 内容 |
| --- | --- |
| 卷头 | 4 字节 ASCII `TO01` |
| 追加记录（标签 0） | 1 字节 `0x00` + 无符号四字节 code + 无符号八字节**正**次数 |
| 翻序记录（标签 1） | 1 字节 `0x01` + 无符号八字节左端点 + 无符号八字节右端点（左闭右开） |
| 结束记号 | 1 字节 `0xFF` + 四字节小端 CRC-32，覆盖含 `0xFF` 在内的此前全部字节（`zlib.crc32`） |

拒绝条件：标签 0/1 以外的非终止标记、零次追加、逻辑长度超过 2^63−1、
止点超过当时长度或止点早于起点、CRC 错、尾多字节、缺头/缺字段/缺结束记号。

## 实现要点

- **单遍流式解析**：解析器是字节级状态机，缓冲区维持在很小的滑动窗口内；
  CRC 增量计算，全部记录校验通过后才开始写成品，保证失败时 `append` 不触发。
- **游程隐式 Treap + 懒翻转**：每条追加记录是一个游程节点（字段放在紧凑
  `array` 存储中而非 Python 对象）。翻序只做两次 split/merge 并翻转懒标记，
  单次 O(log n)；节点在区间切开游程时才分裂。结束时中序遍历得到最终游程。
- **自包含成品（魔数 `TG01`）**：
  1. 64 字节定长头；
  2. 全局游程表 `(start, end, code)`，按带序排列，支撑 `at` 的二分；
  3. 按 code 排序的目录；
  4. 每个 code 一张段表 `(start, end, 前缀计数)`，把 `count(l, r)` 化为
     两次二分，冷查只需少量独立 `read`。
- 记录序列不同但最终带相同时，按最终位置查询的结果一致——查询只依赖最终带。

## 预算（满载：240000 条 × 1,000,000 枚、2000 次翻序、种子 821）

| 指标 | 预算 | 计量方式 |
| --- | --- | --- |
| pack 单进程 CPU | ≤ 24 s | `time.perf_counter` |
| 库的额外 Python 分配峰值 | ≤ 48 MiB | `tracemalloc`（仅包住 `pack`；源卷与 append 缓冲由调用者持有） |
| 成品体积 | ≤ 64 MiB | 成品文件大小 |
| 单次 count 冷查 read 总长度 | ≤ 96 KiB | 独立回调累计 `length` |

运行 `python3 -B bench/full_load.py` 实测并断言全部预算。

## 目录与入口

```
tagorder/__init__.py     库实现（pack / at / count）
tests/                   unittest 用例（含朴素与块表两套独立 oracle、拒收、冷开）
bench/full_load.py       满载预算核验
demo/run_demo.py         业务演示：合法卷、受控拒收、独立冷开、源卷删除
```

- 本地核验：`python3 -B -m unittest discover -s tests`
- 业务演示：`python3 -B demo/run_demo.py`
- 满载核验：`python3 -B bench/full_load.py`
