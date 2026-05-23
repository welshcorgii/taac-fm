"""PCVR Parquet dataset module (performance-tuned).

Reads raw multi-column Parquet directly and obtains feature metadata from
``schema.json``.

Optimizations:
- Pre-allocated numpy buffers to eliminate ``np.zeros`` + ``np.stack`` overhead.
- Fused padding loop over sequence domains that writes directly into a 3D buffer.
- Pre-computed column-index lookup to avoid per-row string lookups.
- ``file_system`` tensor-sharing strategy to work around ``/dev/shm`` exhaustion
  when using many DataLoader workers.
"""

import os
import logging
import random
import json
import gc

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
import torch.multiprocessing
from torch.utils.data import IterableDataset, DataLoader
from typing import Any, Dict, Iterator, List, Optional, Tuple

# numpy.typing is available since numpy >= 1.20; on older numpy fall back to a
# no-op shim so that forward-referenced annotations like ``npt.NDArray[np.int64]``
# keep working as plain strings without raising at import time.
try:
    import numpy.typing as npt  # noqa: F401
except ImportError:  # pragma: no cover
    class _NptFallback:  # type: ignore[no-redef]
        NDArray = Any

    npt = _NptFallback()  # type: ignore[assignment]


# ─────────────────────────── Feature Schema ──────────────────────────────────


class FeatureSchema:
    """Records ``(feature_id, offset, length)`` for each feature so downstream
    code can locate the segment of the flattened tensor that belongs to a
    specific feature id.

    For int features:
      - int_value: length = 1
      - int_array: length = array length
      - int_array_and_float_array: int part length
    For dense features:
      - float_value: length = 1
      - float_array: length = array length
      - int_array_and_float_array: float part length
    """

    def __init__(self) -> None:
        # Ordered list of (feature_id, offset, length).
        self.entries: List[Tuple[int, int, int]] = []
        self.total_dim: int = 0
        # Quick lookup from fid to its (offset, length).
        self._fid_to_entry: Dict[int, Tuple[int, int]] = {}

    def add(self, feature_id: int, length: int) -> None:
        """Append a feature to the schema."""
        offset = self.total_dim
        self.entries.append((feature_id, offset, length))
        self._fid_to_entry[feature_id] = (offset, length)
        self.total_dim += length

    def get_offset_length(self, feature_id: int) -> Tuple[int, int]:
        """Get ``(offset, length)`` for a feature_id."""
        return self._fid_to_entry[feature_id]

    @property
    def feature_ids(self) -> List[int]:
        """Return all feature_ids in their insertion order."""
        return [fid for fid, _, _ in self.entries]

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a plain dict (for JSON dumping)."""
        return {
            'entries': self.entries,
            'total_dim': self.total_dim,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'FeatureSchema':
        """Reconstruct a :class:`FeatureSchema` from its dict form."""
        schema = cls()
        for fid, offset, length in d['entries']:
            schema.entries.append((fid, offset, length))
            schema._fid_to_entry[fid] = (offset, length)
        schema.total_dim = d['total_dim']
        return schema

    def __repr__(self) -> str:
        lines = [f"FeatureSchema(total_dim={self.total_dim}, features=["]
        for fid, offset, length in self.entries:
            lines.append(f"  fid={fid}: offset={offset}, length={length}")
        lines.append("])")
        return "\n".join(lines)

# Use filesystem-based tensor sharing (instead of /dev/shm) to avoid running
# out of shared memory when many DataLoader workers are active.
torch.multiprocessing.set_sharing_strategy('file_system')

# Time-delta bucket boundaries (64 edges -> 65 buckets: 0=padding, 1..64).
BUCKET_BOUNDARIES = np.array([
    5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60,
    120, 180, 240, 300, 360, 420, 480, 540, 600,
    900, 1200, 1500, 1800, 2100, 2400, 2700, 3000, 3300, 3600,
    5400, 7200, 9000, 10800, 12600, 14400, 16200, 18000, 19800, 21600,
    32400, 43200, 54000, 64800, 75600, 86400,
    172800, 259200, 345600, 432000, 518400, 604800,
    1123200, 1641600, 2160000, 2592000,
    4320000, 6048000, 7776000,
    11664000, 15552000,
    31536000,
], dtype=np.int64)

# Total number of time-bucket embedding slots (= number of boundaries + 1, with
# padding=0 included).
#
# This constant is uniquely determined by the length of BUCKET_BOUNDARIES; on
# the model side, ``nn.Embedding(num_embeddings=NUM_TIME_BUCKETS)`` must match
# this value exactly, otherwise an IndexError may be raised at runtime.
#
# That is why ``train.py`` / ``infer.py`` only expose the boolean flag
# ``--use_time_buckets`` and derive the concrete bucket count from here.
NUM_TIME_BUCKETS = len(BUCKET_BOUNDARIES) + 1

# 共享的小时桶特征配置：
# - 0 保留给 padding
# - 1..24 表示北京时间的 24 个整点小时槽位
SECONDS_PER_HOUR = 3600
SECONDS_PER_DAY = 24 * SECONDS_PER_HOUR
BEIJING_UTC_OFFSET_SECONDS = 8 * SECONDS_PER_HOUR
NUM_HOUR_BUCKETS = 25
NUM_DAY_BUCKETS = 32
NUM_WEEK_BUCKETS = 8


class PCVRParquetDataset(IterableDataset):
    """直接从 Parquet 读取并整理 PCVR 训练样本的数据集。

    该数据集负责完成以下事情：
    1. 读取 schema.json，确定各类特征的 fid、vocab_size、offset、length
    2. 把 Parquet 多列原始数据整理成模型可直接消费的 batch 字典
    3. 对离散特征做 padding / 截断 / OOB 裁剪
    4. 对序列特征按 domain 组织成 (B, S, L) 的 3D 张量
    5. 若配置了时间戳列，则进一步生成时间差 bucket 特征

    特征约定：
    - int features: 单值或 list<int>；<=0 的值统一映射成 0（padding / missing）
    - dense features: list<float>，按 schema 指定维度补齐
    - sequence features: list<int64>，按 domain 分组，包含 side-info 列和可选时间戳列
    - label: 使用 ``label_type == 2`` 作为正样本
    """


    def __init__(
        self,
        parquet_path: str,
        schema_path: str,
        batch_size: int = 256,
        seq_max_lens: Optional[Dict[str, int]] = None,
        shuffle: bool = True,
        buffer_batches: int = 20,
        row_group_range: Optional[Tuple[int, int]] = None,
        timestamp_lower_bound: Optional[int] = None,
        timestamp_upper_bound: Optional[int] = None,
        num_rows_override: Optional[int] = None,
        clip_vocab: bool = True,
        is_training: bool = True,
    ) -> None:
        """
        Args:
            parquet_path: either a directory containing ``*.parquet`` files or
                a single parquet file path.
            schema_path: path of the schema JSON describing feature layouts.
            batch_size: fixed batch size used for the pre-allocated buffers.
            seq_max_lens: optional per-domain override of sequence truncation,
                e.g. ``{'seq_d': 256}``. Domains not listed fall back to the
                schema default of 256.
            shuffle: whether to shuffle within a ``buffer_batches``-sized window.
            buffer_batches: shuffle buffer size in units of batches.
            row_group_range: ``(start, end)`` slice of Row Groups; ``None`` to
                use all Row Groups.
            timestamp_lower_bound: inclusive lower bound for ``timestamp``。
            timestamp_upper_bound: exclusive upper bound for ``timestamp``。
            num_rows_override: 时间窗口过滤后的精确行数，用于 ``__len__`` 和日志。
            clip_vocab: if True, clip out-of-bound ids to 0; if False, raise.
            is_training: if True, derive ``label`` from ``label_type == 2``;
                if False, return an all-zeros label column.
        """
        super().__init__()

        # Accept either a directory or a single file path.
        if os.path.isdir(parquet_path):
            import glob
            files = sorted(glob.glob(os.path.join(parquet_path, '*.parquet')))
            if not files:
                raise FileNotFoundError(f"No .parquet files in {parquet_path}")
            self._parquet_files = files
        else:
            self._parquet_files = [parquet_path]

        self.batch_size = batch_size
        self.shuffle = shuffle
        self.buffer_batches = buffer_batches
        self.timestamp_lower_bound = timestamp_lower_bound
        self.timestamp_upper_bound = timestamp_upper_bound
        self.clip_vocab = clip_vocab
        self.is_training = is_training
        # Out-of-bound statistics:
        #   {(group, col_idx): {'count': N, 'max': M, 'min_oob': M, 'vocab': V}}
        self._oob_stats: Dict[Tuple[str, int], Dict[str, int]] = {}

        # Build the list of Row Groups.
        self._rg_list = []
        for f in self._parquet_files:
            pf = pq.ParquetFile(f)
            for i in range(pf.metadata.num_row_groups):
                self._rg_list.append((f, i, pf.metadata.row_group(i).num_rows))

        if row_group_range is not None:
            start, end = row_group_range
            self._rg_list = self._rg_list[start:end]

        raw_num_rows = sum(r[2] for r in self._rg_list)
        self.num_rows = int(num_rows_override) if num_rows_override is not None else raw_num_rows

        # Load schema.json.
        self._load_schema(schema_path, seq_max_lens or {})

        # ---- Pre-compute column index lookup ----
        pf = pq.ParquetFile(self._parquet_files[0])
        schema_names = pf.schema_arrow.names
        self._col_idx = {name: i for i, name in enumerate(schema_names)}
        self._timestamp_col_idx = self._require_col_idx('timestamp')

        # ---- Pre-allocate numpy buffers ----
        B = batch_size
        self._buf_user_int = np.zeros((B, self.user_int_schema.total_dim), dtype=np.int64)
        self._buf_item_int = np.zeros((B, self.item_int_schema.total_dim), dtype=np.int64)
        self._buf_user_dense = np.zeros((B, self.user_dense_schema.total_dim), dtype=np.float32)
        self._buf_seq = {}
        self._buf_seq_tb = {}
        self._buf_seq_hb = {}
        self._buf_seq_db = {}
        self._buf_seq_wb = {}
        self._buf_seq_lens = {}
        for domain in self.seq_domains:
            max_len = self._seq_maxlen[domain]
            n_feats = len(self.sideinfo_fids[domain])
            self._buf_seq[domain] = np.zeros((B, n_feats, max_len), dtype=np.int64)
            self._buf_seq_tb[domain] = np.zeros((B, max_len), dtype=np.int64)
            self._buf_seq_hb[domain] = np.zeros((B, max_len), dtype=np.int64)
            self._buf_seq_db[domain] = np.zeros((B, max_len), dtype=np.int64)
            self._buf_seq_wb[domain] = np.zeros((B, max_len), dtype=np.int64)
            self._buf_seq_lens[domain] = np.zeros(B, dtype=np.int64)

        # ---- Pre-compute (col_idx, offset, vocab_size) plans for int columns ----
        self._user_int_plan = []  # [(col_idx, dim, offset, vocab_size), ...]
        offset = 0
        for fid, vs, dim in self._user_int_cols:
            ci = self._col_idx.get(f'user_int_feats_{fid}')
            self._user_int_plan.append((ci, dim, offset, vs))
            offset += dim

        self._item_int_plan = []
        offset = 0
        for fid, vs, dim in self._item_int_cols:
            ci = self._col_idx.get(f'item_int_feats_{fid}')
            self._item_int_plan.append((ci, dim, offset, vs))
            offset += dim

        self._user_dense_plan = []
        offset = 0
        for fid, dim in self._user_dense_cols:
            ci = self._col_idx.get(f'user_dense_feats_{fid}')
            self._user_dense_plan.append((ci, dim, offset))
            offset += dim

        # Sequence column plan: {domain: ([(col_idx, feat_slot, vocab_size), ...], ts_col_idx)}
        self._seq_plan = {}
        for domain in self.seq_domains:
            prefix = self._seq_prefix[domain]
            sideinfo_fids = self.sideinfo_fids[domain]
            ts_fid = self.ts_fids[domain]
            side_plan = []
            for slot, fid in enumerate(sideinfo_fids):
                ci = self._col_idx.get(f'{prefix}_{fid}')
                vs = self.seq_vocab_sizes[domain][fid]
                side_plan.append((ci, slot, vs))
            ts_ci = self._col_idx.get(f'{prefix}_{ts_fid}') if ts_fid is not None else None
            self._seq_plan[domain] = (side_plan, ts_ci)

        logging.info(
            f"PCVRParquetDataset: {self.num_rows} rows from "
            f"{len(self._parquet_files)} file(s), batch_size={batch_size}, "
            f"buffer_batches={buffer_batches}, shuffle={shuffle}, "
            f"timestamp_lower_bound={self.timestamp_lower_bound}, "
            f"timestamp_upper_bound={self.timestamp_upper_bound}")

    def _load_schema(self, schema_path: str, seq_max_lens: Dict[str, int]) -> None:
        """从 schema.json 读取并构建各类特征的内部描述。

        这里会解析出：
        - user_int / item_int 的 FeatureSchema 和按位置展开的 vocab_size 列表
        - user_dense 的 FeatureSchema
        - 各个 sequence domain 的 side-info 特征、时间戳特征、最大截断长度等元信息

        特别注意 sequence 部分：
        - ``cfg['features']`` 中会同时包含 side-info fid 和 ts_fid
        - 其中 ts_fid 不参与普通序列 embedding，而是用于构造 time bucket
        - ``seq_domain_vocab_sizes[domain]`` 只保留 side-info 特征的 vocab_size，
          顺序与后续模型中 ``seq_data[domain]`` 的特征槽位一一对应
        """
        with open(schema_path, 'r', encoding='utf-8') as f:
            raw = json.load(f)

        # ---- user_int: [[fid, vocab_size, dim], ...] ----
        # 这里的 dim 表示该离散特征在扁平化后占多少列：
        # - 单值特征通常 dim=1
        # - 多值特征会被展开为多个位置
        self._user_int_cols: List[List[int]] = raw['user_int']
        self.user_int_schema: FeatureSchema = FeatureSchema()
        self.user_int_vocab_sizes: List[int] = []
        for fid, vs, dim in self._user_int_cols:
            self.user_int_schema.add(fid, dim)
            self.user_int_vocab_sizes.extend([vs] * dim)

        # ---- item_int ----
        self._item_int_cols: List[List[int]] = raw['item_int']
        self.item_int_schema: FeatureSchema = FeatureSchema()
        self.item_int_vocab_sizes: List[int] = []
        for fid, vs, dim in self._item_int_cols:
            self.item_int_schema.add(fid, dim)
            self.item_int_vocab_sizes.extend([vs] * dim)

        # ---- user_dense: [[fid, dim], ...] ----
        self._user_dense_cols: List[List[int]] = raw['user_dense']
        self.user_dense_schema: FeatureSchema = FeatureSchema()
        for fid, dim in self._user_dense_cols:
            self.user_dense_schema.add(fid, dim)

        # ---- item_dense (当前为空) ----
        self.item_dense_schema: FeatureSchema = FeatureSchema()

        # ---- sequence domains ----
        # raw['seq'] 是一个按 domain 组织的配置字典。
        # 每个 domain 会描述：
        # - prefix: Parquet 中该 domain 列名前缀
        # - ts_fid: 时间戳 fid（可选）
        # - features: [(fid, vocab_size), ...]
        self._seq_cfg: Dict[str, Dict[str, Any]] = raw['seq']
        self.seq_domains: List[str] = sorted(self._seq_cfg.keys())
        self.seq_feature_ids: Dict[str, List[int]] = {}
        self.seq_vocab_sizes: Dict[str, Dict[int, int]] = {}
        self.seq_domain_vocab_sizes: Dict[str, List[int]] = {}
        self.ts_fids: Dict[str, Optional[int]] = {}
        self.sideinfo_fids: Dict[str, List[int]] = {}
        self._seq_prefix: Dict[str, str] = {}
        self._seq_maxlen: Dict[str, int] = {}

        for domain in self.seq_domains:
            cfg = self._seq_cfg[domain]
            self._seq_prefix[domain] = cfg['prefix']
            ts_fid = cfg['ts_fid']
            self.ts_fids[domain] = ts_fid

            all_fids = [fid for fid, vs in cfg['features']]
            self.seq_feature_ids[domain] = all_fids
            self.seq_vocab_sizes[domain] = {fid: vs for fid, vs in cfg['features']}

            # sideinfo = 除时间戳特征外真正参与 sequence embedding 的特征。
            sideinfo = [fid for fid in all_fids if fid != ts_fid]
            self.sideinfo_fids[domain] = sideinfo
            self.seq_domain_vocab_sizes[domain] = [
                self.seq_vocab_sizes[domain][fid] for fid in sideinfo
            ]

            # 每个 domain 的序列最大长度来自两处：
            # 1. 运行参数 seq_max_lens override（优先级更高）
            # 2. 默认回退到 256
            # 这个长度会同时决定：
            # - dataset 输出时该 domain 的序列截断长度
            # - 预分配 buffer 的第三维大小
            self._seq_maxlen[domain] = seq_max_lens.get(domain, 256)

    def __len__(self) -> int:
        # 对开启时间窗口过滤的数据集，使用过滤后的精确行数估算 batch 数。
        return (self.num_rows + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        worker_info = torch.utils.data.get_worker_info()
        rg_list = self._rg_list
        if worker_info is not None and worker_info.num_workers > 1:
            rg_list = [rg for i, rg in enumerate(rg_list)
                       if i % worker_info.num_workers == worker_info.id]

        buffer: List[Dict[str, Any]] = []
        for file_path, rg_idx, _ in rg_list:
            pf = pq.ParquetFile(file_path)
            for batch in pf.iter_batches(batch_size=self.batch_size, row_groups=[rg_idx]):
                # 先按 timestamp 窗口过滤，再进入后续 batch 整理逻辑。
                batch = self._filter_batch_by_timestamp(batch)
                if batch.num_rows == 0:
                    continue
                batch_dict = self._convert_batch(batch)
                if self.shuffle and self.buffer_batches > 1:
                    buffer.append(batch_dict)
                    if len(buffer) >= self.buffer_batches:
                        yield from self._flush_buffer(buffer, is_last=False)
                else:
                    yield batch_dict

        if buffer:
            yield from self._flush_buffer(buffer, is_last=True)

        del buffer
        gc.collect()

    def _flush_buffer(
        self, buffer: List[Dict[str, Any]], is_last: bool = False
    ) -> Iterator[Dict[str, Any]]:
        """Concatenate the buffered batches, shuffle at the row level, then
        re-slice and yield batch-sized chunks. Non-final flushes keep the tail.
        """
        if not buffer:
            return

        merged: Dict[str, torch.Tensor] = {}
        non_tensor_keys: Dict[str, Any] = {}
        for k in buffer[0].keys():
            if isinstance(buffer[0][k], torch.Tensor):
                merged[k] = torch.cat([b[k] for b in buffer], dim=0)
            else:
                non_tensor_keys[k] = buffer[0][k]
        total_rows = merged['label'].shape[0]
        rand_idx = torch.randperm(total_rows) if self.shuffle else torch.arange(total_rows)

        # 非最后一次 flush 时，只吐出整 batch，零头保留到下一轮，避免过早产生碎批次。
        limit = total_rows if is_last else (total_rows // self.batch_size) * self.batch_size
        for i in range(0, limit, self.batch_size):
            end = min(i + self.batch_size, total_rows)
            batch: Dict[str, Any] = {k: v[rand_idx[i:end]] for k, v in merged.items()}
            batch.update(non_tensor_keys)
            yield batch

        buffer.clear()
        if not is_last and limit < total_rows:
            remainder: Dict[str, Any] = {k: v[rand_idx[limit:]] for k, v in merged.items()}
            remainder.update(non_tensor_keys)
            buffer.append(remainder)

        del merged

    def _require_col_idx(self, col_name: str) -> int:
        ci = self._col_idx.get(col_name)
        if ci is None:
            raise KeyError(f"Column `{col_name}` not found in parquet schema.")
        return ci

    def _filter_batch_by_timestamp(self, batch: "pa.RecordBatch") -> "pa.RecordBatch":
        """按配置的 timestamp 窗口过滤一个 RecordBatch。"""
        if self.timestamp_lower_bound is None and self.timestamp_upper_bound is None:
            return batch

        ts_col = batch.column(self._timestamp_col_idx)
        mask = None
        if self.timestamp_lower_bound is not None:
            mask = pc.greater_equal(ts_col, self.timestamp_lower_bound)
        if self.timestamp_upper_bound is not None:
            upper_mask = pc.less(ts_col, self.timestamp_upper_bound)
            mask = upper_mask if mask is None else pc.and_(mask, upper_mask)
        if mask is None:
            return batch
        return batch.filter(mask)

    def _record_oob(
        self,
        group: str,
        col_idx: int,
        arr: "npt.NDArray[np.int64]",
        vocab_size: int,
    ) -> None:
        """Record out-of-bound indices and (optionally) clip them to 0,
        without printing to the console.
        - 记录超 vocab 的离散 id
        - 如果 clip_vocab=True，把 OOB id 置 0
        - 否则抛异常
        作用于user_int/item_int/sequence side-info
        """
        oob_mask = arr >= vocab_size
        if not oob_mask.any():
            return
        key = (group, col_idx)
        oob_vals = arr[oob_mask]
        n = int(oob_mask.sum())
        mx = int(oob_vals.max())
        mn = int(oob_vals.min())
        if key in self._oob_stats:
            s = self._oob_stats[key]
            s['count'] += n
            s['max'] = max(s['max'], mx)
            s['min_oob'] = min(s['min_oob'], mn)
        else:
            self._oob_stats[key] = {
                'count': n, 'max': mx, 'min_oob': mn, 'vocab': vocab_size,
            }
        if self.clip_vocab:
            arr[oob_mask] = 0
        else:
            raise ValueError(
                f"{group} col_idx={col_idx}: {n} values out of range "
                f"[0, {vocab_size}), actual=[{mn}, {mx}]. "
                f"Use clip_vocab=True to clip or fix schema.json")

    def dump_oob_stats(self, path: Optional[str] = None) -> None:
        """Dump out-of-bound statistics to a file if ``path`` is provided,
        otherwise to ``logging.info``.
        """
        if not self._oob_stats:
            logging.info("No out-of-bound values detected.")
            return
        lines = ["=== Out-of-Bound Stats ==="]
        for (group, ci), s in sorted(self._oob_stats.items()):
            direction = "TOO_HIGH" if s['min_oob'] >= s['vocab'] else "TOO_LOW"
            lines.append(
                f"  {group} col_idx={ci}: vocab={s['vocab']}, "
                f"oob_count={s['count']}, range=[{s['min_oob']}, {s['max']}], "
                f"{direction}")
        msg = "\n".join(lines)
        if path:
            with open(path, 'w') as f:
                f.write(msg + "\n")
            logging.info(f"OOB stats written to {path}")
        else:
            logging.info(msg)

    def _pad_varlen_int_column(
        self,
        arrow_col: "pa.ListArray",
        max_len: int,
        B: int,
    ) -> Tuple["npt.NDArray[np.int64]", "npt.NDArray[np.int64]"]:
        """Pad an Arrow ``ListArray`` of ints to shape ``[B, max_len]``.

        Values <= 0 are mapped to 0 (padding). Note: the raw data contains -1
        (missing); currently treated the same way as 0 (padding).

        Returns:
            A tuple ``(padded, lengths)`` where ``padded`` has shape
            ``[B, max_len]`` and ``lengths`` has shape ``[B]``.
        """
        offsets = arrow_col.offsets.to_numpy()
        values = arrow_col.values.to_numpy()

        padded = np.zeros((B, max_len), dtype=np.int64)
        lengths = np.zeros(B, dtype=np.int64)

        for i in range(B):
            start, end = int(offsets[i]), int(offsets[i + 1])
            raw_len = end - start
            if raw_len <= 0:
                continue
            use_len = min(raw_len, max_len)
            padded[i, :use_len] = values[start:start + use_len]
            lengths[i] = use_len

        padded[padded <= 0] = 0
        return padded, lengths

    # Backwards-compatible alias kept for bench_raw_dataset.py and other
    # external callers that pre-date the rename. New code should call
    # `_pad_varlen_int_column` directly.
    _pad_varlen_column = _pad_varlen_int_column

    def _pad_varlen_float_column(
        self,
        arrow_col: "pa.ListArray",
        max_dim: int,
        B: int,
    ) -> "npt.NDArray[np.float32]":
        """Pad an Arrow ``ListArray<float>`` to shape ``[B, max_dim]``."""
        offsets = arrow_col.offsets.to_numpy()
        values = arrow_col.values.to_numpy()

        padded = np.zeros((B, max_dim), dtype=np.float32)

        for i in range(B):
            start, end = int(offsets[i]), int(offsets[i + 1])
            raw_len = end - start
            if raw_len <= 0:
                continue
            use_len = min(raw_len, max_dim)
            padded[i, :use_len] = values[start:start + use_len]

        return padded

    def _time_deltas_to_bucket_ids(
        self,
        time_deltas: "npt.NDArray[np.int64]",
    ) -> "npt.NDArray[np.int64]":
        """Map non-negative time deltas to embedding bucket ids."""
        raw_buckets = np.clip(
            np.searchsorted(BUCKET_BOUNDARIES, time_deltas.ravel()),
            0, len(BUCKET_BOUNDARIES) - 1,
        )
        return raw_buckets.reshape(time_deltas.shape).astype(np.int64, copy=False) + 1

    def _timestamp_to_hour_bucket(
        self,
        timestamps: "npt.NDArray[np.int64]",
    ) -> "npt.NDArray[np.int64]":
        """把 Unix 时间戳映射到北京时间小时桶，返回值范围是 ``1..24``。"""
        local_seconds = (timestamps + BEIJING_UTC_OFFSET_SECONDS) % SECONDS_PER_DAY
        return (local_seconds // SECONDS_PER_HOUR).astype(np.int64, copy=False) + 1

    def _timestamp_to_day_bucket(
        self,
        timestamps: "npt.NDArray[np.int64]",
    ) -> "npt.NDArray[np.int64]":
        """把 Unix 时间戳映射到北京时间 day-of-month 桶，返回值范围是 ``1..31``。"""
        local_days = np.floor_divide(timestamps + BEIJING_UTC_OFFSET_SECONDS, SECONDS_PER_DAY)
        dates = np.datetime64('1970-01-01') + local_days.astype('timedelta64[D]')
        return (dates.astype('datetime64[D]') - dates.astype('datetime64[M]')).astype(np.int64) + 1

    def _timestamp_to_week_bucket(
        self,
        timestamps: "npt.NDArray[np.int64]",
    ) -> "npt.NDArray[np.int64]":
        """把 Unix 时间戳映射到北京时间 day-of-week 桶，返回值范围是 ``1..7``。"""
        local_days = np.floor_divide(timestamps + BEIJING_UTC_OFFSET_SECONDS, SECONDS_PER_DAY)
        return ((local_days + 3) % 7).astype(np.int64) + 1

    def _convert_batch(self, batch: "pa.RecordBatch") -> Dict[str, Any]:
        """将一个 Arrow RecordBatch 转换成模型可直接消费的 batch 字典。

        输出中主要包含：
        - user_int_feats: (B, user_int_total_dim)
        - user_dense_feats: (B, user_dense_total_dim)
        - item_int_feats: (B, item_int_total_dim)
        - item_dense_feats: (B, 0)
        - 每个 sequence domain 对应的：
            * domain: (B, S, L)
            * domain_len: (B,)
            * domain_time_bucket: (B, L)
            * domain_hour_bucket: (B, L)
            * domain_day_bucket: (B, L)
            * domain_week_bucket: (B, L)
            * row_hour_bucket: (B,)

        处理原则：
        - null / <=0 / OOB 的离散值尽量统一映射到 0
        - 多值特征按 schema 指定长度截断/补齐
        - 序列按每个 domain 的 max_len 截断到固定长度
        """
        B = batch.num_rows

        # ---- meta ----
        timestamps = batch.column(self._timestamp_col_idx).to_numpy().astype(np.int64)
        row_hour_buckets = self._timestamp_to_hour_bucket(timestamps)
        if self.is_training:
            # 训练时把 label_type == 2 视为正样本。
            labels = (batch.column(self._col_idx['label_type']).fill_null(0)
                      .to_numpy(zero_copy_only=False).astype(np.int64) == 2).astype(np.int64)
        else:
            labels = np.zeros(B, dtype=np.int64)
        user_ids = batch.column(self._col_idx['user_id']).to_pylist()

        # ---- user_int: 写入预分配的 2D buffer ----
        # 统一规则：null -> 0，<=0 -> 0，OOB -> clip 到 0（若 clip_vocab=True）。
        user_int = self._buf_user_int[:B]
        user_int[:] = 0
        for ci, dim, offset, vs in self._user_int_plan:
            col = batch.column(ci)
            if dim == 1:
                arr = col.fill_null(0).to_numpy(zero_copy_only=False).astype(np.int64)
                arr[arr <= 0] = 0
                if vs > 0:
                    self._record_oob('user_int', ci, arr, vs)
                else:
                    arr[:] = 0
                user_int[:, offset] = arr
            else:
                padded, _ = self._pad_varlen_int_column(col, dim, B)
                if vs > 0:
                    self._record_oob('user_int', ci, padded, vs)
                else:
                    padded[:] = 0
                user_int[:, offset:offset + dim] = padded

        # ---- item_int ----
        item_int = self._buf_item_int[:B]
        item_int[:] = 0
        for ci, dim, offset, vs in self._item_int_plan:
            col = batch.column(ci)
            if dim == 1:
                arr = col.fill_null(0).to_numpy(zero_copy_only=False).astype(np.int64)
                arr[arr <= 0] = 0
                if vs > 0:
                    self._record_oob('item_int', ci, arr, vs)
                else:
                    arr[:] = 0
                item_int[:, offset] = arr
            else:
                padded, _ = self._pad_varlen_int_column(col, dim, B)
                if vs > 0:
                    self._record_oob('item_int', ci, padded, vs)
                else:
                    padded[:] = 0
                item_int[:, offset:offset + dim] = padded

        # ---- user_dense ----
        # dense 特征只做定长补齐，不做 embedding。
        user_dense = self._buf_user_dense[:B]
        user_dense[:] = 0
        for ci, dim, offset in self._user_dense_plan:
            col = batch.column(ci)
            padded = self._pad_varlen_float_column(col, dim, B)
            user_dense[:, offset:offset + dim] = padded

        result = {
            'user_int_feats': torch.from_numpy(user_int.copy()),
            'user_dense_feats': torch.from_numpy(user_dense.copy()),
            'item_int_feats': torch.from_numpy(item_int.copy()),
            'item_dense_feats': torch.zeros(B, 0, dtype=torch.float32),
            'label': torch.from_numpy(labels),
            'timestamp': torch.from_numpy(timestamps),
            'row_hour_bucket': torch.from_numpy(row_hour_buckets.copy()),
            'user_id': user_ids,
            '_seq_domains': self.seq_domains,
        }

        # ---- Sequence features: 直接写入 3D buffer ----
        for domain in self.seq_domains:
            max_len = self._seq_maxlen[domain]
            side_plan, ts_ci = self._seq_plan[domain]

            # out: (B, S, L)
            # - B: batch size
            # - S: 该 domain 的 side-info 特征数
            # - L: 该 domain 的最大截断长度
            out = self._buf_seq[domain][:B]
            out[:] = 0
            lengths = self._buf_seq_lens[domain][:B]
            lengths[:] = 0

            # 先收集每个 side-info 列的 offsets / values / vocab_size。
            col_data = []
            for ci, slot, vs in side_plan:
                col = batch.column(ci)
                col_data.append((col.offsets.to_numpy(), col.values.to_numpy(), vs, ci))

            # 对每个 side-info 槽位逐条样本写入：
            # - 原始长度 rl
            # - 实际使用长度 ul = min(rl, max_len)
            # - 写入 out[i, c, :ul]
            # - lengths[i] 取各 side-info 中出现的最大有效长度
            for c, (offs, vals, vs, ci) in enumerate(col_data):
                for i in range(B):
                    s = int(offs[i])
                    e = int(offs[i + 1])
                    rl = e - s
                    if rl <= 0:
                        continue
                    ul = min(rl, max_len)
                    out[i, c, :ul] = vals[s:s + ul]
                    if ul > lengths[i]:
                        lengths[i] = ul

            # 序列离散值统一规则：<=0 视为 padding / missing。
            out[out <= 0] = 0

            # 按各个 side-info 特征自己的 vocab_size 做 OOB 检查。
            # 若 vs==0，则整个槽位清零，避免模型侧 embedding 越界。
            for c, (_, _, vs, ci) in enumerate(col_data):
                slice_c = out[:, c, :]
                if vs > 0:
                    self._record_oob(f'seq_{domain}', ci, slice_c, vs)
                else:
                    slice_c[:] = 0

            result[domain] = torch.from_numpy(out.copy())
            result[f'{domain}_len'] = torch.from_numpy(lengths.copy())

            # ---- Time bucketing ----
            # 若该 domain 存在时间戳列，则同时构造两类时间特征：
            # 1) time_bucket: 当前样本时间戳与序列时间戳的差值分桶
            # 2) hour_bucket: 序列时间戳映射到北京时间小时桶
            # 3) day_bucket: 序列时间戳映射到北京时间 day-of-month 桶
            # 4) week_bucket: 序列时间戳映射到北京时间 day-of-week 桶
            time_bucket = self._buf_seq_tb[domain][:B]
            time_bucket[:] = 0
            hour_bucket = self._buf_seq_hb[domain][:B]
            hour_bucket[:] = 0
            day_bucket = self._buf_seq_db[domain][:B]
            day_bucket[:] = 0
            week_bucket = self._buf_seq_wb[domain][:B]
            week_bucket[:] = 0
            if ts_ci is not None:
                ts_col = batch.column(ts_ci)
                ts_offs = ts_col.offsets.to_numpy()
                ts_vals = ts_col.values.to_numpy()
                ts_padded = np.zeros((B, max_len), dtype=np.int64)
                for i in range(B):
                    s = int(ts_offs[i])
                    e = int(ts_offs[i + 1])
                    rl = e - s
                    if rl <= 0:
                        continue
                    ul = min(rl, max_len)
                    ts_padded[i, :ul] = ts_vals[s:s + ul]

                ts_expanded = timestamps.reshape(-1, 1)
                time_diff = np.maximum(ts_expanded - ts_padded, 0)
                buckets = self._time_deltas_to_bucket_ids(time_diff)
                buckets[ts_padded == 0] = 0
                time_bucket[:] = buckets

                seq_hour_buckets = self._timestamp_to_hour_bucket(ts_padded)
                seq_hour_buckets[ts_padded == 0] = 0
                hour_bucket[:] = seq_hour_buckets

                seq_day_buckets = self._timestamp_to_day_bucket(ts_padded)
                seq_day_buckets[ts_padded == 0] = 0
                day_bucket[:] = seq_day_buckets

                seq_week_buckets = self._timestamp_to_week_bucket(ts_padded)
                seq_week_buckets[ts_padded == 0] = 0
                week_bucket[:] = seq_week_buckets

            result[f'{domain}_time_bucket'] = torch.from_numpy(time_bucket.copy())
            result[f'{domain}_hour_bucket'] = torch.from_numpy(hour_bucket.copy())
            result[f'{domain}_day_bucket'] = torch.from_numpy(day_bucket.copy())
            result[f'{domain}_week_bucket'] = torch.from_numpy(week_bucket.copy())

        return result



def get_pcvr_data(
    data_dir: str,
    schema_path: str,
    batch_size: int = 256,
    valid_ratio: float = 0.1,
    train_ratio: float = 1.0,
    num_workers: int = 16,
    buffer_batches: int = 20,
    shuffle_train: bool = True,
    seed: int = 42,
    clip_vocab: bool = True,
    seq_max_lens: Optional[Dict[str, int]] = None,
    **kwargs: Any,
) -> Tuple[DataLoader, DataLoader, PCVRParquetDataset]:
    """Create train / valid DataLoaders from raw multi-column Parquet files.

    The split is based on the global ``timestamp`` column:
    - train keeps rows with ``timestamp < cutoff``
    - valid keeps rows with ``timestamp >= cutoff``

    This guarantees train / valid time ranges do not overlap.
    - 基于 timestamp 排序后的时间边界切分
    - 再通过 timestamp_lower_bound / timestamp_upper_bound 精确过滤到 dataset 内

    这样做的好处是：
    - valid 更像真正的“时间上更晚的数据”
    - 不会因为 row group 划分方式导致时间泄漏
    """
    random.seed(seed)

    import glob as _glob

    pq_files = sorted(_glob.glob(os.path.join(data_dir, '*.parquet')))
    if not pq_files:
        raise FileNotFoundError(f"No .parquet files in {data_dir}")

    chunks: List[np.ndarray] = []
    for file_path in pq_files:
        pf = pq.ParquetFile(file_path)
        if 'timestamp' not in pf.schema_arrow.names:
            raise KeyError(
                f"Column `timestamp` not found in parquet schema for {file_path}"
            )
        for batch in pf.iter_batches(batch_size=65536, columns=['timestamp']):
            arr = batch.column(0).to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
            if arr.size > 0:
                chunks.append(arr.copy())

    if not chunks:
        raise ValueError(f"No rows found under {data_dir}")

    sorted_ts = np.sort(np.concatenate(chunks, axis=0).astype(np.int64, copy=False))
    total_rows = int(sorted_ts.size)
    if total_rows <= 0:
        raise ValueError("Cannot split an empty dataset")

    target_valid_rows = max(1, int(total_rows * valid_ratio))
    train_pool_rows = total_rows - target_valid_rows
    if train_pool_rows <= 0:
        raise ValueError(
            f"valid_ratio={valid_ratio} leaves no training rows for total_rows={total_rows}"
        )

    valid_lower_bound = int(sorted_ts[train_pool_rows])
    train_pool_rows = int(np.searchsorted(sorted_ts, valid_lower_bound, side='left'))
    if train_pool_rows <= 0:
        raise ValueError("Time split produced zero training rows")
    valid_rows = total_rows - train_pool_rows

    train_upper_bound = valid_lower_bound
    train_rows = train_pool_rows
    if train_ratio < 1.0:
        train_target_rows = max(1, int(train_pool_rows * train_ratio))
        if train_target_rows < train_pool_rows:
            train_upper_bound = int(sorted_ts[train_target_rows])
            train_rows = int(np.searchsorted(sorted_ts[:train_pool_rows], train_upper_bound, side='left'))

    logging.info(
        "Time split(timestamp): total_rows=%d, valid_ratio=%.6f, train_ratio=%.6f, "
        "train_rows=%d, valid_rows=%d, train_upper_bound=%s, valid_lower_bound=%s, gap_rows=%d",
        total_rows,
        valid_ratio,
        train_ratio,
        train_rows,
        valid_rows,
        train_upper_bound,
        valid_lower_bound,
        train_pool_rows - train_rows,
    )
    logging.info(
        "Time ranges(timestamp): train=[%s, %s], valid=[%s, %s], strict_non_overlap=%s",
        int(sorted_ts[0]),
        int(sorted_ts[train_rows - 1]),
        valid_lower_bound,
        int(sorted_ts[-1]),
        int(sorted_ts[train_rows - 1]) < valid_lower_bound,
    )

    train_dataset = PCVRParquetDataset(
        parquet_path=data_dir,
        schema_path=schema_path,
        batch_size=batch_size,
        seq_max_lens=seq_max_lens,
        shuffle=shuffle_train,
        buffer_batches=buffer_batches,
        timestamp_upper_bound=train_upper_bound,
        num_rows_override=train_rows,
        clip_vocab=clip_vocab,
    )

    use_cuda = torch.cuda.is_available()
    _train_kw = {}
    if num_workers > 0:
        _train_kw['persistent_workers'] = True
        _train_kw['prefetch_factor'] = 2

    train_loader = DataLoader(
        train_dataset, batch_size=None,
        num_workers=num_workers, pin_memory=use_cuda, **_train_kw,
    )

    valid_dataset = PCVRParquetDataset(
        parquet_path=data_dir,
        schema_path=schema_path,
        batch_size=batch_size,
        seq_max_lens=seq_max_lens,
        shuffle=False,
        buffer_batches=0,
        timestamp_lower_bound=valid_lower_bound,
        num_rows_override=valid_rows,
        clip_vocab=clip_vocab,
    )
    _valid_kw = {}
    if num_workers > 0:
        _valid_kw['persistent_workers'] = True
        _valid_kw['prefetch_factor'] = 2

    valid_loader = DataLoader(
        valid_dataset, batch_size=None,
        num_workers=num_workers, pin_memory=use_cuda, **_valid_kw,
    )

    logging.info(
        f"Parquet train: {train_rows} rows, valid: {valid_rows} rows, "
        f"batch_size={batch_size}, buffer_batches={buffer_batches}"
    )

    return train_loader, valid_loader, train_dataset


def get_pcvr_train_only_data(
    data_dir: str,
    schema_path: str,
    batch_size: int = 256,
    num_workers: int = 16,
    buffer_batches: int = 20,
    shuffle_train: bool = True,
    seed: int = 42,
    clip_vocab: bool = True,
    seq_max_lens: Optional[Dict[str, int]] = None,
    **kwargs: Any,
) -> Tuple[DataLoader, PCVRParquetDataset]:
    """Create a single training DataLoader that consumes the full dataset.全量训练"""
    random.seed(seed)

    train_dataset = PCVRParquetDataset(
        parquet_path=data_dir,
        schema_path=schema_path,
        batch_size=batch_size,
        seq_max_lens=seq_max_lens,
        shuffle=shuffle_train,
        buffer_batches=buffer_batches,
        clip_vocab=clip_vocab,
    )

    use_cuda = torch.cuda.is_available()
    train_kw = {}
    if num_workers > 0:
        train_kw['persistent_workers'] = True
        train_kw['prefetch_factor'] = 2

    train_loader = DataLoader(
        train_dataset,
        batch_size=None,
        num_workers=num_workers,
        pin_memory=use_cuda,
        **train_kw,
    )

    logging.info(
        "Parquet train-only: %d rows, batch_size=%d, buffer_batches=%d",
        train_dataset.num_rows,
        batch_size,
        buffer_batches,
    )

    return train_loader, train_dataset


def get_pcvr_train_with_tail_data(
    data_dir: str,
    schema_path: str,
    batch_size: int = 256,
    num_workers: int = 16,
    buffer_batches: int = 20,
    shuffle_train: bool = True,
    seed: int = 42,
    clip_vocab: bool = True,
    seq_max_lens: Optional[Dict[str, int]] = None,
    late_train_hours: float = 1.0,
    **kwargs: Any,
) -> Tuple[DataLoader, DataLoader, PCVRParquetDataset]:
    """Create main-train and late-train loaders from the full dataset.
    作用：
      - 把训练数据拆成两部分：
        a. 主训练集 main train
        b. 最后若干小时 tail train
    """
    random.seed(seed)

    if late_train_hours <= 0:
        raise ValueError("late_train_hours must be positive")

    import glob as _glob

    pq_files = sorted(_glob.glob(os.path.join(data_dir, '*.parquet')))
    if not pq_files:
        raise FileNotFoundError(f"No .parquet files in {data_dir}")

    chunks: List[np.ndarray] = []
    for file_path in pq_files:
        pf = pq.ParquetFile(file_path)
        if 'timestamp' not in pf.schema_arrow.names:
            raise KeyError(
                f"Column `timestamp` not found in parquet schema for {file_path}"
            )
        for batch in pf.iter_batches(batch_size=65536, columns=['timestamp']):
            arr = batch.column(0).to_numpy(zero_copy_only=False).astype(
                np.int64, copy=False)
            if arr.size > 0:
                chunks.append(arr.copy())

    if not chunks:
        raise ValueError(f"No rows found under {data_dir}")

    sorted_ts = np.sort(np.concatenate(chunks, axis=0).astype(np.int64, copy=False))
    total_rows = int(sorted_ts.size)
    if total_rows <= 1:
        raise ValueError("Tail split requires at least two rows")

    max_ts = int(sorted_ts[-1])
    late_train_seconds = int(late_train_hours * 3600)
    late_train_lower_bound = max_ts - late_train_seconds
    main_train_rows = int(np.searchsorted(sorted_ts, late_train_lower_bound, side='left'))
    late_train_rows = total_rows - main_train_rows

    if main_train_rows <= 0:
        raise ValueError(
            "Late-train split consumed the entire dataset. "
            f"late_train_hours={late_train_hours}, max_ts={max_ts}"
        )
    if late_train_rows <= 0:
        raise ValueError(
            "Late-train split produced zero rows. "
            f"late_train_hours={late_train_hours}, max_ts={max_ts}"
        )

    main_train_upper_bound = late_train_lower_bound

    main_train_dataset = PCVRParquetDataset(
        parquet_path=data_dir,
        schema_path=schema_path,
        batch_size=batch_size,
        seq_max_lens=seq_max_lens,
        shuffle=shuffle_train,
        buffer_batches=buffer_batches,
        timestamp_upper_bound=main_train_upper_bound,
        num_rows_override=main_train_rows,
        clip_vocab=clip_vocab,
    )

    late_train_dataset = PCVRParquetDataset(
        parquet_path=data_dir,
        schema_path=schema_path,
        batch_size=batch_size,
        seq_max_lens=seq_max_lens,
        shuffle=shuffle_train,
        buffer_batches=buffer_batches,
        timestamp_lower_bound=late_train_lower_bound,
        num_rows_override=late_train_rows,
        clip_vocab=clip_vocab,
    )

    use_cuda = torch.cuda.is_available()
    loader_kw = {}
    if num_workers > 0:
        loader_kw['persistent_workers'] = True
        loader_kw['prefetch_factor'] = 2

    main_train_loader = DataLoader(
        main_train_dataset,
        batch_size=None,
        num_workers=num_workers,
        pin_memory=use_cuda,
        **loader_kw,
    )
    late_train_loader = DataLoader(
        late_train_dataset,
        batch_size=None,
        num_workers=num_workers,
        pin_memory=use_cuda,
        **loader_kw,
    )

    logging.info(
        "Parquet no-valid tail split: total_rows=%d, main_train_rows=%d, "
        "late_train_rows=%d, max_ts=%d, late_train_lower_bound=%d, "
        "late_train_hours=%.3f, batch_size=%d, buffer_batches=%d",
        total_rows,
        main_train_rows,
        late_train_rows,
        max_ts,
        late_train_lower_bound,
        late_train_hours,
        batch_size,
        buffer_batches,
    )

    return main_train_loader, late_train_loader, main_train_dataset
