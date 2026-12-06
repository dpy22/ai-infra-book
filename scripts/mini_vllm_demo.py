"""Teaching-grade single-GPU Mini-vLLM inference engine (Chapter 13 Capstone).

Pure Python standard library implementation uniting Chapters 1-12:
- Sequence & SequenceGroup lifecycle with per-request SamplingParams
- BlockManager: logical-to-physical block tables, Copy-on-Write, and rolling-hash
  Prefix Caching with LRU eviction of zero-reference cached blocks
- ContinuousScheduler: iteration-level early exit, dynamic admission, Chunked Prefill
  token budget, and recomputation-based memory preemption
- ToyCausalAttentionModel & ModelRunner: exact paged causal attention directly over
  physical KV blocks using packed varlen offsets (cu_seqlens_q) and slot_mapping
"""

from __future__ import annotations

import hashlib
import math
import random
from collections import deque
from dataclasses import dataclass, field
from enum import Enum


class SequenceStatus(Enum):
    """Lifecycle states of a sequence inside Mini-vLLM."""

    WAITING = "waiting"
    RUNNING = "running"
    PREEMPTED = "preempted"
    FINISHED_EOS = "finished_eos"
    FINISHED_LENGTH = "finished_length"


@dataclass(frozen=True)
class SamplingParams:
    """Per-request decoding controls (temperature=0.0 selects greedy argmax)."""

    max_tokens: int = 8
    temperature: float = 0.0
    seed: int = 0

    def __post_init__(self) -> None:
        if self.max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if self.temperature < 0.0:
            raise ValueError("temperature must be non-negative")


@dataclass(frozen=True)
class EngineConfig:
    """Static resource and scheduling configuration for Mini-vLLM."""

    block_size: int = 4
    num_kv_blocks: int = 16
    max_num_seqs: int = 4
    max_num_batched_tokens: int = 8
    enable_prefix_caching: bool = True
    vocab_size: int = 32
    head_dim: int = 8
    eos_token_id: int = 0

    def __post_init__(self) -> None:
        if (
            self.block_size <= 0
            or self.num_kv_blocks <= 0
            or self.max_num_seqs <= 0
            or self.max_num_batched_tokens <= 0
            or self.vocab_size <= 0
            or self.head_dim <= 0
        ):
            raise ValueError("EngineConfig dimensions and budgets must be positive")


@dataclass
class Sequence:
    """Single autoregressive generation stream and its KV paging metadata."""

    seq_id: int
    prompt_tokens: list[int]
    sampling_params: SamplingParams = field(default_factory=SamplingParams)
    output_tokens: list[int] = field(default_factory=list)
    status: SequenceStatus = SequenceStatus.WAITING
    num_computed_tokens: int = 0
    block_table: list[int] = field(default_factory=list)
    cached_prefix_tokens: int = 0
    arrival_step: int = 0
    finish_step: int | None = None

    @property
    def all_tokens(self) -> list[int]:
        return self.prompt_tokens + self.output_tokens

    @property
    def total_len(self) -> int:
        return len(self.prompt_tokens) + len(self.output_tokens)

    @property
    def is_finished(self) -> bool:
        return self.status in (SequenceStatus.FINISHED_EOS, SequenceStatus.FINISHED_LENGTH)

    @property
    def num_uncomputed_tokens(self) -> int:
        return self.total_len - self.num_computed_tokens


@dataclass
class SequenceGroup:
    """Logical request container holding one or more co-scheduled sequences."""

    request_id: str
    sequences: list[Sequence]

    @property
    def is_finished(self) -> bool:
        return all(seq.is_finished for seq in self.sequences)


@dataclass
class PhysicalBlock:
    """Fixed-size physical KV Cache page inside the simulated GPU block pool."""

    block_id: int
    block_size: int
    head_dim: int
    ref_count: int = 0
    block_hash: str | None = None
    k_slots: list[list[float]] = field(default_factory=list)
    v_slots: list[list[float]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.k_slots:
            self.reset_payload()

    def reset_payload(self) -> None:
        self.k_slots = [[0.0] * self.head_dim for _ in range(self.block_size)]
        self.v_slots = [[0.0] * self.head_dim for _ in range(self.block_size)]


def compute_block_hash(parent_hash: str, token_ids: tuple[int, ...]) -> str:
    """Compute a chain hash uniquely identifying a full leading prefix block."""
    payload = f"{parent_hash}:{','.join(str(t) for t in token_ids)}".encode()
    return hashlib.blake2b(payload, digest_size=12).hexdigest()


class BlockManager:
    """PagedAttention block allocator with Copy-on-Write and LRU Prefix Caching."""

    def __init__(
        self,
        num_blocks: int,
        block_size: int,
        head_dim: int,
        *,
        enable_prefix_caching: bool = True,
    ) -> None:
        if num_blocks <= 0 or block_size <= 0 or head_dim <= 0:
            raise ValueError("num_blocks, block_size, and head_dim must be positive")
        self.block_size = block_size
        self.head_dim = head_dim
        self.enable_prefix_caching = enable_prefix_caching
        self.blocks = [
            PhysicalBlock(block_id=i, block_size=block_size, head_dim=head_dim)
            for i in range(num_blocks)
        ]
        # LRU deque of zero-ref blocks (head evicted first; hashed blocks remain warm until evicted)
        self.free_blocks: deque[int] = deque(range(num_blocks))
        self.hash_to_block: dict[str, int] = {}
        self.prefix_cache_hits = 0
        self.cow_copies = 0

    @property
    def num_free_blocks(self) -> int:
        return len(self.free_blocks)

    def _allocate_fresh_block(self) -> int:
        if not self.free_blocks:
            raise MemoryError("Physical KV block pool exhausted")
        bid = self.free_blocks.popleft()
        blk = self.blocks[bid]
        if blk.block_hash is not None and self.hash_to_block.get(blk.block_hash) == bid:
            del self.hash_to_block[blk.block_hash]
        blk.block_hash = None
        blk.ref_count = 1
        blk.reset_payload()
        return bid

    def _acquire_cached_block(self, bid: int) -> None:
        blk = self.blocks[bid]
        if blk.ref_count == 0:
            self.free_blocks.remove(bid)
        blk.ref_count += 1

    def match_prefix_blocks(self, tokens: list[int]) -> list[int]:
        """Match full prefix blocks in cache, always leaving >= 1 tail token to compute logits."""
        if not self.enable_prefix_caching or len(tokens) <= self.block_size:
            return []
        max_full = (len(tokens) - 1) // self.block_size
        matched: list[int] = []
        parent_hash = "ROOT"
        for b_idx in range(max_full):
            chunk = tuple(tokens[b_idx * self.block_size : (b_idx + 1) * self.block_size])
            h = compute_block_hash(parent_hash, chunk)
            bid = self.hash_to_block.get(h)
            if bid is None:
                break
            matched.append(bid)
            parent_hash = h
        return matched

    def _needs_cow(self, seq: Sequence, target_total_tokens: int) -> bool:
        return (
            bool(seq.block_table)
            and seq.num_computed_tokens % self.block_size != 0
            and target_total_tokens > seq.num_computed_tokens
            and self.blocks[seq.block_table[-1]].ref_count > 1
        )

    def blocks_needed_for_slots(self, seq: Sequence, target_total_tokens: int) -> int:
        needed_logical = math.ceil(target_total_tokens / self.block_size)
        extra = max(0, needed_logical - len(seq.block_table))
        return extra + (1 if self._needs_cow(seq, target_total_tokens) else 0)

    def allocate_prefix_and_slots(
        self, seq: Sequence, target_total_tokens: int
    ) -> list[tuple[int, int]]:
        """Attach cached prefix blocks on first admission and allocate writable KV slots."""
        if not seq.block_table and seq.num_computed_tokens == 0:
            matched = self.match_prefix_blocks(seq.all_tokens)
            for bid in matched:
                self._acquire_cached_block(bid)
                seq.block_table.append(bid)
            if matched:
                self.prefix_cache_hits += len(matched)
                seq.num_computed_tokens = len(matched) * self.block_size
                seq.cached_prefix_tokens = seq.num_computed_tokens

        if self._needs_cow(seq, target_total_tokens):
            old_bid = seq.block_table[-1]
            new_bid = self._allocate_fresh_block()
            old_blk, new_blk = self.blocks[old_bid], self.blocks[new_bid]
            for slot_idx in range(seq.num_computed_tokens % self.block_size):
                new_blk.k_slots[slot_idx] = list(old_blk.k_slots[slot_idx])
                new_blk.v_slots[slot_idx] = list(old_blk.v_slots[slot_idx])
            old_blk.ref_count -= 1
            if old_blk.ref_count == 0:
                self.free_blocks.append(old_bid)
            seq.block_table[-1] = new_bid
            self.cow_copies += 1

        needed_logical = math.ceil(target_total_tokens / self.block_size)
        while len(seq.block_table) < needed_logical:
            seq.block_table.append(self._allocate_fresh_block())

        return [
            (seq.block_table[pos // self.block_size], pos % self.block_size)
            for pos in range(seq.num_computed_tokens, target_total_tokens)
        ]

    def register_full_blocks(self, seq: Sequence) -> None:
        """Index newly completed full blocks into the rolling-hash prefix cache."""
        if not self.enable_prefix_caching:
            return
        full_blocks = seq.num_computed_tokens // self.block_size
        tokens, parent_hash = seq.all_tokens, "ROOT"
        for b_idx in range(full_blocks):
            chunk = tuple(tokens[b_idx * self.block_size : (b_idx + 1) * self.block_size])
            h = compute_block_hash(parent_hash, chunk)
            bid = seq.block_table[b_idx]
            blk = self.blocks[bid]
            if blk.block_hash is None:
                blk.block_hash = h
            self.hash_to_block.setdefault(blk.block_hash, bid)
            parent_hash = h

    def fork_sequence(self, src: Sequence, new_seq_id: int) -> Sequence:
        """Create a Copy-on-Write child sharing src's physical blocks at O(1) memory cost."""
        child = Sequence(
            seq_id=new_seq_id,
            prompt_tokens=list(src.prompt_tokens),
            sampling_params=src.sampling_params,
            output_tokens=list(src.output_tokens),
            status=src.status,
            num_computed_tokens=src.num_computed_tokens,
            block_table=list(src.block_table),
            cached_prefix_tokens=src.cached_prefix_tokens,
            arrival_step=src.arrival_step,
        )
        for bid in child.block_table:
            self.blocks[bid].ref_count += 1
        return child

    def free(self, seq: Sequence) -> None:
        """Release references, keeping hashed pages warm in the LRU free deque."""
        for bid in seq.block_table:
            blk = self.blocks[bid]
            blk.ref_count -= 1
            if blk.ref_count == 0:
                self.free_blocks.append(bid)
        seq.block_table.clear()


@dataclass(frozen=True)
class ScheduledBatch:
    """Packed mixed Prefill/Decode execution plan for a single engine iteration."""

    step_index: int
    sequences: tuple[Sequence, ...]
    scheduled_token_counts: tuple[int, ...]
    input_ids: tuple[int, ...]
    positions: tuple[int, ...]
    cu_seqlens_q: tuple[int, ...]
    slot_mapping: tuple[tuple[int, int], ...]
    context_lens: tuple[int, ...]
    preempted_seq_ids: tuple[int, ...]


class ContinuousScheduler:
    """Iteration-level scheduler with Chunked Prefill budget and Recompute preemption."""

    def __init__(self, config: EngineConfig, block_manager: BlockManager) -> None:
        self.config = config
        self.block_manager = block_manager
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []
        self.preemption_count = 0

    def add_sequence(self, seq: Sequence) -> None:
        seq.status = SequenceStatus.WAITING
        self.waiting.append(seq)

    def has_unfinished(self) -> bool:
        return bool(self.running or self.waiting)

    def _preempt_last_running(self) -> Sequence:
        victim = self.running.pop()
        self.block_manager.free(victim)
        victim.num_computed_tokens = 0
        victim.cached_prefix_tokens = 0
        victim.status = SequenceStatus.PREEMPTED
        self.waiting.appendleft(victim)
        self.preemption_count += 1
        return victim

    def schedule(self, step_index: int) -> ScheduledBatch:
        """Select active and newly admitted sequences within token and KV block budgets."""
        token_budget = self.config.max_num_batched_tokens
        scheduled_seqs: list[Sequence] = []
        scheduled_counts: list[int] = []
        input_ids: list[int] = []
        positions: list[int] = []
        cu_seqlens_q: list[int] = [0]
        slot_mapping: list[tuple[int, int]] = []
        context_lens: list[int] = []
        preempted_ids: list[int] = []

        def _pack(seq: Sequence, target_len: int, want: int) -> None:
            slots = self.block_manager.allocate_prefix_and_slots(seq, target_len)
            input_ids.extend(seq.all_tokens[seq.num_computed_tokens : target_len])
            positions.extend(range(seq.num_computed_tokens, target_len))
            slot_mapping.extend(slots)
            scheduled_seqs.append(seq)
            scheduled_counts.append(want)
            cu_seqlens_q.append(cu_seqlens_q[-1] + want)
            context_lens.append(target_len)

        # Phase 1: Running sequences (decode steps or continuing chunked prefill)
        idx = 0
        while idx < len(self.running) and token_budget > 0:
            seq = self.running[idx]
            want = min(seq.num_uncomputed_tokens, token_budget)
            target_len = seq.num_computed_tokens + want
            while self.block_manager.blocks_needed_for_slots(seq, target_len) > (
                self.block_manager.num_free_blocks
            ):
                if len(self.running) <= 1:
                    raise MemoryError(
                        f"Sequence {seq.seq_id} exceeds total KV pool ({self.config.num_kv_blocks})"
                    )
                victim = self._preempt_last_running()
                preempted_ids.append(victim.seq_id)
                if victim is seq:
                    break
            else:
                _pack(seq, target_len, want)
                token_budget -= want
                idx += 1
                continue
            break

        # Phase 2: Admit waiting/preempted sequences if slot, token, and KV budgets allow
        while (
            self.waiting
            and len(self.running) < self.config.max_num_seqs
            and token_budget > 0
            and not preempted_ids
        ):
            seq = self.waiting[0]
            matched = self.block_manager.match_prefix_blocks(seq.all_tokens)
            cached_toks = len(matched) * self.config.block_size
            want = min(seq.total_len - cached_toks, token_budget)
            target_len = cached_toks + want
            new_blocks = math.ceil(target_len / self.config.block_size) - len(matched)
            revive = sum(1 for bid in matched if self.block_manager.blocks[bid].ref_count == 0)
            if new_blocks + revive > self.block_manager.num_free_blocks:
                if not self.running:
                    raise MemoryError(f"Waiting sequence {seq.seq_id} cannot fit in empty KV pool")
                break
            self.waiting.popleft()
            seq.status = SequenceStatus.RUNNING
            self.running.append(seq)
            _pack(seq, target_len, want)
            token_budget -= want

        return ScheduledBatch(
            step_index=step_index,
            sequences=tuple(scheduled_seqs),
            scheduled_token_counts=tuple(scheduled_counts),
            input_ids=tuple(input_ids),
            positions=tuple(positions),
            cu_seqlens_q=tuple(cu_seqlens_q),
            slot_mapping=tuple(slot_mapping),
            context_lens=tuple(context_lens),
            preempted_seq_ids=tuple(preempted_ids),
        )


class ToyCausalAttentionModel:
    """Deterministic single-layer causal attention model running over paged KV blocks."""

    def __init__(self, vocab_size: int = 32, head_dim: int = 8, seed: int = 42) -> None:
        self.vocab_size = vocab_size
        self.head_dim = head_dim
        rng = random.Random(seed)
        scale = 1.0 / math.sqrt(head_dim)
        self.embed = [[rng.gauss(0.0, 0.7) for _ in range(head_dim)] for _ in range(vocab_size)]
        self.w_q = [[rng.gauss(0.0, scale) for _ in range(head_dim)] for _ in range(head_dim)]
        self.w_k = [[rng.gauss(0.0, scale) for _ in range(head_dim)] for _ in range(head_dim)]
        self.w_v = [[rng.gauss(0.0, scale) for _ in range(head_dim)] for _ in range(head_dim)]
        self.w_lm = [[rng.gauss(0.0, scale) for _ in range(vocab_size)] for _ in range(head_dim)]

    @staticmethod
    def _matvec(vec: list[float], mat: list[list[float]]) -> list[float]:
        return [sum(vec[i] * mat[i][j] for i in range(len(vec))) for j in range(len(mat[0]))]

    def token_hidden(self, token_id: int, pos: int) -> list[float]:
        base = self.embed[token_id % self.vocab_size]
        return [base[d] + 0.15 * math.sin((pos + 1) / (1.5**d)) for d in range(self.head_dim)]

    def project_qkv(self, token_id: int, pos: int) -> tuple[list[float], list[float], list[float]]:
        h = self.token_hidden(token_id, pos)
        return self._matvec(h, self.w_q), self._matvec(h, self.w_k), self._matvec(h, self.w_v)

    def lm_head_logits(self, attn_out: list[float], residual: list[float]) -> list[float]:
        return self._matvec([a + r for a, r in zip(attn_out, residual, strict=True)], self.w_lm)


def _scaled_dot_attention(
    q_vec: list[float], k_hist: list[list[float]], v_hist: list[list[float]]
) -> list[float]:
    """Compute exact single-query scaled dot-product attention over a list of K/V vectors."""
    head_dim = len(q_vec)
    inv_sqrt = 1.0 / math.sqrt(head_dim)
    scores = [sum(q_vec[d] * k_vec[d] for d in range(head_dim)) * inv_sqrt for k_vec in k_hist]
    m = max(scores)
    exps = [math.exp(s - m) for s in scores]
    denom = sum(exps)
    probs = [e / denom for e in exps]
    return [sum(probs[t] * v_hist[t][d] for t in range(len(v_hist))) for d in range(head_dim)]


class ModelRunner:
    """Writes new KV states into physical pages, runs paged causal attention, and samples."""

    def __init__(self, model: ToyCausalAttentionModel, block_manager: BlockManager) -> None:
        self.model = model
        self.block_manager = block_manager

    def execute_batch(self, batch: ScheduledBatch) -> list[list[float]]:
        packed_q: list[list[float]] = []
        packed_h: list[list[float]] = []
        for idx, (tok, pos) in enumerate(zip(batch.input_ids, batch.positions, strict=True)):
            q, k, v = self.model.project_qkv(tok, pos)
            packed_q.append(q)
            packed_h.append(self.model.token_hidden(tok, pos))
            phys_bid, offset = batch.slot_mapping[idx]
            blk = self.block_manager.blocks[phys_bid]
            blk.k_slots[offset], blk.v_slots[offset] = k, v

        logits_out: list[list[float]] = []
        bs = self.block_manager.block_size
        for s_idx, seq in enumerate(batch.sequences):
            q_end = batch.cu_seqlens_q[s_idx + 1] - 1
            ctx_len = batch.context_lens[s_idx]
            k_hist = [
                self.block_manager.blocks[seq.block_table[p // bs]].k_slots[p % bs]
                for p in range(ctx_len)
            ]
            v_hist = [
                self.block_manager.blocks[seq.block_table[p // bs]].v_slots[p % bs]
                for p in range(ctx_len)
            ]
            attn = _scaled_dot_attention(packed_q[q_end], k_hist, v_hist)
            logits_out.append(self.model.lm_head_logits(attn, packed_h[q_end]))
        return logits_out

    @staticmethod
    def sample_token(logits: list[float], params: SamplingParams, step_offset: int) -> int:
        if params.temperature <= 0.0:
            return max(range(len(logits)), key=lambda i: logits[i])
        scaled = [v / params.temperature for v in logits]
        m = max(scaled)
        exps = [math.exp(v - m) for v in scaled]
        u = random.Random(params.seed + step_offset * 1009).random() * sum(exps)
        acc = 0.0
        for idx, e in enumerate(exps):
            acc += e
            if u <= acc:
                return idx
        return len(logits) - 1


@dataclass(frozen=True)
class StepTrace:
    """Observability snapshot emitted after every Mini-vLLM iteration."""

    step: int
    active_seq_ids: tuple[int, ...]
    scheduled_tokens: int
    free_blocks_after: int
    preempted_seq_ids: tuple[int, ...]
    finished_seq_ids: tuple[int, ...]


class MiniLLMEngine:
    """Single-process control loop uniting BlockManager, ContinuousScheduler, and ModelRunner."""

    def __init__(self, config: EngineConfig, *, model_seed: int = 42) -> None:
        self.config = config
        self.block_manager = BlockManager(
            config.num_kv_blocks,
            config.block_size,
            config.head_dim,
            enable_prefix_caching=config.enable_prefix_caching,
        )
        self.scheduler = ContinuousScheduler(config, self.block_manager)
        self.model = ToyCausalAttentionModel(config.vocab_size, config.head_dim, seed=model_seed)
        self.runner = ModelRunner(self.model, self.block_manager)
        self.step_count = 0
        self._next_seq_id = 0
        self.groups: dict[str, SequenceGroup] = {}
        self.traces: list[StepTrace] = []

    def add_request(
        self,
        request_id: str,
        prompt_tokens: list[int],
        sampling_params: SamplingParams | None = None,
    ) -> Sequence:
        if not prompt_tokens:
            raise ValueError("prompt_tokens must be non-empty")
        if request_id in self.groups:
            raise ValueError(f"Duplicate request_id: {request_id}")
        seq = Sequence(
            seq_id=self._next_seq_id,
            prompt_tokens=list(prompt_tokens),
            sampling_params=sampling_params or SamplingParams(),
            arrival_step=self.step_count,
        )
        self._next_seq_id += 1
        self.groups[request_id] = SequenceGroup(request_id=request_id, sequences=[seq])
        self.scheduler.add_sequence(seq)
        return seq

    def step(self) -> StepTrace:
        """Run one continuous-batching iteration: schedule -> execute -> sample -> retire."""
        batch = self.scheduler.schedule(self.step_count)
        logits_list = self.runner.execute_batch(batch)
        finished_ids: list[int] = []
        for seq, tok_cnt, logits in zip(
            batch.sequences, batch.scheduled_token_counts, logits_list, strict=True
        ):
            seq.num_computed_tokens += tok_cnt
            self.block_manager.register_full_blocks(seq)
            if seq.num_computed_tokens == seq.total_len:
                nxt = self.runner.sample_token(logits, seq.sampling_params, len(seq.output_tokens))
                seq.output_tokens.append(nxt)
                if nxt == self.config.eos_token_id:
                    seq.status = SequenceStatus.FINISHED_EOS
                elif len(seq.output_tokens) >= seq.sampling_params.max_tokens:
                    seq.status = SequenceStatus.FINISHED_LENGTH
                if seq.is_finished:
                    seq.finish_step = self.step_count
                    self.scheduler.running.remove(seq)
                    self.block_manager.free(seq)
                    finished_ids.append(seq.seq_id)

        trace = StepTrace(
            step=self.step_count,
            active_seq_ids=tuple(s.seq_id for s in batch.sequences),
            scheduled_tokens=len(batch.input_ids),
            free_blocks_after=self.block_manager.num_free_blocks,
            preempted_seq_ids=batch.preempted_seq_ids,
            finished_seq_ids=tuple(finished_ids),
        )
        self.traces.append(trace)
        self.step_count += 1
        return trace

    def run_to_completion(self, max_steps: int = 500) -> list[StepTrace]:
        while self.scheduler.has_unfinished():
            if self.step_count >= max_steps:
                raise RuntimeError("Exceeded max_steps without completing all requests")
            self.step()
        return self.traces


def reference_unpaged_generate(
    model: ToyCausalAttentionModel,
    prompt_tokens: list[int],
    params: SamplingParams,
    eos_token_id: int = 0,
) -> list[int]:
    """Naive unpaged single-request causal generation to verify exact numerical equivalence."""
    tokens, outputs = list(prompt_tokens), []
    for step_offset in range(params.max_tokens):
        k_all, v_all = [], []
        q_last: list[float] = []
        h_last: list[float] = []
        for pos, tok in enumerate(tokens):
            q, k, v = model.project_qkv(tok, pos)
            k_all.append(k)
            v_all.append(v)
            q_last, h_last = q, model.token_hidden(tok, pos)
        attn = _scaled_dot_attention(q_last, k_all, v_all)
        nxt = ModelRunner.sample_token(model.lm_head_logits(attn, h_last), params, step_offset)
        outputs.append(nxt)
        tokens.append(nxt)
        if nxt == eos_token_id:
            break
    return outputs


def run_demo() -> None:
    """Demonstrate early exit, dynamic admission, prefix cache hits, and preemption recovery."""
    cfg = EngineConfig(block_size=4, num_kv_blocks=6, max_num_seqs=3, max_num_batched_tokens=6)
    engine = MiniLLMEngine(cfg, model_seed=42)
    shared_sys = [1, 2, 3, 4, 5, 6, 7, 8]
    s0 = engine.add_request("req-short", shared_sys + [9, 10], SamplingParams(max_tokens=2))
    s1 = engine.add_request("req-long", shared_sys + [11, 12], SamplingParams(max_tokens=6))
    s2 = engine.add_request("req-tight", [15, 16, 17, 18, 19, 20, 21], SamplingParams(max_tokens=4))
    traces = engine.run_to_completion()
    print(
        f"Mini-vLLM finished in {len(traces)} steps | "
        f"prefix_hits={engine.block_manager.prefix_cache_hits} blocks | "
        f"preemptions={engine.scheduler.preemption_count}"
    )
    for seq in (s0, s1, s2):
        ref = reference_unpaged_generate(
            engine.model, seq.prompt_tokens, seq.sampling_params, cfg.eos_token_id
        )
        assert seq.output_tokens == ref, f"Output mismatch on seq {seq.seq_id}"
        print(
            f"  seq={seq.seq_id} finish_step={seq.finish_step} "
            f"cached_prefix={seq.cached_prefix_tokens} outputs={seq.output_tokens}"
        )


if __name__ == "__main__":
    run_demo()
