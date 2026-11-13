"""Two patches for SGLang 0.5.23 serving hybrid (Gated DeltaNet + attention) models, each off unless its environment
flag is set. Unset, SGLang behaves exactly as shipped.

1. Branch slot accounting (SGLANG_BRANCH_SLOT_ACCOUNTING=1), for the static Mamba state pool.
   SGLang caps running requests at pool // (3 + tracking slots): a worst case in which every request locks
   checkpoints of its own. Branches of one problem share their checkpoints, so the cap binds long before the pool
   is full. With the flag on, the cap counts only the slots a request must own (working state + tracking), and
   PrefillAdder admits a request only while real free slots, after evicting unlocked cached checkpoints on demand
   and less a small reserve (SGLANG_BRANCH_SLOT_RESERVE), cover the slots it still has to allocate: a working state
   unless the cached prefix was already copied into one, its tracking slots, and one more when its prefill reaches a
   page-aligned position past the matched prefix (SGLang then stores a new checkpoint).

2. Episode KV retention (SGLANG_EPISODE_KV_TTL=seconds): a finished request's cached prefix (KV and Mamba
   checkpoint) stays locked for TTL seconds, so a multi-turn agent episode running a tool finds its context resident
   on the next turn instead of recomputing it after other episodes' prefills evicted it. Capped at
   SGLANG_EPISODE_KV_MAX_PCT of the KV pool and half the Mamba slots; released oldest first, and whenever fewer than
   SGLANG_EPISODE_KV_MIN_RUNNING requests run and the next request does not fit, so retention may delay admission
   but never starves the GPU; and whenever a state slot cannot be allocated otherwise (a retained prefix pins its
   checkpoint, so eviction alone can find nothing), including the copy of a matched checkpoint into a request's own
   slot (without it, a burst of new requests hitting cached prefixes crashed the scheduler: "Can not alloc mamba
   cache"). Use it with --schedule-policy lpm, so returning episodes are admitted first.
   With SGLANG_EPISODE_KV_HINTS=1 it follows the client's KV hints (custom_params["llmrollout_hints"], written by
   memory.KVHints): one hold per `episode`, dropped as soon as the episode's next request is admitted (that request
   locks the prefix itself); held `tool_wait_s` seconds (at most SGLANG_EPISODE_KV_MAX_TTL) instead of the TTL; none
   after a `final` request; `release` gives the episode's hold back. Under pressure the hold whose episode returns
   last goes first (Belady), instead of the oldest. Once the episode's next request is queued its hold stays until
   that request is admitted (the scheduler queue, not the tool, is most of the wait when the KV pool is full).

Run it with the python of the environment to patch:
  $SGLANG_VENV/bin/python -I apply.py [--revert]      # edits sglang in place; originals kept as *.orig
  python apply.py --root DIR [--revert]               # patch DIR/srt instead (a copy, for a dry run)
"""
import importlib.util, shutil, sys
from pathlib import Path

if "--root" in sys.argv:
    PKG = Path(sys.argv[sys.argv.index("--root") + 1]) / "srt"
else:
    PKG = Path(importlib.util.find_spec("sglang").submodule_search_locations[0]) / "srt"
print("sglang package:", PKG.parent)
EDITS = {
    "environ.py": [(
        "    SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK = EnvBool(False)\n",
        "    SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK = EnvBool(False)\n"
        "    # Branch slot accounting (agentrl patch): cap running requests by the state slots each one must\n"
        "    # own, and admit against real free slots (evicting unlocked checkpoints on demand), so branches\n"
        "    # sharing checkpoints are not charged for them once per branch. RESERVE: slots kept free.\n"
        "    SGLANG_BRANCH_SLOT_ACCOUNTING = EnvBool(False)\n"
        "    SGLANG_BRANCH_SLOT_RESERVE = EnvInt(2)\n"
        "    SGLANG_BRANCH_SLOT_DEBUG = EnvBool(False)\n"
        "    # Episode KV retention (agentrl patch): keep a finished request's cached prefix locked for TTL\n"
        "    # seconds (0 = off), so an agent episode running a tool still finds its context on its next\n"
        "    # turn. MAX_PCT caps the retained share of the KV pool.\n"
        "    SGLANG_EPISODE_KV_TTL = EnvInt(0)\n"
        "    SGLANG_EPISODE_KV_MAX_PCT = EnvInt(50)\n"
        "    # Retained prefixes may delay admission only while at least this many requests run.\n"
        "    SGLANG_EPISODE_KV_MIN_RUNNING = EnvInt(8)\n"
        "    # Read the client's llmrollout_hints (custom_params): per-episode holds, tool wait, final.\n"
        "    SGLANG_EPISODE_KV_HINTS = EnvBool(False)\n"
        "    SGLANG_EPISODE_KV_MAX_TTL = EnvInt(600)\n"
        "    SGLANG_EPISODE_KV_DEBUG = EnvBool(False)\n")],
    "mem_cache/kv_cache_configurator.py": [(
        "    def _calculate_mamba_ratio(self) -> int:\n"
        "        if get_memory().disable_radix_cache:\n"
        "            return 1\n",
        "    def _calculate_mamba_ratio(self) -> int:\n"
        "        if get_memory().disable_radix_cache:\n"
        "            return 1\n"
        "        if envs.SGLANG_BRANCH_SLOT_ACCOUNTING.get():\n"
        "            # Only the slots a running request owns: its working state and initial tracking\n"
        "            # slots. Checkpoints (shared by branches, evictable) are gated in PrefillAdder.\n"
        "            return 1 + get_mamba_tracking_slots(\n"
        "                extra_buffer=get_exec().mamba.enable_mamba_extra_buffer,\n"
        "                overlap=not get_schedule().disable_overlap_schedule,\n"
        "                lazy=get_exec().mamba.enable_mamba_extra_buffer_lazy,\n"
        "            )\n")],
    "mem_cache/common.py": [(
        "def release_kv_cache(req: Req, tree_cache: BasePrefixCache, *, checkpoint: bool):\n",
        "# Episode KV retention (agentrl patch). A finished request's tree lock is kept for\n"
        "# SGLANG_EPISODE_KV_TTL seconds instead of released, so its cached prefix (KV and Mamba\n"
        "# checkpoint) is not evicted while the agent episode runs a tool. Locks are released when they\n"
        "# expire, when they exceed their share of the pool, or when nothing can run.\n"
        "# With SGLANG_EPISODE_KV_HINTS the client's custom_params[\"llmrollout_hints\"] steer it: one hold per\n"
        "# `episode` (its next request, once admitted, holds the prefix itself), held `tool_wait_s` seconds\n"
        "# (at most SGLANG_EPISODE_KV_MAX_TTL), none after a `final` request, and `release` gives the\n"
        "# episode's hold back; under pressure the hold whose episode returns last goes first (Belady).\n"
        "# Once the episode's next request is queued its hold no longer expires: a full queue can keep it\n"
        "# waiting far longer than the tool ran, and it is the next to need the prefix.\n"
        "_EPISODE_LOCKS: list = []  # (due, lock, tokens, episode, deadline), soonest due first\n"
        "\n"
        "\n"
        "def _episode_log(event: str, episode, tokens: int, ttl: float = 0.0) -> None:\n"
        "    from sglang.srt.environ import envs\n"
        "\n"
        "    if envs.SGLANG_EPISODE_KV_DEBUG.get():\n"
        "        import logging\n"
        "\n"
        "        logging.getLogger(__name__).info(\n"
        "            \"[episode-kv] %s episode=%s tokens=%d ttl=%.1f held=%d\",\n"
        "            event, episode, tokens, ttl, len(_EPISODE_LOCKS),\n"
        "        )\n"
        "\n"
        "\n"
        "def _episode_release(tree_cache, i: int, event: str = \"expire\") -> None:\n"
        "    _, lock, tokens, episode, _ = _EPISODE_LOCKS.pop(i)\n"
        "    tree_cache.unlock(lock)\n"
        "    _episode_log(event, episode, tokens)\n"
        "\n"
        "\n"
        "def _episode_hints(req) -> dict:\n"
        "    from sglang.srt.environ import envs\n"
        "\n"
        "    if not envs.SGLANG_EPISODE_KV_HINTS.get():\n"
        "        return {}\n"
        "    params = getattr(req.sampling_params, \"custom_params\", None)\n"
        "    hints = params.get(\"llmrollout_hints\") if isinstance(params, dict) else None\n"
        "    return hints if isinstance(hints, dict) else {}\n"
        "\n"
        "\n"
        "def _episode_drop(tree_cache, episode) -> None:\n"
        "    for i, held in enumerate(_EPISODE_LOCKS):\n"
        "        if held[3] == episode:\n"
        "            _episode_release(tree_cache, i, \"drop\")\n"
        "            return\n"
        "\n"
        "\n"
        "def episode_kv_tick(tree_cache) -> None:\n"
        "    import time\n"
        "\n"
        "    now = time.monotonic()\n"
        "    for i in range(len(_EPISODE_LOCKS) - 1, -1, -1):\n"
        "        if _EPISODE_LOCKS[i][4] <= now:\n"
        "            _episode_release(tree_cache, i)\n"
        "\n"
        "\n"
        "def episode_kv_release_one(tree_cache) -> bool:\n"
        "    from sglang.srt.environ import envs\n"
        "\n"
        "    if not _EPISODE_LOCKS:\n"
        "        return False\n"
        "    # Without hints every hold has the same TTL, so the oldest goes; with them, the latest return.\n"
        "    _episode_release(tree_cache, -1 if envs.SGLANG_EPISODE_KV_HINTS.get() else 0, \"give\")\n"
        "    return True\n"
        "\n"
        "\n"
        "def episode_kv_arrive(req) -> None:\n"
        "    \"\"\"The episode's next request is queued: keep its hold until that request is admitted (at most\n"
        "    SGLANG_EPISODE_KV_MAX_TTL), and give it back last under pressure, since its episode is back.\"\"\"\n"
        "    import time\n"
        "\n"
        "    from sglang.srt.environ import envs\n"
        "\n"
        "    episode = _episode_hints(req).get(\"episode\")\n"
        "    for i, held in enumerate(_EPISODE_LOCKS if episode else []):\n"
        "        if held[3] == episode:\n"
        "            _, lock, tokens, _, _ = _EPISODE_LOCKS.pop(i)\n"
        "            deadline = time.monotonic() + envs.SGLANG_EPISODE_KV_MAX_TTL.get()\n"
        "            _EPISODE_LOCKS.insert(0, (0.0, lock, tokens, episode, deadline))\n"
        "            _episode_log(\"back\", episode, tokens)\n"
        "            return\n"
        "\n"
        "\n"
        "def episode_kv_resume(req, tree_cache) -> None:\n"
        "    \"\"\"The episode's next request is admitted and locks its prefix itself: drop the episode's hold.\"\"\"\n"
        "    episode = _episode_hints(req).get(\"episode\")\n"
        "    if episode:\n"
        "        _episode_drop(tree_cache, episode)\n"
        "\n"
        "\n"
        "def _episode_kv_hold(req: Req, tree_cache: BasePrefixCache, tokens: int) -> bool:\n"
        "    import bisect\n"
        "    import time\n"
        "\n"
        "    from sglang.srt.environ import envs\n"
        "\n"
        "    ttl = envs.SGLANG_EPISODE_KV_TTL.get()\n"
        "    if ttl <= 0 or req.lock is None:\n"
        "        return False\n"
        "    hints = _episode_hints(req)\n"
        "    episode = hints.get(\"episode\") or None\n"
        "    if episode:\n"
        "        _episode_drop(tree_cache, episode)\n"
        "    if hints.get(\"final\") or hints.get(\"release\"):\n"
        "        return False\n"
        "    wait = hints.get(\"tool_wait_s\")\n"
        "    if isinstance(wait, (int, float)) and not isinstance(wait, bool) and wait > 0:\n"
        "        ttl = min(float(wait), envs.SGLANG_EPISODE_KV_MAX_TTL.get())\n"
        "    max_tokens = (\n"
        "        envs.SGLANG_EPISODE_KV_MAX_PCT.get()\n"
        "        * tree_cache.token_to_kv_pool_allocator.size\n"
        "        // 100\n"
        "    )\n"
        "    # Each retained prefix also pins one Mamba checkpoint: leave half the slots to running reqs.\n"
        "    mamba_pool = getattr(tree_cache.req_to_token_pool, \"mamba_pool\", None)\n"
        "    max_locks = mamba_pool.size // 2 if mamba_pool is not None else 1 << 30\n"
        "    expiry = time.monotonic() + ttl\n"
        "    i = bisect.bisect_right([held[0] for held in _EPISODE_LOCKS], expiry)\n"
        "    _EPISODE_LOCKS.insert(i, (expiry, req.lock, tokens, episode, expiry))\n"
        "    _episode_log(\"hold\", episode, tokens, ttl)\n"
        "    while _EPISODE_LOCKS and (\n"
        "        sum(held[2] for held in _EPISODE_LOCKS) > max_tokens\n"
        "        or len(_EPISODE_LOCKS) > max_locks\n"
        "    ):\n"
        "        episode_kv_release_one(tree_cache)\n"
        "    return True\n"
        "\n"
        "\n"
        "def release_kv_cache(req: Req, tree_cache: BasePrefixCache, *, checkpoint: bool):\n"), (
        "    tree_cache.unlock(req.lock)\n"
        "    req.lock = None\n"
        "    _release_overallocated_kv_indices(\n",
        "    if not (checkpoint and _episode_kv_hold(req, tree_cache, owned_kv_len)):\n"
        "        tree_cache.unlock(req.lock)\n"
        "    req.lock = None\n"
        "    _release_overallocated_kv_indices(\n")],
    "mem_cache/unified_cache/components/mamba.py": [(
        "                self.cache.evict_for_alloc(EvictParams(num_tokens=0, mamba_num=1))\n"
        "                dst_index = self.cache.req_to_token_pool.mamba_allocator.alloc(1)\n"
        "                self.cache.dec_lock_ref(\n",
        "                self.cache.evict_for_alloc(EvictParams(num_tokens=0, mamba_num=1))\n"
        "                dst_index = self.cache.req_to_token_pool.mamba_allocator.alloc(1)\n"
        "                # Episode KV retention (agentrl patch): the copy-on-write of a matched checkpoint\n"
        "                # needs a slot too; give back retained prefixes, oldest first, before failing.\n"
        "                from sglang.srt.mem_cache.common import episode_kv_release_one\n"
        "\n"
        "                while dst_index is None and episode_kv_release_one(self.cache):\n"
        "                    self.cache.evict_for_alloc(EvictParams(num_tokens=0, mamba_num=1))\n"
        "                    dst_index = self.cache.req_to_token_pool.mamba_allocator.alloc(1)\n"
        "                self.cache.dec_lock_ref(\n"), (
        "            self.cache.evict_for_alloc(EvictParams(num_tokens=0, mamba_num=1))\n"
        "            slot = self.cache.req_to_token_pool.mamba_allocator.alloc(1)\n"
        "            assert slot is not None, \"Can not alloc mamba cache\"\n"
        "        return slot\n",
        "            self.cache.evict_for_alloc(EvictParams(num_tokens=0, mamba_num=1))\n"
        "            slot = self.cache.req_to_token_pool.mamba_allocator.alloc(1)\n"
        "            # Episode KV retention (agentrl patch): retained prefixes pin their checkpoints, so eviction can\n"
        "            # find nothing; give them back, oldest first, before failing.\n"
        "            from sglang.srt.mem_cache.common import episode_kv_release_one\n"
        "\n"
        "            while slot is None and episode_kv_release_one(self.cache):\n"
        "                self.cache.evict_for_alloc(EvictParams(num_tokens=0, mamba_num=1))\n"
        "                slot = self.cache.req_to_token_pool.mamba_allocator.alloc(1)\n"
        "            assert slot is not None, \"Can not alloc mamba cache\"\n"
        "        return slot\n")],
    "mem_cache/allocation.py": [(
        "    if available < needed and supports_mamba:\n"
        "        tree_cache.evict_for_alloc(\n"
        "            EvictParams(num_tokens=0, mamba_num=needed - available)\n"
        "        )\n"
        "    return allocator.schedulable_available_size() >= needed\n",
        "    if available < needed and supports_mamba:\n"
        "        tree_cache.evict_for_alloc(\n"
        "            EvictParams(num_tokens=0, mamba_num=needed - available)\n"
        "        )\n"
        "        # Episode KV retention (agentrl patch): give back retained prefixes, oldest first, while short.\n"
        "        from sglang.srt.mem_cache.common import episode_kv_release_one\n"
        "\n"
        "        while allocator.schedulable_available_size() < needed and episode_kv_release_one(tree_cache):\n"
        "            tree_cache.evict_for_alloc(\n"
        "                EvictParams(num_tokens=0, mamba_num=needed - allocator.schedulable_available_size())\n"
        "            )\n"
        "    return allocator.schedulable_available_size() >= needed\n")],
    "managers/scheduler.py": [(
        "            self._prefetch_kvcache(req)\n"
        "            self.waiting_queue.append(req)\n"
        "            req.time_stats.set_wait_queue_entry_time()\n",
        "            self._prefetch_kvcache(req)\n"
        "            self.waiting_queue.append(req)\n"
        "            # Episode KV retention (agentrl patch): the episode is back, keep its prefix until admission.\n"
        "            from sglang.srt.mem_cache.common import episode_kv_arrive\n"
        "\n"
        "            episode_kv_arrive(req)\n"
        "            req.time_stats.set_wait_queue_entry_time()\n")],
    "managers/schedule_policy.py": [(
        "from sglang.srt.mem_cache.common import match_kv_cache, touch_waiting_prefix\n",
        "from sglang.srt.mem_cache.common import (\n"
        "    episode_kv_release_one,\n"
        "    episode_kv_resume,\n"
        "    episode_kv_tick,\n"
        "    match_kv_cache,\n"
        "    touch_waiting_prefix,\n"
        ")\n"), (
        "        self.tree_cache = tree_cache\n"
        "        self.token_to_kv_pool_allocator = token_to_kv_pool_allocator\n"
        "        self.running_batch = running_batch\n",
        "        self.tree_cache = tree_cache\n"
        "        self.token_to_kv_pool_allocator = token_to_kv_pool_allocator\n"
        "        self.running_batch = running_batch\n"
        "        # Episode KV retention: drop expired retained prefixes before the budget reads\n"
        "        # evictable sizes; note whether the GPU is underfilled, for the release rule below.\n"
        "        episode_kv_tick(tree_cache)\n"
        "        self.episode_kv_idle = (\n"
        "            0 if running_batch is None else len(running_batch.reqs)\n"
        "        ) < envs.SGLANG_EPISODE_KV_MIN_RUNNING.get()\n"), (
        "        if no_token:\n"
        "            return AddReqResult.NO_TOKEN\n",
        "        if no_token:\n"
        "            # Too few requests run and the head request does not fit: give back the oldest\n"
        "            # retained prefix (next round), so retention never starves the GPU or deadlocks.\n"
        "            if self.episode_kv_idle and not self.can_run_list:\n"
        "                episode_kv_release_one(self.tree_cache)\n"
        "            return AddReqResult.NO_TOKEN\n"), (
        "        req.lock = self.tree_cache.lock(req.last_node)\n"
        "        self.can_run_list.append(req)\n",
        "        req.lock = self.tree_cache.lock(req.last_node)\n"
        "        # Episode KV retention: this request now holds its episode's prefix itself.\n"
        "        episode_kv_resume(req, self.tree_cache)\n"
        "        self.can_run_list.append(req)\n"), (
        "from sglang.srt.mem_cache.base_prefix_cache import (\n"
        "    BasePrefixCache,\n",
        "from sglang.srt.mem_cache.base_prefix_cache import (\n"
        "    BasePrefixCache,\n"
        "    EvictParams,\n"), (
        "            if self.is_hybrid_ssm_cache:\n"
        "                self.rem_mamba_slots += self.tree_cache.mamba_evictable_size()\n",
        "            if self.is_hybrid_ssm_cache:\n"
        "                self.rem_mamba_slots += self.tree_cache.mamba_evictable_size()\n"
        "        # Branch slot accounting on a static Mamba pool: admit against real free state slots\n"
        "        # (see add_one_req) instead of a fixed number of slots per request.\n"
        "        self.branch_mamba_pool = None\n"
        "        if (\n"
        "            envs.SGLANG_BRANCH_SLOT_ACCOUNTING.get()\n"
        "            and self.rem_mamba_slots is None\n"
        "            and self.is_hybrid_ssm_cache\n"
        "        ):\n"
        "            self.branch_mamba_pool = self.tree_cache.req_to_token_pool\n"
        "            self.branch_mamba_charged = 0  # admitted this round, not yet allocated\n"
        "            self.branch_mamba_reserve = envs.SGLANG_BRANCH_SLOT_RESERVE.get()\n"
        "            self.branch_mamba_debug = envs.SGLANG_BRANCH_SLOT_DEBUG.get()\n"), (
        "        request_slot_reserve = self._request_slot_reserve_for_req(req)\n"
        "        total_tokens += request_slot_reserve\n",
        "        if self.branch_mamba_pool is not None:\n"
        "            # Slots this request still has to allocate: a working state unless match_prefix\n"
        "            # already copied the cached checkpoint into one, its initial tracking slots, and\n"
        "            # one more when prefill reaches a page-aligned position past the matched prefix:\n"
        "            # caching it donates the tracking slot to the tree and allocates a new one. Branches\n"
        "            # of a cached prompt add less than a page, so they share the parent's checkpoint.\n"
        "            pool = self.branch_mamba_pool\n"
        "            page = max(self.page_size, 1)\n"
        "            new_ckpt = (\n"
        "                len(req.full_untruncated_fill_ids) // page * page > req.prefix_len\n"
        "            )\n"
        "            need = (\n"
        "                int(not req.kv.holds_mamba)\n"
        "                + (\n"
        "                    pool.mamba_initial_tracking_slots\n"
        "                    if req.kv.mamba_ping_pong_track_buffer is None\n"
        "                    else 0\n"
        "                )\n"
        "                + int(new_ckpt)\n"
        "            )\n"
        "            free = lambda: (\n"
        "                pool.mamba_allocator.available_size()\n"
        "                - self.branch_mamba_reserve\n"
        "                - self.branch_mamba_charged\n"
        "            )\n"
        "            if need > free():\n"
        "                # mamba_evictable_size() overstates what eviction returns, so evict now and\n"
        "                # count only slots that are really free. Pin this request's matched node\n"
        "                # first, or the eviction can remove it before it is locked below.\n"
        "                with self._lock_node(req.last_node):\n"
        "                    self.tree_cache.evict_for_alloc(\n"
        "                        EvictParams(num_tokens=0, mamba_num=need - free())\n"
        "                    )\n"
        "            if self.branch_mamba_debug:\n"
        "                logger.info(\n"
        "                    \"[branch-slots] req %s need=%d free=%d charged=%d prefix=%d\",\n"
        "                    req.rid[:8], need, free(), self.branch_mamba_charged, req.prefix_len,\n"
        "                )\n"
        "            if need > free():\n"
        "                return AddReqResult.NO_TOKEN\n"
        "            self.branch_mamba_charged += need\n"
        "        request_slot_reserve = self._request_slot_reserve_for_req(req)\n"
        "        total_tokens += request_slot_reserve\n"), (
        "        # The temporary pin excludes this prefix from the evictable budget.\n"
        "        # Selection itself neither allocates slots nor materializes host hits.\n"
        "        with self._lock_node(req.last_node):\n",
        "        if self.branch_mamba_pool is not None:\n"
        "            try:  # the lock path is what raises for a removed node (node_by_id is not in the Rust core)\n"
        "                self.tree_cache.unlock(self.tree_cache.lock(req.last_node))\n"
        "            except KeyError:\n"
        "                # An eviction earlier this round (branch accounting) removed the node this\n"
        "                # request matched (LPM matches the whole queue first); it is matched again\n"
        "                # next round.\n"
        "                return AddReqResult.NO_TOKEN\n"
        "        # The temporary pin excludes this prefix from the evictable budget.\n"
        "        # Selection itself neither allocates slots nor materializes host hits.\n"
        "        with self._lock_node(req.last_node):\n")],
}

if "--revert" in sys.argv:
    for rel in EDITS:
        f = PKG / rel; orig = f.with_name(f.name + ".orig")
        if orig.exists():
            shutil.copy2(orig, f); print("reverted", rel)
    sys.exit()

# Build every patched file from its original first, so a missing anchor leaves the package untouched.
patched = {}
for rel, edits in EDITS.items():
    f = PKG / rel; orig = f.with_name(f.name + ".orig")
    src = (orig if orig.exists() else f).read_text()
    for old, new in edits:
        assert src.count(old) == 1, f"{rel}: anchor found {src.count(old)} times: {old[:60]!r}"
        src = src.replace(old, new)
    patched[rel] = src
for rel, src in patched.items():
    f = PKG / rel; orig = f.with_name(f.name + ".orig")
    if not orig.exists():
        shutil.copy2(f, orig)
    f.write_text(src); print("patched", rel)
