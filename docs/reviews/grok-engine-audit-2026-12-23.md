<!--
Copyright (c) 2026 Hunter L. Allen

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# Engine audit, 23 December 2026

This pass ran on the Windows host in `D:\Projects\sparkflash`. The four Sparks stayed on their live batch. No SSH, no Door job, and no `agy`.

`main` is `8cb9873`. That commit guards the FP4 KV quantizers and the SM121 mega-mHC kernel against a non-finite activation, and it adds prefix reuse on the host path (decision D66).

## Phase 1

`pr-07-effort-table` and `pr-08-lane-metrics` both contain `8cb9873`, brought in with a merge commit. Both tips are pushed. Neither branch was merged into `main`.

| Branch | Tip | What landed |
| --- | --- | --- |
| `pr-07-effort-table` | `67635d6` | Merge of `8cb9873`, decision D69, and the five host fixes below. |
| `pr-08-lane-metrics` | `c5e641e` | Merge of `8cb9873` and the same five host fixes. `lane_account` stays in `D:\Projects\sparkflash\crates\sparkflash-deepseek-forward`. |

The five host fixes are already on this branch as well:

- `D:\Projects\sparkflash\crates\sparkflash-weights\src\positioned.rs` reads rank files with `seek_read` on Windows (`5eb1dfe`).
- `D:\Projects\sparkflash\crates\sparkflash-api\src\device_chain.rs` rejects a payload path that leaves the envelope, including a Windows rooted join (`5a3d734`, `b45e752`).
- `D:\Projects\sparkflash\.gitattributes` keeps the golden prompts in LF (`ffef94b`).
- `D:\Projects\sparkflash\scripts\numerics.py` recognises a profile path that uses backslashes (`812c13d`).

D69 stays on `pr-07-effort-table` only. This branch does not carry it.

## Phase 2

Branch `feat/host-and-numerics-hardening` starts at `8cb9873` plus those five host fixes. Each defect below was reproduced with a failing test, then fixed. Removing the fix makes that test fail again for the same reason.

### A refused prompt-logprob request dropped the held prefix

`HostDriver::run_request` in `D:\Projects\sparkflash\crates\sparkflash-serve\src\host.rs` took the worker's held session and then returned an error when the request asked for prompt logprobs. The request never forwarded a token. The next turn on that worker started from an empty session.

`D:\Projects\sparkflash\crates\sparkflash-serve\tests\prefix_cache.rs` test `a_refused_prompt_logprob_request_keeps_the_held_prefix` failed first with cached tokens `0` against the held length `7`. The check now runs before `held.take()`. The same test, and the two prefix tests that were already there, pass.

A failure after `prefill` or `decode` still drops the session. Those calls have already moved the sequence.

### Paged KV shared a block that was not a leading prefix

`PagedKvCache::append` in `D:\Projects\sparkflash\crates\sparkflash-kv\src\paged.rs` keyed a complete 64-token block by the token ids alone. `ContinuousBatcher` treats `AppendReport.shared * 64` as a leading prefix and starts prefill there.

Two lib tests failed before the key change:

- Sequence A holds 64 ones then 64 twos and is freed. Sequence B holds 64 nines then 64 twos. `shared` was `1`. B's second block pointed at A's page, whose KV was filled under the ones. The test is `a_later_block_match_must_not_count_as_a_leading_prefix`.
- One sequence of 128 copies of token 1 reported `shared == 1` and named one page twice. `check_invariants` rejects that table. The test is `a_repeated_block_must_not_alias_one_page_inside_one_sequence`.

The cache key is now `prefix_block_key(parent, tokens)`. The parent of the first block is `0`. Each later block mixes the previous block's key. `fork` looks up that same chain. A real two-block prefix still shares both pages (`a_full_prefix_still_shares_every_leading_block`). The existing paged integration tests, including fork and the single-block share, still pass.

`block_hash` itself is unchanged. The radix tree uses it as an edge key under a parent node, and `match_prefix` still compares the stored token ids.

### The mega-mHC reference encoded an infinity as a finite code

`D:\Projects\sparkflash\kernels\mega_mhc_sm121.cu` writes FP8 `0x7F` across a 1280-element tile when any normed activation in the tile is non-finite, and it leaves those values out of the scale. `mega_mhc_layer_inner` in `D:\Projects\sparkflash\crates\sparkflash-kernels\src\mega_mhc_ref.rs` still encoded element by element. An infinity became code `0x7E` and scale code 254 when it won `amax`.

`a_non_finite_activation_poisons_its_tile_and_leaves_the_next_tile` failed first with `got 7e`. The oracle now walks tiles of `MHC_TILE_ELEMS` (1280). A non-finite value poisons every code in that tile and is ignored by `amax`. The next tile keeps its own codes. The hand-computed finite golden (`golden_zero_predictor_is_hand_computable`) still passes. All 23 tests in `mega_mhc_ref` pass.

The infinite value is planted in one RMS weight, not in the stream. An infinite stream collapses the sum of squares and would change every later scale for a different reason.

### A split `<think>` tag disagreed with the one-shot parse

`QwenStreamParser::feed` in `D:\Projects\sparkflash\crates\sparkflash-api\src\qwen.rs` stripped a leading `<think>` only from the buffer that also contained `</think>`. `feed("<think>\nhello")` then `feed("</think>\n\nanswer")` emitted reasoning `<think>\nhello`. `parse_completion` of the same string emits reasoning `hello`.

The test `a_think_open_tag_split_from_its_close_matches_the_one_shot_parse` failed with that pair, including a split inside the open tag (`<thi` then `nk>\nhello...`). The parser now holds a proper prefix of `<think>` and strips the tag before it looks for the close.

A later review found two holes that test did not hit.

The template newline was removed only when it shared a buffer with the completed `<think>` tag. `feed("<think>")` then `feed("\nhello</think>\n\nanswer")` left reasoning `\nhello`. The one-shot parse is `hello`. An unclosed block had the same extra newline. `drop_echo_newline` records that the tag was removed with nothing after it. The next non-empty delta drops one leading newline. A second newline stays, which matches the one-shot parse of `<think>\n\nhello`. The test is `a_newline_that_arrives_after_the_think_open_tag_is_not_reasoning`. It failed first with left `\nhello` and right `hello`.

An engine error returned without `finish()`. A held proper prefix of `<think>`, such as `<thi`, was dropped. Before the open-tag hold, that prefix was emitted as reasoning because it is not a prefix of `</think>`. `generate` now calls `finish()` and yields those events before the error. The test is `an_engine_error_flushes_a_held_think_prefix`. It failed first with only the error event. The same path flushes a held suffix of `</think>` (`hello</thin`) before the error. A normal end of stream still calls `finish()` once. An error does not also emit `Finished`.

Removing both of those fixes makes the two new tests fail again with the same messages.

A later `<think>` was stripped again when it sat at the start of the buffer that also held `</think>`. The one-shot parse of `<think><think>\nhello</think>\n\nanswer` therefore returned reasoning `hello`, while `feed("<think><think>\nhello")` then `feed("</think>\n\nanswer")` returned `<think>\nhello`. The same second strip deleted an inner tag that began a later chunk: `feed("<think>\nsee ")` then `feed("<think> tag</think>\n\nanswer")` returned `see  tag`, and the one-shot parse kept `see <think> tag`. The echo is removed once, when the open tag completes. A later `<think>` is the model's text. `a_second_think_tag_stays_in_reasoning_at_every_split` failed first with left `hello` and right `<think>\nhello`. Putting the second strip back makes that test fail the same way. Every character split of those strings matches `parse_completion`.

The `qwen::` module is 13 tests, all passing.

### Windows positioned reads

`sparkflash-kv` and `sparkflash-kernels` called `FileExt::read_exact_at` and `O_DIRECT`. Those are Unix-only, so the lib tests did not compile on this host. `D:\Projects\sparkflash\crates\sparkflash-kv\src\tier.rs` and `D:\Projects\sparkflash\crates\sparkflash-kernels\src\cuda_driver.rs` now use `pread` on Unix and `seek_read` / `seek_write` on Windows. `seek_read` goes to `NtReadFile` with an explicit offset, so the call does not share the file cursor. `probe_direct_alignment` returns `None` on Windows, and the file tier opens buffered. `mmap.advise` is Unix-only. The sequential hint has no Windows counterpart on this mapping.

`a_buffered_file_tier_reads_the_page_back_at_its_offset` writes two pages and reads them back out of order. It passes.

## Checked, and left as they are

`quantize_main_kv`, `quantize_indexer_k`, and `quantize_swa_slot` already return `KvError::NonFiniteActivation`. Their tests pass.

`round_trip_rows` in `D:\Projects\sparkflash\crates\sparkflash-model-deepseek-v41\src\forward\attention.rs` and `quantize_activation_fp8_tiles` in `D:\Projects\sparkflash\crates\sparkflash-weights\src\quant.rs` follow the reference quantizer. A NaN encodes as E4M3 `0x7F`. `f32::max` ignores a NaN, so an all-NaN activation tile stores scale 0. That is the reference rule. It is a different rule from the KV page reject. This pass does not collapse the two.

Device kernels that still accept a non-finite activation were not edited. This host has no `nvcc`, so a CUDA change could not be executed. The files named by the numerics pass are `D:\Projects\sparkflash\kernels\pool_group_sm121.cu` (indexer FP4 scale), `D:\Projects\sparkflash\kernels\opt_misc_sm121.cu`, `D:\Projects\sparkflash\kernels\compressed_append_sm121.cu`, `D:\Projects\sparkflash\kernels\glm_prefill_sm121.cu` (`glm_q8_codes`), and `D:\Projects\sparkflash\kernels\qwen4_exp_sm121.cu`. The mega-mHC device kernel already poisons. The hole was the Rust oracle.

Rank-file loads for TP=1, TP=2, and TP=4 already refuse a mismatched world, a missing rank, and a short shard. No position or byte offset at `1_048_576` tokens was found that wraps to a small index. `StoreGeometry::for_max_seq_len` uses checked `u64` arithmetic.

`ContinuousBatcher::cancel` on `RequestPhase::Swapped` removes the request from the swapped queue and marks it finished. It does not call `finish`, so `kv.free_sequence` never runs. `preempt` has already returned the pages and left a `Preempted` handle. The handle stays. The pages do not. `sparkflash-scheduler` does not compile on this host: it depends on `sparkflash-engram`, which uses `O_DIRECT` and `io_uring`. No scheduler edit was made without a test that can run here. A waiting cancel never allocated KV. A running cancel calls `finish`.

Radix eviction removes an unpinned leaf and compares stored token ids on a hit. SSE writes one `data: {json}\n\n` frame and ends with `data: [DONE]\n\n`. Those paths were read and left in place.

`D:\Projects\sparkflash\reference\inference\examples\example.txt` and `example_harmony.json` are absent on `main`. The two encoding tests that open them fail for that reason. The files were not invented.

`D:\Projects\sparkflash\numerics` is JSON, TOML, and `D:\Projects\sparkflash\scripts\numerics.py`. It is not a pytest tree.

## Commands that ran on this host

```
cargo test -p sparkflash-serve --test prefix_cache -- --test-threads=6
cargo test -p sparkflash-kv --lib --test paged -- --test-threads=6
cargo test -p sparkflash-kernels --lib -- --test-threads=6 mega_mhc_ref::
cargo test -p sparkflash-api --lib -- --test-threads=6 qwen::
cargo clippy -p sparkflash-api -p sparkflash-serve -p sparkflash-kv -p sparkflash-kernels --lib --tests -- -D warnings
```

Prefix cache: 3 passed. KV lib: 54 passed. Paged integration: 16 passed. `mega_mhc_ref`: 23 passed. Qwen: 13 passed. Clippy finished with no warnings. The linker note `LNK4098 LIBCMT` on the `sparkflash-api` and `sparkflash-kernels` test binaries is the existing Windows link line.

`sparkflash-deepseek-forward` and `sparkflash-scheduler` were not tested here. They do not compile on Windows.

## Review

Two reviewers read the diff and did not edit source. The held-session change, the paged prefix chain, the Windows positioned reads, the Unix `O_DIRECT` path, and the mega-mHC tile poison held. The Qwen claim did not. A newline after a finished `<think>` tag stayed in the reasoning channel, and an engine error dropped a held prefix of that tag.

A second pair then read only the Qwen change. The newline split, the error flush, a single leading tag at every character boundary, and a finished tool call held. Two cases did not. A second `<think>` disagreed with the one-shot parse when `</think>` arrived in a later chunk, and an inner `<think>` that began the chunk carrying `</think>` was deleted. Both come from stripping `<think>` again at the close marker. That strip is gone. The echo is removed once, when the open tag completes. The new test fails again if the strip is put back. A follow-up read of `D:\Projects\sparkflash\crates\sparkflash-api\src\qwen.rs` accepted the newline split, the error flush, and the single echo strip, including every character split of the four strings above.
