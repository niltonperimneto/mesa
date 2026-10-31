# KosmicKrisp review series — 2026-10-30

The review target is the fork `niltonperimneto/mesa`. Upstream Mesa is a
read-only source: do not open upstream MRs or post upstream comments.

The original `integration/kk-upstream-20261030` is preserved at
`caec637ebd8`. The series is rebuilt on fork main
`18b8ad0b923a1af555deff8899a8d7976c2fe184` as 32 single-commit review branches.
The first draft targets `main`; every later draft targets its predecessor.
No historical merge commit or cumulative baseline is submitted as an MR.

## Review order

Each row is one branch under `review/kk-`. The machine-readable manifest is
[review-series.json](review-series.json); it records the full branch names,
source commits, source MR references and draft descriptions. Source hashes
refer to the preserved local integration history, not moving upstream heads.

| Step | Branch suffix | Change |
| --- | --- | --- |
| 01 | `01-macos-memory` | Report available macOS memory in host kernel pages |
| 02 | `02-queue-barrier` | Keep the finish barrier alive until all workers return |
| 03 | `03-wine-compatibility` | Handle Wine and CrossOver device and memory imports |
| 04 | `04-geometry-side-effects` | Keep geometry shader side effects in the compute pass |
| 05 | `05-shader-io` | Support separate shader I/O and dynamic sample masks |
| 06 | `06-metal-interfaces` | Expose Metal pipeline specialization and archive interfaces |
| 07 | `07-dynamic-vertex-input` | Support dynamic vertex input state |
| 08 | `08-shader-recipes` | Preserve reusable shader recipes and interfaces |
| 09 | `09-metal-archive-cache` | Add the Metal pipeline archive cache module |
| 10 | `10-pipeline-variant-cache` | Add a tested pipeline variant cache |
| 11 | `11-pipeline-libraries` | Link graphics pipeline libraries from reusable shader parts |
| 12 | `12-shader-objects` | Bind and specialize shader objects |
| 13 | `13-polygon-point` | Emulate polygon point mode and depth bias |
| 14 | `14-variant-recovery` | Recover failed variants without blocking cache lookups |
| 15 | `15-archive-recapture` | Bound concurrent Metal archive recapture |
| 16 | `16-texture-helpers` | Link reusable texture helpers |
| 17 | `17-vertex-fetch-helpers` | Fetch dynamic vertex inputs through linked MSL helpers |
| 18 | `18-nonfinite-constants` | Limit NaN and Inf workarounds to constant operands |
| 19 | `19-xfb-buffer-capacity` | Count XFB buffer capacity with 64-bit arithmetic |
| 20 | `20-transform-feedback` | Isolate transform feedback behind a research mode |
| 21 | `21-cache-observability` | Trace and prewarm recurring pipeline variants |
| 22 | `22-linear-attachments` | Render and read linear color attachments |
| 23 | `23-input-subresources` | Respect base mip and array offsets in input attachments |
| 24 | `24-wsi-blit-queue` | Separate WSI blits from application submissions |
| 25 | `25-metal-capture` | Support capture markers and preserve debug labels |
| 26 | `26-native-sampler-bias` | Gate native sampler LOD bias on supported devices |
| 27 | `27-native-view-lod` | Gate native image-view minimum LOD |
| 28 | `28-native-rgb-buffers` | Gate additional RGB texel-buffer formats |
| 29 | `29-lazy-point-variants` | Compile polygon point variants only when requested |
| 30 | `30-barycentric-research` | Integrate isolated barycentric shader research |
| 31 | `31-macos-ci` | Build KosmicKrisp on macOS and run the shared QA workflow |
| 32 | `32-review-publication` | Record the review series and provide fork-only draft publication |

## Reconstruction decisions

The original geometry series is already present on main and is omitted.
The vertex-helper commits `430b341d458` and `795fd4b991f` have identical
patch IDs and are represented once. The archive corrections `6b7a6ce8022`
and `04bac7f50f5` have the same title but different patches; both corrections
are retained through the helper integration and cache hardening steps.
Formatting-only commits are folded into their owning feature.

Cache modules and reusable shader recipes precede compiler integration.
Graphics pipeline libraries and shader objects have separate review steps.
The cache prerequisite temporarily retains the legacy compiler metadata;
its serialization-size assertion is restored after the final layout arrives.
Later cache recovery, helper linking, telemetry and lazy point variants keep
their dependency order. The final cache sources and regression fixtures
retain the integration's recovery and archive-conflict corrections.

The reconstructed code matches the preserved integration apart from the
following intentional differences and whitespace/comment changes:

- Protected driver directories remain byte-identical to fork main. In
  particular, the original Asahi call-site edits are omitted. The existing
  five-argument `poly_nir_lower_gs` entry point remains a wrapper with the old
  behavior; KK uses `poly_nir_lower_gs_with_side_effects` explicitly.
- Shader binary versions advance through 15, 16, 17, 18 and 19 at incompatible
  layout/recipe changes, rejecting both older checkpoint and integration
  binaries. The final version is 19 rather than the reference's 14.
- An early declaration of `kk_cmd_prewarm_pipeline` keeps the cache
  prerequisite compilable before driver integration.

All review commits carry `Generated-by: LLM`. The original branch and its
existing commit messages are retained. Historical commits are mapped below;
merge commits are represented by their constituent feature commits.

## Validation

The [validation report](review-validation.json) records per-prefix C source
checks and cumulative CPU results. All 30 code prefixes passed: 144 changed-C
syntax checks in total. Each branch has one commit on its predecessor,
no protected-directory changes, an AI trailer and a clean whitespace check.
Changed Meson files were parsed. CI workflow YAML was parsed separately.

On Linux x86-64, standalone executables passed for shader recipe round trips,
per-vertex NIR lowering, format gates, wide XFB capacity boundaries and the
Metal-cache fixture. The trace/comparison Python suite passed all 22 tests.
These CPU runs apply to the cumulative code, not to every intermediate prefix.
The VBO test lacks full MSL compiler linkage in this harness; specialization
and PSO-cache fixtures lack Metal/disk-cache linkage. They remain pending.
The shared poly/polygon-point executable also remains pending generated
libpoly/CLC dependencies. No pending test is counted as passing.

Validation used a temporary isolated source mirror with real Mesa NIR and
utility libraries, registry-generated Vulkan headers and syntax-only
precompiled-kernel stand-ins derived from OpenCL signatures. The mirror
forced NIR generation without selecting a GPU driver. This does not check
Objective-C SDK compatibility, OpenCL compilation, the generated kernel ABI,
a linked driver, or GPU execution. Hosted macOS CI has not run for this series.

## Merge gates

Keep all MRs draft until the applicable native results are attached. Record
exact commit, hardware, OS and SDK for each run. A skipped test is not a pass.

1. Build the real driver on macOS with the CI configuration and run its suite:

   ```sh
   meson setup build-kk -Dbuildtype=release -Dplatforms=macos \
     -Dvulkan-drivers=kosmickrisp -Dgallium-drivers= -Dopengl=false \
     -Dzstd=disabled -Dbuild-tests=true
   ninja -C build-kk
   meson test -C build-kk --suite kosmickrisp --print-errorlogs
   ```

2. Validate default GPL and shader-object paths: fast/LTO links, rebinding,
   dynamic vertex input and topology, GS/tessellation, polygon point/depth
   bias, cache reload, concurrent compilation, recovery and shutdown. Compare
   CTS and Wine/CrossOver/DXVK startup and rendering against the original fork.
3. Run linear attachment readback with mip/layer offsets independently and
   together; large XFB buffers; WSI resize, multiple swapchains, application
   concurrency, queue initialization failure, idle and destruction under Metal
   validation. Attach paired performance measurements before claiming gains.
4. Exercise capture markers, nested labels across encoders, timestamp WAIT
   and multiview in normal/capture modes. Normal timestamps keep counter heaps.
5. On supported devices/SDKs, test native/emulated LOD equivalence, precompiled
   bias, fractional minimum LOD and read-only RGB buffers. Storage/attachment
   views remain unclamped; RGB formats remain unavailable as images.
6. Validate XFB and barycentric research separately: indirect/indexed/count
   draws, restart, adjacency, sample/centroid/offset interpolation and heap
   mode. Neither research mode supports GPL/shader objects yet.

Native options remain off by default and require their experimental flag plus
GPU, runtime and SDK gates. XFB and barycentric research also remain off by
default and disable GPL/shader objects when selected. Do not remove these
restrictions or change downstream release pins based on portable checks.

Before integrating research with separate compilation, retain final
pre-rasterization NIR/output metadata, specialize capture and per-vertex
interfaces at link time, include them in variant keys/serialization, and
validate all pipeline/shader-object combinations. The historical GPL/XFB
compilation stall remains unresolved.

## Publication and landing

`python3 bin/ci/publish_kk_integration.py` previews every title, description
and target without network requests. `--publish` checks the fork project,
remote URLs, unchanged main, chain, trailers and protected paths before
pushing review branches atomically and creating fork-only draft MRs.
It accepts `GITLAB_TOKEN` or the configured noninteractive Git credential
helper. Credentials are not placed in remote URLs or publication output.
Existing matching draft MRs are reused; conflicting targets stop publication.
Use `--results /tmp/kk-mrs.json` to retain links and resume a partial API run.

Review and land in dependency order. After a predecessor lands, retarget the
next draft to fork main, update its base and repeat affected validation.
Keep predecessor branches while dependents remain open. The publisher
requires the original base and unlanded chain; after landing begins, update
this record and manifest rather than rerunning the original publication.
No merge, automatic approval or default experimental enablement is performed.

## Original non-merge history

| Original commit | Subject | Review disposition |
| --- | --- | --- |
| `503c4cb64a3` | kk: Add exact-thread indirect compute dispatch | Already on main as `9a40f0c6150`; omitted |
| `2a9f5af3236` | kk: Implement geometry shaders with poly | Already on main as `5c145789399`; omitted |
| `903d3d93abd` | kk: Draw adjacency topologies without a geometry shader | Already on main as `531e208d92e`; omitted |
| `9759bce5ce6` | kk: Advertise geometryShader | Already on main as `14f59d06388`; omitted |
| `c3a13df6d62` | kk: Use the patch index as the geometry shader primitive ID | Steps 4 |
| `eae521ebffb` | poly: Strip KosmicKrisp image fences with geometry shader stores | Steps 4 |
| `b330d2b6e73` | poly: Optionally run geometry shader side effects in the main shader | Steps 4 |
| `9bcdcc70044` | kk: Run geometry shader side effects in the compute pass | Steps 4 |
| `c616e358e01` | util: use the host page size for available memory on macOS | Steps 1 |
| `94c39ca3b27` | util/u_queue: destroy barrier after waiting for fences in util_queue_finish | Steps 2 |
| `0929299c6e9` | kk: expose fillModeNonSolid through Metal's triangle fill mode | Steps 13 |
| `9d90ff4bbdb` | kk: Implement dynamic vertex input state | Steps 7 |
| `e4264dbd9f0` | kk: Advertise VK_EXT_vertex_input_dynamic_state | Steps 7 |
| `d687c23e885` | kk: DXVK and Wine/CrossOver enablement fixes | Steps 3 |
| `23a58ae0e7c` | nir: add api_sample_mask_kk system value | Steps 5 |
| `4a6ba55ca31` | compiler/msl: Support separate I/O and dynamic sample mask lowering | Steps 5 |
| `d4fafd73b2a` | vulkan/runtime: add graphics pipeline creation and shader cache trace hooks | Steps 11, 21 |
| `63fecc09ee6` | bridge: Add Metal fixed-function blend, pipeline serialization, and telemetry | Steps 6 |
| `717d2d95e38` | kk: add variant history and bounded PSO wait infrastructure | Steps 10, 21 |
| `a58f68bc0b1` | kk: implement partitioned compilation, fast linking, and shader objects | Steps 11, 12 |
| `803c38696f7` | kk: implement multi-threaded Metal cache with serialization bypass | Steps 9, 10, 11 |
| `1fd2f510a53` | kk: add PSO cache unit tests and Metal concurrency verification harness | Steps 10, 21 |
| `0fa70084064` | kk: drain deferred Metal recaptures on shutdown and decouple from flush | Steps 15 |
| `d68f3045d19` | kk: cache Metal archive references in-memory to accelerate lookups | Steps 15 |
| `05f2fff9523` | kk: use reader-writer lock and atomics for concurrent PSO cache lookups | Steps 15 |
| `b69d061cd0b` | kk: implement MTL4 base pipeline specialization and drop discard stubs | Steps 6, 11 |
| `d784bc59071` | nir: add viewport_inv_size_kk intrinsic | Steps 13 |
| `ec28f2abc7c` | kk: emulate polygon mode point using geometry shaders | Steps 13 |
| `621dc211c40` | kk: recover from transient PSO and recipe compile failures | Steps 14 |
| `bc2d9abf5c8` | kk: make PSO and rasterizer function lookups non-blocking | Steps 14 |
| `815d81bb687` | kk: manage Metal pipeline recaptures with FIFO queue and batch bounds | Steps 15 |
| `1c223eb4d21` | kk: enforce learned batch limit and bypass uncacheable Metal pipelines | Steps 15 |
| `def056220d2` | kk: add concurrency and stress tests for PSO and Metal caches | Steps 15 |
| `88b71269a7b` | nir: add viewport_depth_kk and depth_bias_kk intrinsics | Steps 13 |
| `63c3d38e63b` | kk: emulate polygon mode point depth bias in geometry shaders | Steps 13 |
| `4d9eb27ad99` | ci: build and test KosmicKrisp on macos-26 (#1) | Steps 31 |
| `2873c0a2006` | kk: dynamic MSL helper linking and native primitive ID PSO guards (#2) | Steps 16 |
| `b1ed5c27b9d` | ci: notify winecx-gptk when KosmicKrisp passes on main (#3) | Steps 31 |
| `ecfbdf2ab6e` | ci: run the shared QA baseline (#4) | Steps 31 |
| `f44b205dac6` | kk: Keep GS metadata with the pipeline's VS | Steps 20 |
| `126abdb61ef` | kk: Support transform feedback in GS emulation | Steps 20 |
| `7bcbb442745` | kk: Add a passthrough GS for transform feedback | Steps 20 |
| `2330045cf93` | kk: Rasterize the selected GS stream | Steps 20 |
| `040a9883711` | kk: Support transform feedback stream queries | Steps 20 |
| `ec9cc029003` | kk: Implement vkCmdDrawIndirectByteCount2EXT | Steps 20 |
| `934ebf310c2` | kk: Advertise VK_EXT_transform_feedback | Steps 20 |
| `edd07ae23ae` | kk: format the transform feedback integration | Steps 20; formatting folded into feature |
| `ebb106b9dfb` | kk: isolate transform feedback research from production capabilities | Steps 20 |
| `8b26e0f1dc2` | bridge: initialize residency-set error output | Steps 6 |
| `996027cdce0` | kk: harden PSO and Metal cache flush, recovery, and variant telemetry | Steps 17, 21 |
| `a48c6051a3d` | kk: only create input attachment view if usage states it | Steps 22 |
| `2ab1191dab1` | kk: Fix input attachment descriptor assert | Steps 22 |
| `823b1319c2c` | kk: Add a 2D input attachment ID to sampled image descriptors | Steps 22 |
| `fbfb04c1f78` | kk: Give linear input attachments a 2D view instead of an array view | Steps 22 |
| `1c5d81c8edd` | kk: Read input attachments through the 2D ID when there is no array ID | Steps 22 |
| `452c5875164` | kk: Allow LINEAR color attachments | Steps 22 |
| `db9e2246d1a` | kk: add unit and GPU readback test for linear color and input attachment views | Steps 22 |
| `9642f2acceb` | kk: format cache hardening and linear attachment changes | Steps 21; formatting folded into feature |
| `430b341d458` | kk: dynamic MSL helpers for dynamic vertex input | Steps 17 |
| `795fd4b991f` | kk: dynamic MSL helpers for dynamic vertex input | Steps 17; exact patch duplicate of `430b341d458` |
| `6b7a6ce8022` | kk: avoid Metal archive capture conflicts for linked vertex helper PSOs | Steps 17 |
| `04bac7f50f5` | kk: avoid Metal archive capture conflicts for linked vertex helper PSOs | Steps 17 |
| `b43a6ddf972` | kk: lazily compile polygon mode point shader variants | Steps 8, 29 |
| `8b6758a88c0` | kk: restrict MSL NaN/Inf preservation workarounds to constant operands | Steps 18 |
| `96947e53c2a` | kk: support offsets, gather offsets, and query levels in MSL texture helpers | Steps 16 |
| `a48fde63e3b` | kk: fix input subresources and large transform feedback buffers | Steps 19, 22, 23 |
| `e5e0378f005` | kk: isolate WSI blits on a lazily initialized queue | Steps 24 |
| `63a892302d3` | kk: integrate marker-controlled Metal capture and debug groups | Steps 25 |
| `5a1a56ca79b` | kk: stage native sampler LOD bias behind an experimental gate | Steps 26 |
| `c79008210da` | kk: stage native image-view minimum LOD with portable fallbacks | Steps 27 |
| `2b390fe97ed` | kk: gate native RGB texel-buffer formats on supported hardware | Steps 28 |
| `21c1d739057` | kk: integrate gated barycentric research and cross-feature regressions | Steps 19, 24, 30 |
| `caec637ebd8` | kk: document integration validation and prepare fork-only draft MRs | Steps 31, 32 |
