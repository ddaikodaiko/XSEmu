# Unified memory: what goes to RAM and what goes to VRAM

The console has one 16 GB pool that the CPU and the GPU address with the same
pointers. A PC does not: system RAM and video memory are separate, and a page
that lives in both costs twice. This document is the placement decision XCL
makes for the title's memory, and the switches that change it.

## The decision

| Memory | Who writes it | Where it lives | Why |
|---|---|---|---|
| `XMemAlloc` / `VirtualAlloc(MEM_GRAPHICS)`, title GPU heaps (`PAGE_GRAPHICS_*`) | CPU | **System RAM** – the coherent window, or a sparse page's CPU view | The GPU reads it where it is; a video-memory copy would duplicate it. |
| Upload heaps, staging, per-draw arguments, constant buffers | CPU | **System RAM** | Written every frame by the CPU; the GPU reads it through an upload or coherent heap. |
| Readback buffers, timestamps, indirect arguments | GPU | **System RAM** (readback heap) | The CPU reads it back; keeping it in VRAM would need a copy. |
| Render targets, depth/stencil, UAV textures | GPU | **Video memory** (sparse tiles, `vram` arenas/pages, slabs) | The CPU never touches them. |
| Sampled textures | GPU (uploaded once) | **Video memory**; small ones in shared slabs | The CPU writes them once, then the GPU samples them. |
| Title 64 KiB-page reservations and other sparse-window memory | either | **Reserved VA at once**; RAM on the CPU's first access; a VRAM tile on the GPU's first use | A reservation the title never touches costs neither RAM nor VRAM. |
| CPU-only memory (title heaps never seen by the GPU) | CPU | **System RAM**; never in a sparse window | No GPU access means no reason to pay for a tile. |

The middle row is the important one. On the console a title commits its whole
memory budget and places resources in it; on a PC that would be RAM *and* VRAM
for every page. XCL therefore splits a sparse page into three independent
states:

1. **Address space** – reserved when the title reserves it. Always.
2. **RAM** – committed when the CPU first reads or writes the page. Until then
   the page is `MEM_RESERVE`, so it costs no commit charge.
3. **VRAM** – a 64 KiB tile mapped when the GPU first needs the page: a CPU
   write that is not all zeros (the write watch sees it before the next
   submit), a buffer or texture placed over it, a GPU command that writes it,
   or a view by address that shaders can store through. A page the GPU only
   reads as zeros needs no tile: an unmapped tile reads as zeros.

A page the CPU writes and the GPU reads ends up in RAM *and* a tile. That is
unavoidable without a GPU page table in the translated shaders; the point of
the policy is that it happens only for pages that are actually used, not for
every page the title commits.

## Where it is implemented

- `gpu/uma.rs` – the four 4 GiB windows. Windows 0..2 are sparse VRAM windows;
  window 3 is the committed coherent RAM window. A sparse reservation is put
  in the lazy set when it is made (`lazy_tiles`).
- `hle/kernelx.rs` – `commit_sparse` marks the CPU pages of a sparse commit as
  committed on first access (`lazy_sparse_commits`). `VirtualFree` forgets the
  lazy pages, and `VirtualProtect` commits them first (Windows cannot protect
  memory that is only reserved).
- `hle/kernelx/lazy.rs` – the vectored exception handler that commits a page on
  its first CPU access, with the contents it should have.
- `hle/d3d12x/sparse.rs` – the tile side: `Lazy` records committed pages without
  video memory, `give` maps a tile when the GPU needs it, `before_execute`
  copies non-zero CPU writes into the tiles, and `readback_now` /
  `readback_after_execute` copy GPU writes back to the CPU view.
- `hle/d3d12x/vram.rs` – GPU-owned textures: render targets, depth buffers and
  UAVs in pages/arenas, small sampled textures in slabs.
- `hle/d3d12x/residency.rs` – optional eviction of cold GPU allocations
  (`XCL_VRAM_EVICT`, `XCL_VRAM_BUDGET`), for cards whose VRAM is smaller than
  the title's streaming working set.

## Switches

| Switch | Default | Effect |
|---|---|---|
| `XCL_SPARSE_LAZY_COMMIT=0` | on | Commit a sparse page's RAM at the `VirtualAlloc` call instead of on first CPU access. Use it when a title checks `VirtualQuery` for `MEM_COMMIT`, or to reproduce the old commit-charge behaviour. |
| `XCL_SPARSE_LAZY_TILES=0` | on | Map every tile of a sparse reservation when its pages are committed, instead of when the GPU first uses them. |
| `XCL_SPARSE_LAZY_VIEWS=0` | on | Do not give a tile to a UAV view made by address before the tile is otherwise needed. |
| `XCL_LAZY_TILES=0` | on | The same choice for textures in `vram` pages (a page per tile, or only where the texture has texels). |
| `XCL_COHERENT_MB`, `XCL_COHERENT_HEADROOM_MB` | measured | Size the coherent RAM window. |
| `XCL_COHERENT_HEAPS_MAX_MB` | unset | Send title GPU heaps larger than this to the sparse windows instead of the coherent window. |
| `XCL_VRAM_BUDGET=1`, `XCL_VRAM_EVICT=1` | off | Evict cold GPU allocations under VRAM pressure. |

## Diagnostics

- `XCL_TRACE_MEM=1` logs each coherent-window allocation of 1 MB or more, and
  each failed one, with the XCL call site.
- The `sparse lazy tiles:` line reports how many tiles are committed without
  video memory, and what gave them video memory (CPU write, placement, GPU
  command, UAV view).
- `host.rs`'s `memory:` line reports process commit, local and non-local video
  memory, target pages, arenas, sparse pools, slabs, and how many bytes of the
  title's pages still wait for their first CPU access.
- `memdiag` (`XCL_MEMDIAG`, with `XCL_MEMDIAG_CENSUS` for the walk) attributes
  committed private allocations by owner.

## How to check a run

1. Run once with the policy on and once with `XCL_SPARSE_LAZY_COMMIT=0`
   `XCL_SPARSE_LAZY_TILES=0` (the old behaviour), same scene and time.
2. In `xcl.log`, compare:
   - `memdiag: process commit` and `memdiag: private ... in sparse windows`;
   - the `memory:` line's process commit and the new "title pages wait for
     their first CPU access" figure;
   - `sparse lazy tiles:` (tiles committed without video memory) and the
     `sparse pools ... (mapped)` figure.
3. The expected difference: with the policy on, process commit and sparse
   window commit are lower by the pages the title committed but never touched;
   video memory is lower by the tiles the GPU never used. Frames should not
   drop, and there should be no new device removal.
4. A title that checks `VirtualQuery` for `MEM_COMMIT` may see `MEM_RESERVE`
   for a page whose RAM waits for its first access. If that breaks a title,
   run it with `XCL_SPARSE_LAZY_COMMIT=0` and report it: the lazy RAM half is
   the part with that visible difference, the lazy tile half is not.

