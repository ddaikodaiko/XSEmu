# AMD: why compute outlining is off by default

AMD's D3D12 shader compiler (`amdxc64.dll`) removes the device when it is
asked to compile some of DXC's `[noinline]` outlined memory functions:

```
Unknown pointer operation encountered during ParseAddress
D3D12 device removed: reason DXGI_ERROR_DRIVER_INTERNAL_ERROR (0x887a0020)
```

It happens with the game running and in `xcl warm-up --full` with nothing
submitted, so it is the driver's compiler and not a GPU command. The same
programs compile with the memory functions in line.

The recompiler outlines a compute program's memory accessors when the program
is large enough (`outline_from`, 1024 guest instructions by default) to keep
DXC from inlining every accessor into every access. On AMD that form is now
off by default:

- `outline_from` returns false for an AMD adapter unless
  `XCL_RECOMP_OUTLINE_MIN_INSTS` is set.
- The translated cache's identity includes `no-outline-amd`, so a cache made
  with the outlined form is never read as the in-line one.
- `xcl shaders` notes the adapter vendor through DXGI before translating (no
  device needed), so a precompiled cache is made with the same forms the
  title's run will use. The pipeline precompile path notes the vendor of the
  device it creates as well.
- The first translation on AMD logs
  `Recompiler: shader outlining is off on AMD (...)`.

## Switches

| Switch | Default | Effect |
|---|---|---|
| `XCL_RECOMP_OUTLINE_MIN_INSTS=<n>` | 1024, off on AMD | Outline from `n` guest instructions; set it on AMD to force the old form (and, on a driver that rejects it, the removal). |
| `XCL_RECOMP_NO_OUTLINE=1` | unset | Never outline, on every adapter. |

## Testing on AMD

```
xcl shaders <game shader folder> --precompile --pipelines
xcl warm-up --full
xcl run <game.exe>
```

Expected: the log line above, no `ParseAddress`, no device removal. A/B with
`XCL_RECOMP_OUTLINE_MIN_INSTS=1024` to see the removal again (and to measure
what outlining costs or saves on that driver).

## If you want outlining back on AMD

The crash is in the outlined form, not in outlining as a goal. Before paying
the cost of no outlining, try the other forms (each is in the translated
cache's identity, so a run never mixes them):

```
XCL_RECOMP_OUTLINE_MIN_INSTS=1024 XCL_RECOMP_OUTLINE_RESULTS=out
XCL_RECOMP_OUTLINE_MIN_INSTS=1024 XCL_RECOMP_OUTLINE_NESTED=flat
XCL_RECOMP_OUTLINE_MIN_INSTS=1024 XCL_RECOMP_OUTLINE_ATOMICS=none
```

If one survives `xcl warm-up --full` and a game run, the AMD default can be
that form instead of off; the rule lives in `pso::no_outline_amd`.

## Testing on NVIDIA / Intel

The default is unchanged (outlining on). `xcl shaders` now sets the adapter
vendor, so the precompiled cache uses the same float-compare form the runtime
uses (`nan_guards` is false for a known non-AMD adapter); before, the
precompile used the unknown-vendor form and the runtime compiled everything
again. `xcl shaders` should not print the AMD line.
