//! Instruction semantics: one RDNA2 instruction → HLSL statements.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use super::{elements_at, param_registers, ps_attribute_slot, ps_input_vgpr, ps_slot_attribute, ranked, vs_param_register, Mode, MsInterface, Options, KERNEL_EXPORTS, KERNEL_LANES, KERNEL_SCC_SLOT, KERNEL_SGPRS, KERNEL_SPLIT_MAGIC, KERNEL_SPLIT_SGPRS, KERNEL_VGPRS, MESH_HEADER};
use super::upper_lanes::Read;
use crate::gpu::dxbc::SigElement;
use crate::gpu::rdna2::{self, Decoded, Encoding, Operand, Variant};

pub(super) enum Flow {
    Next,
    Jump(u64),
    JumpExpr(String),
    Cond(String, u64),
    End,
}

pub(super) struct Em {
    opt: Options,
    material_gate: Option<std::rc::Rc<super::pso::material_gate::Trace>>,
    out: String,
    pub indent: usize,
    /// `XCL_HLSL_COMMENTS`: each instruction's disassembly as a comment above its HLSL
    comments: bool,
    /// `XCL_DS_VALIDATE` with several memory windows: report lanes whose address leaves the
    /// window of its scalar base (`effective_address`)
    carry_check: bool,
    /// the current instruction addresses memory per lane (a 64-bit VGPR address, several
    /// memory windows): its window is `xcl_wv` and its accesses go through `memv`
    lane_window: bool,
    sgprs: BTreeSet<u64>,
    vgprs: BTreeSet<u64>,
    pub unsupported: BTreeMap<String, usize>,
    /// "mnemonic: reason" → count
    pub unsupported_why: BTreeMap<String, usize>,
    pub ignored: BTreeMap<String, usize>,
    tmp: usize,
    /// extra write enable of the current DPP16 instruction
    dpp_enable: Option<String>,
    /// PS: interpolation modifier per attribute ("", "centroid", "nointerpolation" …)
    pub ps_modes: BTreeMap<u32, String>,
    /// PS: an export with DONE was emitted (lanes without it are discarded)
    ps_done: bool,
    /// LDS used (compute): declare the groupshared array
    uses_lds: bool,
    // xsemu: from xcl-dev/xcl nvidia-dev 9b455a1a,67a08dbe crates/xcl/src/gpu/recomp/emit.rs
    /// the program writes LDS (`writes_lds`) and keeps the split wave64 LDS order
    /// (`XCL_X_LDS_ORDER`): in that form its LDS accesses keep the console wave's order (`xcl_x_lw`)
    pub writes_lds: bool,
    /// scratch_* used: declare the per-lane private memory
    uses_scratch: bool,
    /// `XCL_LDS_START`: the (dword, value) the program's first store leaves in the group's LDS
    /// (`lds_start::lds_start`); stored by every lane before the program's code
    pub lds_start: Vec<(u32, u32)>,
    /// split wave64 (`x64`): words one exchange carries (1: masks and lane reads, up to 16:
    /// coherent scalar loads, 32: `ds_bpermute`)
    x64_words: usize,
    /// split wave64: pc → SGPRs whose whole value may be read after that instruction
    /// (`x64_masks`); a mask written to none of them stays in its half (no exchange)
    pub x64_whole_live: BTreeMap<u64, u128>,
    /// pcs before which EXEC holds every lane the wave started with (`lane_guards::full_exec`)
    pub exec_full: BTreeSet<u64>,
    /// the instruction being written runs with every lane on (`exec_full`): no lane guard
    full: bool,
    /// pc → VGPR results whose lane guard can go (`lane_guards::loose_writes`)
    pub loose: BTreeMap<u64, Vec<u64>>,
    /// `loose` of the instruction being written
    cur_loose: Vec<u64>,
    /// pixel lane reads within the quad as quad reads (`quad_read`; off: `XCL_RECOMP_NO_QUAD_READS`)
    quad_reads: bool,
    /// wave64 VS / PS on a GPU with 32-lane waves only: what the console's lanes 32..63 hold
    /// where the program reads them (`upper_lanes`), used when the wave has 32 lanes
    pub upper: Option<super::upper_lanes::UpperLanes>,
    /// `XCL_UPPER_LANES_REDUCTION`: the program's whole-wave reductions, each read as a wave
    /// operation over the lanes the wave runs (`upper_reduce`)
    pub upper_reduce: super::upper_reduce::Plan,
    /// pc of the instruction being emitted
    cur_pc: u64,
    /// the program addresses the data in its code region (`Options::code_data`): an
    /// `s_getpc_b64` address carries `CODE_HI` in its high dword, and a scalar load through it
    /// reads the table (`xcl_code`), not guest memory
    pub code_loads: bool,
    /// MIMG instruction address → its sampler's S# when the code builds it from constants
    pub static_ss: BTreeMap<u64, [u32; 4]>,
    /// the static samplers sampled with: (S#, comparison), in register order
    pub static_used: Vec<([u32; 4], bool)>,
    /// highest VGPR the program references (v_movrel* ranges)
    pub max_vgpr: u64,
    /// program contains an f16 VALU/interp instruction whose rounding obeys `MODE[3:2]`
    has_f16_round_op: bool,
    /// SGPRs that hold dword 3 of a buffer format load's descriptor (`format_descriptor_regs`):
    /// what each gives the loads (`fmt_decode`) is worked out at the start and again after
    /// each instruction that may write it, not at every load
    pub fmt_regs: BTreeSet<u64>,
    /// program contains an f64 instruction whose rounding obeys `MODE[3:2]`
    has_f64_round_op: bool,
    /// program writes a non-default `MODE[3:2]` and uses f16 ops or reads those bits back
    dynamic_f16_rm: bool,
    /// Multi-wave code with a barrier not proven convergent uses an LDS arrival count.
    safe_barrier: bool,
    /// `XCL_PS_VS_LDS`: a pixel / vertex program's LDS accesses as this thread's own array
    /// (`psvs_lds::Plan`); None when the switch is off or the program's accesses are not all
    /// lane-private
    pub(super) psvs: Option<Result<super::psvs_lds::Plan, &'static str>>,
    mem_coherence: MemCoherence,
    /// the scalar load being written reads through the view that is not coherent
    /// (`MemCoherence::PlainBefore`): `memc` and the `_cached` four-address loads
    plain_load: bool,
    mesh_export_barriers: bool,
    group_sync_edges: Vec<(u64, u64)>,
    group_sync_end: Option<u64>,
    group_sync_indirect: bool,
    packed_mask: Option<(usize, usize, String, String)>,
    packed_cross_lane_write: Option<usize>,
    mesh_memory_barrier: bool,
    mesh_divergent_lds: bool,
    force_spin: bool,
    /// console instructions emitted since the last `xcl_tick` (`waits`)
    since_tick: u32,
    /// loads at constant offsets from one base share its page resolutions (`page_group`; off:
    /// `XCL_RECOMP_NO_PAGE_GROUPS`)
    page_groups: bool,
    /// the page groups of the block being written
    groups: Vec<PageGroup>,
    /// the resolutions kept across blocks (`kept_pages`; none: every group ends with its block)
    pub kept: super::kept_pages::Plan,
    /// the notes a first translation takes for that plan
    pub kept_record: Option<super::kept_pages::Record>,
    /// blocks of the text that have ended so far
    blocks_ended: usize,
    /// the program's memory functions are kept out of line (`outlined`)
    outline: bool,
    /// `outline_from` names the program: outlined unless `Options::no_outline`
    pub(super) outline_candidate: bool,
    /// the program's loop budget (`super::loop_budget`): the prelude's counters and the form
    /// of the loop guards
    pub(super) loop_budget: super::LoopBudget,
}

/// Loads whose addresses are one base (unchanged registers `sgprs` / `vgprs`, `key`) plus a
/// constant: the pages of `[anchor, anchor + 64 KiB)` are resolved once (`xcl_group_pages`) and
/// each load takes its page from them (`xcl_group_at`) instead of resolving it again.
struct PageGroup {
    key: String,
    sgprs: u128,
    vgprs: Vec<u64>,
    /// the constant offset of the load that opened the group, whose address is the anchor
    anchor: i64,
    /// the variables `{name}_g` (anchor address), `{name}_r` (its page and the next) once
    /// declared
    name: Option<String>,
    /// until then: where the declaration goes (before the first load's calls), its indent, the
    /// anchor address, and the first load's calls to give the group to: each call's text, and
    /// the text it becomes through the group's pages and through the folded ones (`{G}`: the
    /// group's name)
    at: usize,
    indent: usize,
    anchor_addr: String,
    calls: Vec<(String, String, String)>,
    /// the constant offset of the load being written from the anchor
    delta: i64,
    /// the loads read through the folded pages (`group_fold`): `{name}_s` is the anchor's offset
    /// in its page, `{name}_z` the page of its low word
    fold: bool,
}

/// Instructions without an effect in this execution model.
pub(super) const NOOPS: &[&str] = &[
    "s_nop", "s_waitcnt", "s_waitcnt_vscnt", "s_waitcnt_vmcnt", "s_waitcnt_expcnt", "s_waitcnt_lgkmcnt", "s_waitcnt_depctr",
    "s_inst_prefetch", "s_clause", "s_code_end", "s_setprio", "s_sleep", "s_icache_inv", "s_dcache_inv", "s_gl1_inv", "s_ttracedata",
    "s_ttracedata_imm", "v_nop", "s_denorm_mode", "s_sendmsg", "s_sendmsghalt",
    "s_set_gpr_idx_off", "s_version", "buffer_gl0_inv", "buffer_gl1_inv", "ds_nop",
];

#[derive(Clone, Copy)]
enum MemCoherence {
    Plain,
    Coherent,
    CachedBefore(u64),
    /// coherent, but the scalar loads before this address read through a view that is not
    /// (`plain_load_limit`), their page groups included
    PlainBefore(u64),
}

fn has_mem_coherence_bits(d: &Decoded) -> bool {
    matches!(d.enc.name, "ENC_SMEM" | "ENC_MUBUF" | "ENC_MTBUF" | "ENC_FLAT" | "ENC_FLAT_GLBL")
        && ["GLC", "DLC", "SLC"].iter().any(|f| rdna2::field_value(d.enc, &d.words, f) == Some(1))
}

fn mem_coherence(insts: &[Decoded], input_sgprs: Option<u32>) -> MemCoherence {
    let coherent = insts.iter().any(|d| {
        let name = d.inst.name;
        has_mem_coherence_bits(d)
            || matches!(name, "S_DCACHE_INV" | "S_GL1_INV" | "BUFFER_GL0_INV" | "BUFFER_GL1_INV")
            || ["BUFFER_ATOMIC_", "GLOBAL_ATOMIC_", "FLAT_ATOMIC_"].iter().any(|p| name.starts_with(p))
    });
    if !coherent || plain_memory() {
        return MemCoherence::Plain;
    }
    if let Some(pc) = input_sgprs.and_then(|n| pre_acquire_read_limit(insts, n)) {
        return MemCoherence::CachedBefore(pc);
    }
    plain_load_limit(insts).filter(|_| plain_loads()).map_or(MemCoherence::Coherent, MemCoherence::PlainBefore)
}

#[cfg(test)]
thread_local! {
    /// tests: `plain_loads` on this thread (None: as the environment has it)
    pub(super) static PLAIN_LOADS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// A coherent program's first scalar loads read through a view that is not coherent
/// (`plain_load_limit`); never with `XCL_RECOMP_NO_PLAIN_LOADS`.
fn plain_loads() -> bool {
    #[cfg(test)]
    if let Some(on) = PLAIN_LOADS.get() {
        return on;
    }
    std::env::var_os("XCL_RECOMP_NO_PLAIN_LOADS").is_none()
}

/// `XCL_RECOMP_PLAIN_MEMORY`, a measurement only: no program's memory is `globallycoherent`, so a
/// run shows what the qualifier costs on the GPU. A program that reads what another wave of its
/// dispatch writes may then read old values.
fn plain_memory() -> bool {
    std::env::var_os("XCL_RECOMP_PLAIN_MEMORY").is_some()
}

#[cfg(test)]
thread_local! {
    /// tests: 16-bit channels of a d16 access move unchanged (`XCL_RECOMP_D16_HALF_BITS`)
    pub(super) static D16_HALF_BITS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

// xsemu: from fxceless/victory-fork d4b786f (PR 927, gpu/half-views) crates/victory-shader/src/emit/halves.rs, crates/victory-gpu/src/descriptor/host.rs (half_view), GPL-3.0
/// `XCL_RECOMP_D16_HALF_BITS`: a d16 typed-buffer access moves each channel's 16 bits as
/// they are, for a 16-bit float format too, as the console does. The face network keeps its
/// halves and its 16-bit integers in `R16G16B16A16_UINT` views, which the translator already
/// moves as bits; a view in a 16-bit *float* format still went through f32 (exact for every
/// finite value and infinity, not for every NaN pattern). Off: the f32 round trip.
fn d16_half_bits() -> bool {
    #[cfg(test)]
    if D16_HALF_BITS.get() {
        return true;
    }
    std::env::var_os("XCL_RECOMP_D16_HALF_BITS").is_some()
}

/// The address before which a coherent program's loads cannot tell a coherent view of memory from
/// one that is not: before its first memory write or atomic, its first access with a coherence
/// flag, its first barrier and the head of its first loop. Such a load runs at most once and
/// before anything its own wave writes; what other waves write meanwhile it may or may not see on
/// the console either, where only a flagged access is promised the newest value. `globallycoherent`
/// keeps the GPU from caching what it reads (on NVIDIA every such load pays for it), and these
/// programs are coherent because of one atomic near their end. None: a program that invalidates
/// caches itself or jumps where the analysis cannot follow, or whose first instruction is the limit.
fn plain_load_limit(insts: &[Decoded]) -> Option<u64> {
    let mut limit = u64::MAX;
    for d in insts {
        let name = d.inst.name;
        if matches!(name, "S_DCACHE_INV" | "S_GL1_INV" | "BUFFER_GL0_INV" | "BUFFER_GL1_INV" | "S_SETPC_B64" | "S_SWAPPC_B64") || d.inst.flags & rdna2::F_INDIRECT != 0 {
            return None;
        }
        let memory = matches!(d.enc.name, "ENC_SMEM" | "ENC_MUBUF" | "ENC_MTBUF" | "ENC_FLAT" | "ENC_FLAT_GLBL");
        if memory && (name.contains("STORE") || name.contains("ATOMIC")) || has_mem_coherence_bits(d) || name == "S_BARRIER" {
            limit = limit.min(d.pc);
        }
        if let Some(to) = d.far_target.or_else(|| rdna2::branch_target(d)).filter(|&to| to <= d.pc) {
            limit = limit.min(to);
        }
    }
    (limit != u64::MAX && limit > insts.first()?.pc).then_some(limit)
}

fn pre_acquire_read_limit(insts: &[Decoded], input_sgprs: u32) -> Option<u64> {
    let (end, body) = insts.split_last()?;
    if end.inst.name != "S_ENDPGM" {
        return None;
    }
    let mut untouched = (1u128 << input_sgprs.min(106)) - 1;
    let mut saw_plain = false;
    let mut first_flagged = None;
    for d in body {
        match d.inst.name {
            "S_NOP" | "V_NOP" | "S_WAITCNT" | "S_WAITCNT_VSCNT"
            | "S_WAITCNT_VMCNT" | "S_WAITCNT_EXPCNT" | "S_WAITCNT_LGKMCNT" | "S_WAITCNT_DEPCTR" => continue,
            "S_LOAD_DWORD" | "S_LOAD_DWORDX2" | "S_LOAD_DWORDX4" | "S_LOAD_DWORDX8" | "S_LOAD_DWORDX16"
                if d.enc.name == "ENC_SMEM" && rdna2::field_value(d.enc, &d.words, "SOFFSET") == Some(125) => {}
            _ => return None,
        }
        let pair = 3u128 << Em::field(d, "SBASE");
        if untouched & pair != pair {
            return None;
        }
        for reg in rdna2::sgpr_uses(d).1 {
            untouched &= !(1u128 << reg);
        }
        if has_mem_coherence_bits(d) {
            if !saw_plain {
                return None;
            }
            first_flagged.get_or_insert(d.pc);
        } else {
            saw_plain = true;
        }
    }
    first_flagged
}

pub(super) fn is_lds(name: &str) -> bool {
    name.starts_with("ds_") && !matches!(name, "ds_swizzle_b32" | "ds_bpermute_b32" | "ds_permute_b32" | "ds_nop")
}

fn sname(code: u64) -> Option<String> {
    Some(match code {
        0..=105 => format!("s{code}"),
        106 => "vcc_lo".into(),
        107 => "vcc_hi".into(),
        108..=123 => format!("ttmp{}", code - 108),
        124 => "m0".into(),
        126 => "exec_lo".into(),
        127 => "exec_hi".into(),
        _ => return None,
    })
}

/// `s` with each EXEC assignment `exec_lo = x;` (compound ones too) turned into
/// `{ exec_lo = x; xcl_on = <test>; }`, so `xcl_on` (`Emitter::act`) follows EXEC.
pub(super) fn track_exec<'a>(s: &'a str, test: &str) -> std::borrow::Cow<'a, str> {
    let end = s.find("//").unwrap_or(s.len());
    let b = s.as_bytes();
    let ident = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    let mut out = String::new();
    let mut copied = 0;
    let mut i = 0;
    while let Some(k) = s[i..end].find("exec_") {
        let at = i + k;
        i = at + 5;
        let name = s[at..].starts_with("exec_lo") || s[at..].starts_with("exec_hi");
        if !name || (at > 0 && ident(b[at - 1])) || b.get(at + 7).is_some_and(|&c| ident(c)) {
            continue;
        }
        let r = s[at + 7..end].trim_start().as_bytes();
        let assigns = match r {
            [b'=', b'=', ..] => false,
            [b'=', ..] | [b'<', b'<', b'=', ..] | [b'>', b'>', b'=', ..] => true,
            [c, b'=', ..] => b"|&^+-*/%".contains(c),
            _ => false,
        };
        if !assigns {
            continue;
        }
        let mut depth = 0i32;
        let Some(len) = s[at..end].bytes().position(|c| {
            match c {
                b'(' | b'[' => depth += 1,
                b')' | b']' => depth -= 1,
                b';' => return depth == 0,
                _ => {}
            }
            false
        }) else {
            continue;
        };
        let stmt_end = at + len + 1;
        let _ = write!(out, "{}{{ {} xcl_on = {test}; }}", &s[copied..at], &s[at..stmt_end]);
        copied = stmt_end;
        i = stmt_end;
    }
    if copied == 0 {
        return std::borrow::Cow::Borrowed(s);
    }
    out.push_str(&s[copied..]);
    std::borrow::Cow::Owned(out)
}

fn f32_const(code: u64) -> Option<f32> {
    Some(match code {
        240 => 0.5,
        241 => -0.5,
        242 => 1.0,
        243 => -1.0,
        244 => 2.0,
        245 => -2.0,
        246 => 4.0,
        247 => -4.0,
        248 => 0.159_154_94,
        _ => return None,
    })
}

fn f16_const(code: u64) -> Option<u32> {
    Some(match code {
        240 => 0x3800,
        241 => 0xB800,
        242 => 0x3C00,
        243 => 0xBC00,
        244 => 0x4000,
        245 => 0xC000,
        246 => 0x4400,
        247 => 0xC400,
        248 => 0x3118,
        _ => return None,
    })
}

/// the high dword of an address in the program's code region (`Em::code_loads`): no guest
/// address has it (guest addresses are 48 bits)
const CODE_HI: &str = "0xC0DE0000u";

fn hex(v: u32) -> String {
    format!("0x{v:08X}u")
}

#[derive(Default, Clone, Copy)]
struct Mods {
    abs: [bool; 3],
    neg: [bool; 3],
    omod: u64,
    clamp: bool,
    opsel: u64,
}

/// Indentation of a line at nesting `depth`, capped at 4 levels: console programs nest ifs 20
/// and more deep, where full indentation was over half of the HLSL.
pub(super) fn pad(depth: usize) -> &'static str {
    &"                "[..4 * depth.min(4)]
}

/// A float VOPC compare of `a` and `b`, f32 or f64, with NaN tested explicitly. `isnan` names
/// the NaN test for the type. The ordered compares lt, eq, le, gt, ge, lg and o are false and
/// the unordered ones, n… and u, are true when either operand is NaN.
/// The plain HLSL compare is not enough. After `!(a >= b)` in a shader, the AMD driver gave a
/// later `a < b` of the same operands that unordered result, which is true for a NaN. The
/// DXIL holds a correct `fcmp olt`, with or without -Gis. Seen with driver 32.0.32029.2010 on
/// an RX 7900 XTX and on an RDNA2 iGPU.
/// `and` and `or` replace `&&` and `||`, so the compare has no branches and DXC computes the
/// NaN tests of operands that several compares share only once.
/// Without `guards` (`Options::nan_guards`) the ordered compares are the plain HLSL ones (DXIL
/// `fcmp o…`) and the unordered ones their negation; o and u still test for NaN.
fn float_compare(op: &str, a: &str, b: &str, isnan: &str, guards: bool) -> Option<String> {
    let rel = |r: &str| {
        Some(match r {
            "lt" => format!("{a} < {b}"),
            "eq" => format!("{a} == {b}"),
            "le" => format!("{a} <= {b}"),
            "gt" => format!("{a} > {b}"),
            "ge" => format!("{a} >= {b}"),
            "lg" => format!("or({a} < {b}, {a} > {b})"),
            _ => return None,
        })
    };
    let nan = format!("or({isnan}({a}), {isnan}({b}))");
    Some(match op {
        "f" => "false".to_string(),
        "t" | "tru" => "true".to_string(),
        "o" => format!("!{nan}"),
        "u" => nan,
        _ => match op.strip_prefix('n').and_then(rel) {
            Some(r) if guards => format!("or({nan}, !({r}))"),
            Some(r) => format!("!({r})"),
            None if guards => format!("and(!{nan}, {})", rel(op)?),
            None => rel(op)?,
        },
    })
}

/// Layout of the SDWA / DPP extension dword for this instruction's base encoding.
pub(super) fn ext_encoding(d: &Decoded) -> Option<&'static Encoding> {
    let base = match d.enc.name {
        "ENC_VOP1" => "VOP1",
        "ENC_VOP2" => "VOP2",
        "ENC_VOPC" => "VOPC",
        _ => return None,
    };
    let name = match (d.variant, base) {
        (Variant::Sdwa, "VOPC") => "VOPC_VOP_SDWA_SDST_ENC".to_string(),
        (Variant::Sdwa, b) => format!("{b}_VOP_SDWA"),
        (Variant::Dpp16, b) => format!("{b}_VOP_DPP16"),
        (Variant::Dpp8, b) => format!("{b}_VOP_DPP8"),
        _ => return None,
    };
    rdna2::encoding(&name)
}

/// A DPP16 control of the console's set: the lane each lane of a 16-lane row reads. DPP16's
/// wavefront shifts (0x130..) and row broadcasts (0x142, 0x143) are gfx8/gfx9 controls that
/// gfx10 does not carry, so a program that encodes one is refused rather than guessed at.
#[derive(Clone, Copy)]
enum Dpp16 {
    /// quad lane k reads the lane its own 2-bit field ctrl[2k+1:2k] names
    QuadPerm(u64),
    /// row_shl:n, a lane the shift moves out of the row has no source
    RowShl(u32),
    /// row_shr:n
    RowShr(u32),
    /// row_ror:n, the row's 16 lanes rotated right by n
    RowRor(u32),
    RowMirror,
    RowHalfMirror,
    /// row_share:n, all 16 lanes of the row read lane n
    RowBcast(u32),
    /// row_xmask:n, the row's lane index xored with n
    RowXmask(u32),
}

impl Dpp16 {
    /// The control's map, or None for a control the console's DPP16 does not encode.
    fn of(ctrl: u64) -> Option<Self> {
        let n = (ctrl & 15) as u32;
        Some(match ctrl {
            0x000..=0x0FF => Self::QuadPerm(ctrl),
            0x101..=0x10F => Self::RowShl(n),
            0x111..=0x11F => Self::RowShr(n),
            0x121..=0x12F => Self::RowRor(n),
            0x140 => Self::RowMirror,
            0x141 => Self::RowHalfMirror,
            0x150..=0x15F => Self::RowBcast(n),
            0x160..=0x16F => Self::RowXmask(n),
            _ => return None,
        })
    }

    /// Source lane of `lane` of a 32-lane half (None: the row gives it none).
    fn lane(self, lane: u32) -> Option<u32> {
        let (row, i) = (lane & !15, lane & 15);
        match self {
            Self::QuadPerm(ctrl) => Some((lane & !3) | ((ctrl as u32 >> (2 * (lane & 3))) & 3)),
            Self::RowShl(n) => (i + n < 16).then_some(lane + n),
            Self::RowShr(n) => (i >= n).then(|| lane - n),
            Self::RowRor(n) => Some(row | (i.wrapping_sub(n) & 15)),
            Self::RowMirror => Some(row | (15 - i)),
            Self::RowHalfMirror => Some(row | (i & 8) | (7 - (i & 7))),
            Self::RowBcast(n) => Some(row | n),
            Self::RowXmask(n) => Some(lane ^ n),
        }
    }

    /// The same map as an HLSL expression of `lane_id` (−1: no source).
    fn src(self) -> String {
        let row = "(lane_id & ~15u)";
        match self {
            Self::QuadPerm(ctrl) => format!("(int)((lane_id & ~3u) | (({ctrl}u >> (2u * (lane_id & 3u))) & 3u))"),
            Self::RowShl(n) => format!("select((lane_id & 15u) + {n}u < 16u, (int)(lane_id + {n}u), -1)"),
            Self::RowShr(n) => format!("select((lane_id & 15u) >= {n}u, (int)(lane_id - {n}u), -1)"),
            Self::RowRor(n) => format!("(int)({row} | (((lane_id & 15u) - {n}u) & 15u))"),
            Self::RowMirror => format!("(int)({row} | (15u - (lane_id & 15u)))"),
            Self::RowHalfMirror => format!("(int)({row} | (lane_id & 8u) | (7u - (lane_id & 7u)))"),
            Self::RowBcast(n) => format!("(int)({row} | {n}u)"),
            Self::RowXmask(n) => format!("(int)(lane_id ^ {n}u)"),
        }
    }
}

/// tests: the per-lane read of a DPP16 control (Some(None): the row gives it no source); None
/// for a control the console's DPP16 does not encode.
#[cfg(test)]
pub(super) fn dpp16_lane(ctrl: u64, lane: u32) -> Option<Option<u32>> {
    Some(Dpp16::of(ctrl)?.lane(lane))
}

/// Source lane of a DPP16 control (−1: no source), as an HLSL expression.
fn dpp16_src(ctrl: u64) -> Option<String> {
    Some(Dpp16::of(ctrl)?.src())
}

/// The quad lane each lane of a quad reads with a DPP16 control, when every source lies in the
/// reader's own quad: quad_perm, and row_xmask below 4.
pub(super) fn dpp16_quad(ctrl: u64) -> Option<[u32; 4]> {
    let d = Dpp16::of(ctrl)?;
    quad_pattern(32, |i| d.lane(i))
}

/// The quad lane each lane of a group of `n` lanes reads, when `src` gives a lane in the
/// reader's own quad for every lane of the group, and the same quad lane in every quad.
pub(super) fn quad_pattern(n: u32, src: impl Fn(u32) -> Option<u32>) -> Option<[u32; 4]> {
    let lanes: Vec<u32> = (0..n).map(src).collect::<Option<_>>()?;
    let p: [u32; 4] = std::array::from_fn(|i| lanes[i] & 3);
    (0..n).all(|i| lanes[i as usize] >> 2 == i >> 2 && lanes[i as usize] & 3 == p[(i & 3) as usize]).then_some(p)
}

/// Lane `lane` of a DPP8 group reads: the lane its own 3-bit select field names, in the
/// reader's group of 8 (as the emitted select expression computes it).
fn dpp8_lane(sel: u64, lane: u32) -> u32 {
    (lane & !7) | ((sel >> (3 * (lane & 7))) as u32 & 7)
}

/// MIMG sample coordinates per DIM as HLSL takes them (array layer rounded); empty for cubes.
fn sample_coord(dim: u64, c: &[String]) -> String {
    match dim {
        0 => c[0].clone(),
        1 => format!("float2({}, {})", c[0], c[1]),
        2 => format!("float3({}, {}, {})", c[0], c[1], c[2]),
        4 => format!("float2({}, round({}))", c[0], c[1]),
        5 => format!("float3({}, {}, round({}))", c[0], c[1], c[2]),
        _ => String::new(),
    }
}

/// The coordinates moved by the offset vector `o` (from `texel_offset`); array layers stay.
fn moved_coords(dim: u64, c: &[String], o: &str) -> Vec<String> {
    c.iter().enumerate().map(|(k, x)| if (dim == 4 && k == 1) || (dim == 5 && k == 2) { x.clone() } else { format!("({x} + {o}[{k}])") }).collect()
}

/// `ds_swizzle_b32`'s lane map: how the offset's bits pick each lane's source. The doc defines
/// the bit mode and the quad permute; rotate and FFT are the ISA's remaining encodings.
enum SwizzleMode {
    /// ((i & and) | or) ^ xor
    Bits { and: u32, or: u32, xor: u32 },
    /// quad lane k reads the lane its 2-bit field offset[2k+1:2k] names
    Quad,
    /// the lane index rotated by `r` places, right when bit 10, keeping the and mask's lanes
    Rotate { and: u32, r: u32, right: bool },
    /// the lane bits reversed, shifted right by the and mask's population, its lanes kept
    Fft { and: u32 },
}

impl SwizzleMode {
    /// The mode `offset` selects: bit 15 clear is the bit mode, bit 15 set the quad permute,
    /// and the ISA's rotate and FFT sit above it (bit 14 rotate, bit 13 FFT).
    fn of(offset: u64) -> Self {
        let (and, or) = ((offset & 0x1F) as u32, ((offset >> 5) & 0x1F) as u32);
        if offset & 0x8000 == 0 {
            Self::Bits { and, or, xor: ((offset >> 10) & 0x1F) as u32 }
        } else if offset & 0x4000 == 0 {
            Self::Quad
        } else if offset & 0x2000 == 0 {
            Self::Rotate { and, r: or, right: offset & 0x400 != 0 }
        } else {
            Self::Fft { and }
        }
    }
}

/// The lane `lane` of a 32-lane half reads with `ds_swizzle_b32` (the RDNA ISA's
/// DS_SWIZZLE_B32): the doc's bit mode (xor = offset[14:10], so 0x401F swaps the 16-lane
/// halves) and quad permute, then the ISA's rotate and FFT.
pub(crate) fn swizzle_lane(offset: u64, lane: u32) -> u32 {
    let i = lane & 0x1F;
    match SwizzleMode::of(offset) {
        SwizzleMode::Bits { and, or, xor } => ((i & and) | or) ^ xor,
        SwizzleMode::Quad => (i & !3) | ((offset as u32 >> (2 * (i & 3))) & 3),
        SwizzleMode::Rotate { and, r, right } => {
            let r = if right { r.wrapping_neg() } else { r };
            ((i & and) | (i.wrapping_add(r) & !and)) & 0x1F
        }
        SwizzleMode::Fft { and } => ((i.reverse_bits() >> 27) >> and.count_ones()) | (i & and),
    }
}

/// `ds_swizzle_b32`'s source lane as an HLSL expression of `lane_id` (`swizzle_lane`; the
/// upper 32 lanes of a wave64 swizzle among themselves), and the declaration it needs first:
/// FFT and rotate (rare) read the permutation from a constant table named `table`.
fn swizzle_source(offset: u64, table: &str) -> (Option<String>, String) {
    match SwizzleMode::of(offset) {
        SwizzleMode::Rotate { .. } | SwizzleMode::Fft { .. } => {
            let lanes: Vec<String> = (0..32).map(|i| format!("{}u", swizzle_lane(offset, i))).collect();
            let decl = format!("static const uint {table}[32] = {{ {} }};", lanes.join(", "));
            (Some(decl), format!("(lane_id & 0x20u) | {table}[lane_id & 0x1Fu]"))
        }
        SwizzleMode::Quad => (None, format!("(lane_id & ~3u) | (({offset}u >> (2u * (lane_id & 3u))) & 3u)")),
        SwizzleMode::Bits { and, or, xor } => (None, format!("(lane_id & 0x20u) | ((((lane_id & 0x1Fu) & {and}u) | {or}u) ^ {xor}u)")),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BufKind {
    Load,
    Store,
    FormatLoad,
    FormatStore,
}

fn buffer_op(name: &str) -> Option<(BufKind, u64)> {
    let n = |suffix: &str| -> Option<u64> {
        Some(match suffix {
            "dword" | "x" => 1,
            "dwordx2" | "xy" => 2,
            "dwordx3" | "xyz" => 3,
            "dwordx4" | "xyzw" => 4,
            _ => return None,
        })
    };
    if let Some(r) = name.strip_prefix("buffer_load_format_").or_else(|| name.strip_prefix("tbuffer_load_format_")) {
        return Some((BufKind::FormatLoad, n(r)?));
    }
    if let Some(r) = name.strip_prefix("buffer_store_format_").or_else(|| name.strip_prefix("tbuffer_store_format_")) {
        return Some((BufKind::FormatStore, n(r)?));
    }
    if let Some(r) = name.strip_prefix("buffer_load_") {
        return Some((BufKind::Load, n(r)?));
    }
    if let Some(r) = name.strip_prefix("buffer_store_") {
        return Some((BufKind::Store, n(r)?));
    }
    None
}

/// SGPRs that hold dword 3 of a MUBUF format load's descriptor, of s0 – s105 (`Em::fmt_regs`).
pub fn format_descriptor_regs(insts: &[Decoded]) -> BTreeSet<u64> {
    insts
        .iter()
        .filter(|d| d.enc.name == "ENC_MUBUF")
        .filter_map(|d| {
            let name = d.inst.name.to_ascii_lowercase();
            let load = matches!(buffer_format_d16(&name), Some((BufKind::FormatLoad, ..))) || matches!(buffer_op(&name), Some((BufKind::FormatLoad, _)));
            let q = Em::field(d, "SRSRC") + 3;
            (load && q < 106).then_some(q)
        })
        .collect()
}

/// What dword 3 of the buffer descriptor in s`q` gives its format loads, in `xcl_f<q>_*`:
/// declared (at the start) or assigned again (after a write to s`q`).
fn fmt_decode(q: u64, declare: bool) -> Vec<String> {
    let (c, s) = (format!("xcl_f{q}"), format!("s{q}"));
    let ty = |t: &str| if declare { format!("{t} ") } else { String::new() };
    let mut v = vec![
        format!("{}{c}_info = FMT_INFO[min((({s} >> 12) & 0x7Fu), 77u)];", ty("uint")),
        format!("{}{c}_int = ((({c}_info >> 3) & 7u) == 4u) || ((({c}_info >> 3) & 7u) == 5u);", ty("bool")),
        format!("{}{c}_size = fmt_bytes({c}_info);", ty("uint")),
        format!("{}{c}_fi = min((({s} >> 12) & 0x7Fu), 77u) * 4u;", ty("uint")),
    ];
    if d16_half_bits() {
        v.push(format!(
            "{}{c}_d16b = {c}_int || (((({c}_info >> 3) & 7u) == 6u) && ((({c}_info >> 8) & 63u) == 16u));",
            ty("bool")
        ));
    }
    for k in 0..4 {
        let sel = format!("(({s} >> {}u) & 7u)", 3 * k);
        v.push(format!("{}{c}_e{k} = fmt_slot({c}_fi, {sel});", ty("uint4")));
        v.push(format!("{}{c}_d{k} = {sel} >= 2u;", ty("bool")));
        v.push(format!("{}{c}_v{k} = fmt_const({sel}, {c}_int);", ty("uint")));
        if d16_half_bits() {
            v.push(format!("{}{c}_hc{k} = fmt_const_half({sel}, {c}_int);", ty("uint")));
        }
    }
    v
}

/// D16 typed-buffer operations pack two converted components into each VGPR.  The HI_X
/// forms update/read only the high half of VDATA.
fn buffer_format_d16(name: &str) -> Option<(BufKind, u64, bool)> {
    let (kind, r) = if let Some(r) = name.strip_prefix("buffer_load_format_d16_").or_else(|| name.strip_prefix("tbuffer_load_format_d16_")) {
        (BufKind::FormatLoad, r)
    } else if let Some(r) = name.strip_prefix("buffer_store_format_d16_").or_else(|| name.strip_prefix("tbuffer_store_format_d16_")) {
        (BufKind::FormatStore, r)
    } else {
        return None;
    };
    let (components, high) = match r {
        "x" => (1, false),
        "xy" => (2, false),
        "xyz" => (3, false),
        "xyzw" => (4, false),
        "hi_x" => (1, true),
        _ => return None,
    };
    Some((kind, components, high))
}

/// GFX10 unified buffer formats (index = FORMAT value; LLVM `UfmtSymbolicGFX10`).
pub const BUF_FORMATS: [&str; 78] = [
    "INVALID", "8_UNORM", "8_SNORM", "8_USCALED", "8_SSCALED", "8_UINT", "8_SINT", "16_UNORM", "16_SNORM", "16_USCALED",
    "16_SSCALED", "16_UINT", "16_SINT", "16_FLOAT", "8_8_UNORM", "8_8_SNORM", "8_8_USCALED", "8_8_SSCALED", "8_8_UINT", "8_8_SINT",
    "32_UINT", "32_SINT", "32_FLOAT", "16_16_UNORM", "16_16_SNORM", "16_16_USCALED", "16_16_SSCALED", "16_16_UINT", "16_16_SINT",
    "16_16_FLOAT", "10_11_11_UNORM", "10_11_11_SNORM", "10_11_11_USCALED", "10_11_11_SSCALED", "10_11_11_UINT", "10_11_11_SINT",
    "10_11_11_FLOAT", "11_11_10_UNORM", "11_11_10_SNORM", "11_11_10_USCALED", "11_11_10_SSCALED", "11_11_10_UINT", "11_11_10_SINT",
    "11_11_10_FLOAT", "10_10_10_2_UNORM", "10_10_10_2_SNORM", "10_10_10_2_USCALED", "10_10_10_2_SSCALED", "10_10_10_2_UINT",
    "10_10_10_2_SINT", "2_10_10_10_UNORM", "2_10_10_10_SNORM", "2_10_10_10_USCALED", "2_10_10_10_SSCALED", "2_10_10_10_UINT",
    "2_10_10_10_SINT", "8_8_8_8_UNORM", "8_8_8_8_SNORM", "8_8_8_8_USCALED", "8_8_8_8_SSCALED", "8_8_8_8_UINT", "8_8_8_8_SINT",
    "32_32_UINT", "32_32_SINT", "32_32_FLOAT", "16_16_16_16_UNORM", "16_16_16_16_SNORM", "16_16_16_16_USCALED",
    "16_16_16_16_SSCALED", "16_16_16_16_UINT", "16_16_16_16_SINT", "16_16_16_16_FLOAT", "32_32_32_UINT", "32_32_32_SINT",
    "32_32_32_FLOAT", "32_32_32_32_UINT", "32_32_32_32_SINT", "32_32_32_32_FLOAT",
];

/// Packed format info for the HLSL table: component count [2:0], numeric type [5:3]
/// (0 unorm, 1 snorm, 2 uscaled, 3 sscaled, 4 uint, 5 sint, 6 float), component widths
/// (x first = least significant bits; names list the most significant component first)
/// at [8 + 6k +: 6].
pub fn buf_format_info(idx: usize) -> u32 {
    let name = BUF_FORMATS[idx];
    let Some((sizes, ty)) = name.rsplit_once('_') else { return 0 };
    let ty = match ty {
        "UNORM" => 0,
        "SNORM" => 1,
        "USCALED" => 2,
        "SSCALED" => 3,
        "UINT" => 4,
        "SINT" => 5,
        "FLOAT" => 6,
        _ => return 0,
    };
    let mut w: Vec<u32> = sizes.split('_').filter_map(|x| x.parse().ok()).collect();
    w.reverse();
    let mut info = w.len() as u32 | ty << 3;
    for (k, x) in w.iter().enumerate() {
        info |= x << (8 + 6 * k);
    }
    info
}

/// `FMT_COMP[4 * format + c]` (`fmt_comp`): component `c` of the buffer format with `info`
/// (`buf_format_info`) decoded ahead. x: bit offset [7:0], width [13:8], class [15:14] (norm,
/// scaled, integer, float), sign-extension shift [20:16] (0: unsigned), the shift that makes an
/// 11- / 10-bit float a half [25:21], absent [26], 32-bit float [27], 11- / 10-bit float [28],
/// signed [29]; y: the norm maximum (f32 bits); z: the width's mask; w: an absent component's
/// value.
pub(super) fn buf_format_comp(info: u32, c: u32) -> [u32; 4] {
    let (n, ty) = (info & 7, (info >> 3) & 7);
    let width = |k: u32| (info >> (8 + 6 * k)) & 63;
    let (off, w) = ((0..c).map(width).sum::<u32>(), width(c));
    let signed = ty & 1 != 0 && ty <= 5;
    let max = if signed {
        if w >= 32 { 2147483647.0f32 } else { (1u32 << (w.wrapping_sub(1) & 31)).wrapping_sub(1) as f32 }
    } else if w >= 32 {
        4294967295.0f32
    } else {
        ((1u32 << (w & 31)) - 1) as f32
    };
    let mask = if w >= 32 { u32::MAX } else { (1u32 << w) - 1 };
    let class = match ty {
        0 | 1 => 0,
        2 | 3 => 1,
        4 | 5 => 2,
        _ => 3,
    };
    let sh = if signed { 32u32.wrapping_sub(w) & 31 } else { 0 };
    let small = class == 3 && w != 32 && w != 16;
    let half_shift = if small { 15u32.wrapping_sub(w) & 31 } else { 0 };
    let absent = match c {
        _ if c < n => 0,
        3 if ty == 4 || ty == 5 => 1,
        3 => 0x3F80_0000,
        _ => 0,
    };
    let x = off | w << 8 | class << 14 | sh << 16 | half_shift << 21 | ((c >= n) as u32) << 26 | ((w == 32) as u32) << 27 | (small as u32) << 28 | (signed as u32) << 29;
    [x, max.to_bits(), mask, absent]
}

/// A destination register (pair).
#[derive(Clone)]
enum Dst {
    V(u64),
    S(u64),
    Null,
}

/// Decode `OPR_HWREG` (`SIMM16` of `s_setreg*`): `(id, offset, width)`.
/// `id == 1` is `HW_REG_MODE`, where `[1:0]` is `FP_ROUND_MODE_SP` (f32) and `[3:2]` is
/// `FP_ROUND_MODE_DP` (f64 and f16).
fn decode_hwreg(simm16: u16) -> (u32, u32, u32) {
    let id = (simm16 & 0x3F) as u32;
    let offset = ((simm16 >> 6) & 0x1F) as u32;
    let width = (((simm16 >> 11) & 0x1F) + 1) as u32;
    (id, offset, width)
}

/// Bits of `MODE[1:0]` (sp) and `MODE[3:2]` (dp/f16) touched by a `s_setreg*` `SIMM16`.
/// Returns `(sp_mask, dp_mask)` (each 2 bits) and `offset`. Non-`MODE` registers return `(0, 0, 0)`.
fn hwreg_mode_round_masks(simm16: u16) -> (u32, u32, u32) {
    let (id, offset, width) = decode_hwreg(simm16);
    if id != 1 {
        return (0, 0, 0);
    }
    let covers = |b: u32| b >= offset && b < offset + width;
    let sp = (covers(0) as u32) | ((covers(1) as u32) << 1);
    let dp = (covers(2) as u32) | ((covers(3) as u32) << 1);
    (sp, dp, offset)
}

/// Immediate value written to `MODE[base +: 2]` (masked to `mask`) by `s_setreg_imm32_b32`.
fn hwreg_imm_field(imm: u32, offset: u32, base: u32, mask: u32) -> u32 {
    let mut v = 0u32;
    if mask & 1 != 0 {
        v |= (imm >> (base - offset)) & 1;
    }
    if mask & 2 != 0 {
        v |= ((imm >> (base + 1 - offset)) & 1) << 1;
    }
    v
}

/// Instructions whose f16 output rounding obeys `MODE[3:2]` (`FP_ROUND_MODE_DP`).
fn is_f16_rounded_op(name: &str) -> bool {
    matches!(
        name,
        "v_interp_p2_f16"
            | "v_cvt_f16_f32"
            | "v_fma_mixlo_f16"
            | "v_fma_mixhi_f16"
            | "v_pk_add_f16"
            | "v_pk_mul_f16"
            | "v_pk_fma_f16"
            | "v_pk_fmac_f16"
            | "v_pk_min_f16"
            | "v_pk_max_f16"
            | "v_add_f16"
            | "v_sub_f16"
            | "v_subrev_f16"
            | "v_mul_f16"
            | "v_min_f16"
            | "v_max_f16"
            | "v_fma_f16"
            | "v_med3_f16"
            | "v_min3_f16"
            | "v_max3_f16"
            | "v_frexp_mant_f16"
            | "v_mad_f16"
            | "v_fmac_f16"
            | "v_fmamk_f16"
            | "v_fmaak_f16"
            | "v_ldexp_f16"
            | "v_rcp_f16"
            | "v_rsq_f16"
            | "v_sqrt_f16"
            | "v_log_f16"
            | "v_exp_f16"
            | "v_sin_f16"
            | "v_cos_f16"
            | "v_fract_f16"
            | "v_floor_f16"
            | "v_ceil_f16"
            | "v_trunc_f16"
            | "v_rndne_f16"
            | "v_cvt_f16_u16"
            | "v_cvt_f16_i16"
    )
}

/// Instructions whose f64 rounding obeys `MODE[3:2]` (`FP_ROUND_MODE_DP`).
fn is_f64_rounded_op(name: &str) -> bool {
    name.contains("_f64")
        && !name.starts_with("v_cmp_")
        && !name.starts_with("v_cmpx_")
        && !matches!(name, "v_cvt_f32_f64" | "v_cvt_i32_f64" | "v_cvt_u32_f64" | "v_frexp_exp_i32_f64")
}

/// Round an exact binary32 input in the selected RDNA mode. Legacy `f32tof16`
/// uses round-toward-zero. The default RDNA mode is round-to-nearest-even.
fn to_f16_expr(dynamic_rm: bool, e: &str) -> String {
    let rm = if dynamic_rm { "xcl_fp16_rm" } else { "0u" };
    format!("f32_to_f16_rm({e}, {rm})")
}

#[cfg(test)]
thread_local! {
    /// tests: the lane reads of the earlier form (`XCL_RECOMP_NO_QUAD_READS`) on this thread
    pub(super) static NO_QUAD_READS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn quad_reads() -> bool {
    #[cfg(test)]
    if NO_QUAD_READS.get() {
        return false;
    }
    std::env::var_os("XCL_RECOMP_NO_QUAD_READS").is_none()
}

#[cfg(test)]
thread_local! {
    /// tests: loads without page groups (`XCL_RECOMP_NO_PAGE_GROUPS`) on this thread
    pub(super) static NO_PAGE_GROUPS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn page_groups() -> bool {
    #[cfg(test)]
    if NO_PAGE_GROUPS.get() {
        return false;
    }
    std::env::var_os("XCL_RECOMP_NO_PAGE_GROUPS").is_none()
}

#[cfg(test)]
thread_local! {
    /// tests: the group accessors and `ld_raw` of the earlier form (`XCL_RECOMP_NO_ACCESSOR_SHRINK`)
    /// on this thread
    pub(super) static NO_ACCESSOR_SHRINK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
thread_local! {
    /// tests: outlined memory functions in every program (true) or in none (false) on this thread
    pub(super) static OUTLINE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
thread_local! {
    /// tests: the form of the outlined functions on this thread (`outline_statics`, `outline_atomics`)
    pub(super) static OUTLINE_FORM: std::cell::Cell<Option<(bool, OutlineAtomics)>> = const { std::cell::Cell::new(None) };
}

/// The atomics `outlined` keeps out of line (`XCL_RECOMP_OUTLINE_ATOMICS=all|add|none`): every
/// one, the adds alone, or none (the others are inlined at their calls, as in a plain program).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum OutlineAtomics {
    All,
    Add,
    None,
}

#[cfg(test)]
thread_local! {
    /// tests: `outline_flat` on this thread
    pub(super) static OUTLINE_FLAT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

const OUTLINE_STATICS_DEFAULT: bool = true;
const OUTLINE_FLAT_DEFAULT: bool = false;
const OUTLINE_ATOMICS_DEFAULT: OutlineAtomics = OutlineAtomics::All;

/// The statics an outlined function hands its results back through (`outline_statics`), by type
/// and position among the function's results.
pub(super) const OUTLINE_RESULT_STATICS: &str = "static uint xcl_ret_uint_0;\nstatic uint xcl_ret_uint_1;\nstatic uint xcl_ret_uint_2;\nstatic uint xcl_ret_uint_3;\nstatic uint64_t xcl_ret_uint64_t_0;\nstatic int xcl_ret_int_0;\nstatic int64_t xcl_ret_int64_t_0;\n";

/// `XCL_RECOMP_OUTLINE_RESULTS=static|out`: an outlined function hands its results back through
/// statics (`OUTLINE_RESULT_STATICS`, the default) or through `out` parameters. An `out` parameter of a function
/// DXIL keeps is a pointer, so its caller keeps a stack slot for every result of every call (1,342
/// in one title program of 866 calls); a static is one per-thread word however many calls there are.
pub(super) fn outline_statics() -> bool {
    #[cfg(test)]
    if let Some((statics, _)) = OUTLINE_FORM.get() {
        return statics;
    }
    match std::env::var("XCL_RECOMP_OUTLINE_RESULTS").ok().as_deref().map(str::trim) {
        Some("static") => true,
        Some("out") => false,
        _ => OUTLINE_STATICS_DEFAULT,
    }
}

/// `XCL_RECOMP_OUTLINE_NESTED=flat|keep`: flat, a kept function calls the text of the functions it
/// uses (`name_i`, inlined into it) and never a kept one; keep, `xcl_loadx4` calls the kept
/// `xcl_mLoad` once a dword when its four are not in one 64 KiB block.
pub(super) fn outline_flat() -> bool {
    #[cfg(test)]
    if let Some(flat) = OUTLINE_FLAT.get() {
        return flat;
    }
    match std::env::var("XCL_RECOMP_OUTLINE_NESTED").ok().as_deref().map(str::trim) {
        Some("flat") => true,
        Some("keep") => false,
        _ => OUTLINE_FLAT_DEFAULT,
    }
}

pub(super) fn outline_atomics() -> OutlineAtomics {
    #[cfg(test)]
    if let Some((_, atomics)) = OUTLINE_FORM.get() {
        return atomics;
    }
    match std::env::var("XCL_RECOMP_OUTLINE_ATOMICS").ok().as_deref().map(str::trim) {
        Some("all") => OutlineAtomics::All,
        Some("add") => OutlineAtomics::Add,
        Some("none") => OutlineAtomics::None,
        _ => OUTLINE_ATOMICS_DEFAULT,
    }
}

/// Guest instructions from which a compute program gets its memory functions outlined
/// (`outlined`): 1024, or `XCL_RECOMP_OUTLINE_MIN_INSTS`; never with `XCL_RECOMP_NO_OUTLINE`. A
/// run's build of a console program outlines such a program only when it is over the outline
/// budget without calls (`pso::outline_budget`).
fn outline_from(insts: usize) -> bool {
    #[cfg(test)]
    if let Some(on) = OUTLINE.get() {
        return on;
    }
    if std::env::var_os("XCL_RECOMP_NO_OUTLINE").is_some() {
        return false;
    }
    // AMD's D3D12 shader compiler (`amdxc64.dll`) fails with `Unknown pointer operation
    // encountered during ParseAddress` / `0x887a0020` on DXC-compiled `[noinline]` outlined
    // memory functions, unless `XCL_RECOMP_OUTLINE_MIN_INSTS` explicitly forces outlining.
    if super::pso::is_amd() && std::env::var_os("XCL_RECOMP_OUTLINE_MIN_INSTS").is_none() {
        static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
            crate::xlog_info!("Recompiler: shader outlining is off on AMD (the driver rejects outlined compute programs; XCL_RECOMP_OUTLINE_MIN_INSTS overrides)");
        }
        return false;
    }
    insts >= std::env::var("XCL_RECOMP_OUTLINE_MIN_INSTS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1024)
}

/// `src` with each function `pick` names kept out of line: DXC inlines every call of a plain
/// function, so a program's every memory access carried the whole accessor (window test, page
/// walk, page-crossing path). The function's text stays as `name_i`; `[noinline] name_n` calls it
/// with scalar parameters and `out` results (what a function DXIL keeps may take); `name` calls
/// that, so no call site changes. With `outline_statics` the kept function is `name_r`, takes no
/// `out` parameter and leaves every result in a static its caller reads at once (the caller declares
/// `OUTLINE_RESULT_STATICS` before the text). The direct DXIL backend inlines all the same, so DXC
/// compiles such a program (`dxc::compile_direct`).
pub(super) fn outlined(src: &str, pick: &dyn Fn(&str) -> bool) -> String {
    const TYPES: [(&str, usize); 8] = [("void", 0), ("uint", 1), ("uint2", 2), ("uint3", 3), ("uint4", 4), ("uint64_t", 1), ("int", 1), ("int64_t", 1)];
    const XYZW: [&str; 4] = ["x", "y", "z", "w"];
    let width = |t: &str| TYPES.iter().find(|(n, _)| *n == t).map(|&(_, k)| k);
    let mut out = String::with_capacity(src.len() * 3 / 2);
    // the functions kept so far, for `outline_flat`
    let (flat, mut kept) = (outline_flat(), Vec::<&str>::new());
    let mut i = 0;
    while i < src.len() {
        let line_end = src[i..].find('\n').map_or(src.len(), |k| i + k + 1);
        let line = &src[i..line_end];
        let def = (|| {
            let (ret, rest) = line.split_once(' ')?;
            let k = width(ret)?;
            let (name, rest) = rest.split_once('(')?;
            let (params, rest) = rest.split_once(')')?;
            (rest.starts_with(" {") && pick(name)).then_some(())?;
            let (mut sig, mut args, mut back) = (Vec::new(), Vec::new(), Vec::new());
            // the same without the results: what `name_r` takes, and everything it hands back
            let (mut ins_sig, mut ins_args, mut outs) = (Vec::new(), Vec::new(), Vec::new());
            for p in params.split(',').map(str::trim).filter(|p| !p.is_empty()) {
                let (is_out, p) = p.strip_prefix("out ").map_or((false, p), |p| (true, p));
                let (ty, n) = p.split_once(' ')?;
                match (width(ty)?, is_out) {
                    (0, _) | (2.., true) => return None,
                    (1, _) => {
                        sig.push(if is_out { format!("out {ty} {n}") } else { format!("{ty} {n}") });
                        args.push(n.to_string());
                        back.push(n.to_string());
                        if is_out {
                            outs.push((ty.to_string(), n.to_string()));
                        } else {
                            ins_sig.push(format!("{ty} {n}"));
                            ins_args.push(n.to_string());
                        }
                    }
                    (w, false) => {
                        ins_sig.extend((0..w).map(|c| format!("uint {n}{c}")));
                        ins_args.extend((0..w).map(|c| format!("{n}.{}", XYZW[c])));
                        sig.extend((0..w).map(|c| format!("uint {n}{c}")));
                        args.extend((0..w).map(|c| format!("{n}.{}", XYZW[c])));
                        back.push(format!("{ty}({})", (0..w).map(|c| format!("{n}{c}")).collect::<Vec<_>>().join(", ")));
                    }
                }
            }
            let results: Vec<String> = (0..k).map(|c| format!("xr{c}")).collect();
            let scalar = if k == 1 { ret } else { "uint" };
            sig.extend(results.iter().map(|r| format!("out {scalar} {r}")));
            args.extend(results.iter().cloned());
            let call = format!("{name}_i({})", back.join(", "));
            let (inner, outer) = match k {
                0 => (format!("{call};"), format!("{name}_n({});", args.join(", "))),
                1 => (format!("xr0 = {call};"), format!("{ret} xr0; {name}_n({}); return xr0;", args.join(", "))),
                _ => (
                    format!("{ret} xr = {call}; {}", (0..k).map(|c| format!("xr{c} = xr.{};", XYZW[c])).collect::<Vec<_>>().join(" ")),
                    format!("uint {}; {name}_n({}); return {ret}({});", results.join(", "), args.join(", "), results.join(", ")),
                ),
            };
            let head = format!("{ret} {name}_i({params})");
            outs.extend(results.iter().map(|r| (scalar.to_string(), r.clone())));
            let slot = |j: usize, ty: &str| format!("xcl_ret_{ty}_{j}");
            // a function with a result no static is there for keeps its out parameters
            let tail = if outline_statics() && !outs.is_empty() && outs.iter().enumerate().all(|(j, (ty, _))| OUTLINE_RESULT_STATICS.contains(&format!("static {ty} {};", slot(j, ty)))) {
                let each = |f: &dyn Fn(usize, &str, &str) -> String| outs.iter().enumerate().map(|(j, (ty, n))| f(j, ty, n)).collect::<Vec<_>>().join(" ");
                let (locals, give, take) = (each(&|_, ty, n| format!("{ty} {n};")), each(&|j, ty, n| format!("{} = {n};", slot(j, ty))), each(&|j, ty, n| format!("{n} = {};", slot(j, ty))));
                let (inner, outer) = match k {
                    0 => (format!("{call};"), format!("{name}_r({}); {take}", ins_args.join(", "))),
                    1 => (format!("xr0 = {call};"), format!("{ret} xr0; {name}_r({}); {take} return xr0;", ins_args.join(", "))),
                    _ => (
                        format!("{ret} xr = {call}; {}", (0..k).map(|c| format!("xr{c} = xr.{};", XYZW[c])).collect::<Vec<_>>().join(" ")),
                        format!("uint {}; {name}_r({}); {take} return {ret}({});", results.join(", "), ins_args.join(", "), results.join(", ")),
                    ),
                };
                format!("\n[noinline] void {name}_r({}) {{ {locals} {inner} {give} }}\n{ret} {name}({params}) {{ {outer} }}", ins_sig.join(", "))
            } else {
                format!("\n[noinline] void {name}_n({}) {{ {inner} }}\n{ret} {name}({params}) {{ {outer} }}", sig.join(", "))
            };
            Some((head, tail, i + line.find(") {")? + 1, name))
        })();
        let Some((head, tail, body, name)) = def else {
            out.push_str(line);
            i = line_end;
            continue;
        };
        let mut depth = 0;
        let mut end = src.len();
        for (j, c) in src[body..].char_indices() {
            match c {
                '{' => depth += 1,
                '}' if depth == 1 => {
                    end = body + j + 1;
                    break;
                }
                '}' => depth -= 1,
                _ => {}
            }
        }
        out.push_str(&head);
        if flat {
            // a call of a kept function becomes a call of its text
            let (ident, mut rest) = (|c: char| c.is_ascii_alphanumeric() || c == '_', &src[body..end]);
            while let Some(at) = rest.find(ident) {
                let to = rest[at..].find(|c| !ident(c)).map_or(rest.len(), |k| at + k);
                out.push_str(&rest[..to]);
                if rest[to..].starts_with('(') && kept.contains(&&rest[at..to]) {
                    out.push_str("_i");
                }
                rest = &rest[to..];
            }
            out.push_str(rest);
        } else {
            out.push_str(&src[body..end]);
        }
        kept.push(name);
        out.push_str(&tail);
        i = end;
    }
    out
}

/// The accessors `outlined` keeps out of line: every access of a memory window (`xcl_m`, `xcl_v`,
/// `xcl_loadx4`) and a group's page resolutions.
fn outlined_accessor(name: &str) -> bool {
    name.starts_with("xcl_loadx4") || name == "xcl_group_pages"
        || ["xcl_m", "xcl_v"].iter().any(|p| {
            name.strip_prefix(p).is_some_and(|n| {
                ["Load", "Store", "_cachedLoad"].iter().any(|k| n.starts_with(k))
                    || match outline_atomics() {
                        OutlineAtomics::All => n.starts_with("Interlocked"),
                        OutlineAtomics::Add => n.starts_with("InterlockedAdd"),
                        OutlineAtomics::None => false,
                    }
            })
        })
}

fn accessor_shrink() -> bool {
    #[cfg(test)]
    if NO_ACCESSOR_SHRINK.get() {
        return false;
    }
    std::env::var_os("XCL_RECOMP_NO_ACCESSOR_SHRINK").is_none()
}

#[cfg(test)]
thread_local! {
    /// tests: the page resolution and the accessors of the earlier form
    /// (`XCL_RECOMP_NO_COMPACT_ACCESS`) on this thread
    pub(super) static NO_COMPACT_ACCESS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The accessors of several windows in their compact form (`compact_accessors`). The direct
/// backend inlines an accessor at every access, so the world's compute programs carried the page
/// walk and both load paths some thousands of times each: megabytes of DXIL the driver did not
/// finish compiling. The compact form computes the same views and offsets with one resolution
/// and one load site per accessor. `XCL_RECOMP_NO_COMPACT_ACCESS`: the earlier text, byte for
/// byte. The four-address group load of the compact form is that of `accessor_shrink`, so
/// without the shrink the earlier form stays too.
fn compact_access() -> bool {
    #[cfg(test)]
    if NO_COMPACT_ACCESS.get() {
        return false;
    }
    accessor_shrink() && std::env::var_os("XCL_RECOMP_NO_COMPACT_ACCESS").is_none()
}

#[cfg(test)]
thread_local! {
    /// tests: a load of 8 or 16 dwords as a call for every four (`XCL_RECOMP_NO_LOAD_LOOP`) on
    /// this thread
    pub(super) static NO_LOAD_LOOP: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// A load of 8 or 16 dwords (`s_buffer_load_dwordx8` / `x16`, `s_load_dwordx8` / `x16`) reads
/// four dwords a call, and the direct backend inlines every call: one program of the world is 236
/// loads of 16 dwords, 944 copies of the four-address load. With several windows the calls of a
/// load are one call in a loop of 2 or 4 turns, with the addresses and the results they had.
/// `XCL_RECOMP_NO_LOAD_LOOP`: a call for every four dwords, as before. It is a part of the
/// compact form, so `XCL_RECOMP_NO_COMPACT_ACCESS` turns it off too. A program with outlined
/// accessors (`Em::outline`) keeps its calls: there a call is all a load costs at its place,
/// and the loop around it only adds to that.
fn load_loop() -> bool {
    #[cfg(test)]
    if NO_LOAD_LOOP.get() {
        return false;
    }
    compact_access() && std::env::var_os("XCL_RECOMP_NO_LOAD_LOOP").is_none()
}

#[cfg(test)]
thread_local! {
    /// tests: a group's loads through `xcl_group_at` (`XCL_RECOMP_NO_GROUP_FOLD`) on this thread
    pub(super) static NO_GROUP_FOLD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// A load of a page group lies at a constant offset from the group's anchor, so its page is the
/// anchor's or the next by one add, and whether a page is read through the window's own view
/// (the direct test) is the same for every load of the group. With the fold a group's
/// declaration settles both for its two pages (`Fold`), and a load is a select between them and
/// its read (`LoadS`, `Load4S`, `Load4X`): no address arithmetic in 64 bits, no direct test and
/// no `xcl_group_at` at the load. One program of the world has 1,035 such loads at 79 to 134
/// instructions each. `XCL_RECOMP_NO_GROUP_FOLD`: the loads of the compact form before the fold.
/// It is a part of the compact form, so `XCL_RECOMP_NO_COMPACT_ACCESS` turns it off too. A
/// program with outlined accessors (`Em::outline`) is left as it was: its loads are calls, and
/// the fold would only add its own code to each group.
pub(super) fn group_fold() -> bool {
    #[cfg(test)]
    if NO_GROUP_FOLD.get() {
        return false;
    }
    compact_access() && std::env::var_os("XCL_RECOMP_NO_GROUP_FOLD").is_none()
}

#[cfg(test)]
thread_local! {
    /// tests: a four-address load opens its group at once (`XCL_RECOMP_NO_LONE_LOADS`) on this
    /// thread
    pub(super) static NO_LONE_LOADS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// A four-address load (`xcl_loadx4`: two to four dwords of a buffer load) that is alone on its
/// base keeps its accessor, and its group is declared when a second load joins it, like any other
/// load's. It used to declare its group at once, from when the load was a call for each address;
/// since the compact form it is one call with one resolution, and a group for it alone is a second
/// one: 482 of the 567 groups a world shader still declares had this one load, each about 130
/// instructions more than the load alone, or a call more where the accessors are outlined.
/// `XCL_RECOMP_NO_LONE_LOADS`: such a load opens its group at once, as before. It is a part of the
/// compact form, so `XCL_RECOMP_NO_COMPACT_ACCESS` turns it off too.
pub(super) fn lone_loads() -> bool {
    #[cfg(test)]
    if NO_LONE_LOADS.get() {
        return false;
    }
    compact_access() && std::env::var_os("XCL_RECOMP_NO_LONE_LOADS").is_none()
}

#[cfg(test)]
thread_local! {
    /// tests: every page group ends with its block (`XCL_RECOMP_NO_KEPT_PAGES`) on this thread
    pub(super) static NO_KEPT_PAGES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The page resolution of a scalar load's base is kept across the blocks of a compute program
/// with several windows while the base's registers are unwritten (`kept_pages`), where a group
/// resolved it again in every block: a world shader reads its descriptor table through two
/// registers it writes a dozen times, in several hundred blocks. `XCL_RECOMP_NO_KEPT_PAGES`: every
/// group ends with its block, as before. It is a part of the compact form, so
/// `XCL_RECOMP_NO_COMPACT_ACCESS` turns it off too.
pub(super) fn keep_pages() -> bool {
    #[cfg(test)]
    if NO_KEPT_PAGES.get() {
        return false;
    }
    compact_access() && std::env::var_os("XCL_RECOMP_NO_KEPT_PAGES").is_none()
}

/// A program with outlined accessors (`Em::outline`) keeps pages as well: a kept load is one call
/// that walks no page, and the groups' resolutions in each block go, but its call passes the
/// pages, which made the world shaders 1 % larger for 3 % fewer calls.
/// `XCL_RECOMP_NO_KEPT_PAGES_OUTLINED`: such a program keeps none.
fn keep_pages_outlined() -> bool {
    std::env::var_os("XCL_RECOMP_NO_KEPT_PAGES_OUTLINED").is_none()
}

#[cfg(test)]
thread_local! {
    /// tests: the translation that follows a plan finds that no text can follow any of the
    /// plan's writes (`kept_pages::Record::closed`), on this thread
    pub(super) static KEPT_WRITES_CLOSE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
thread_local! {
    /// tests: the split wave64 form without its LDS order (`XCL_X_LDS_ORDER=0`) on this thread
    pub(super) static NO_LDS_ORDER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
thread_local! {
    /// tests: the earlier 10-bit primitive index fields (`XCL_RECOMP_NO_PRIM9`) on this thread
    pub(super) static NO_PRIM9: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `exp prim` words hold 9-bit vertex indices (`prim_indices`; off: `XCL_RECOMP_NO_PRIM9`,
/// the earlier 10-bit fields).
fn prim9() -> bool {
    #[cfg(test)]
    if NO_PRIM9.get() {
        return false;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("XCL_RECOMP_NO_PRIM9").is_none())
}

/// The three vertex indices of the primitive word `p` (an `exp prim` export, or a record's
/// word of one) as a `uint3`. RDNA2 packs 9-bit indices at [8:0], [18:10] and [28:20], with
/// per-edge flags at bits 9, 19 and 29 and null_prim at 31 (ivall/xcl 3eab40a4): a 10-bit
/// field reads an index whose edge flag is set as index + 512.
fn prim_indices(p: &str) -> String {
    let m = if prim9() { "0x1FFu" } else { "0x3FFu" };
    format!("uint3({p} & {m}, ({p} >> 10) & {m}, ({p} >> 20) & {m})")
}

/// The record word of the GS strip triangle `t` (`xcl_tri`: three 10-bit indices of the
/// lane's own vertices) whose vertices start at `xcl_vb` in a record of `maxv` vertices: a
/// primitive word as `prim_indices` reads it. A vertex at or past `maxv` (at most 256, so
/// every index fits 9 bits) has no place in the record, and the word is null (bit 31) – the
/// sums at 512 and over would otherwise read as other vertices of the record.
/// `XCL_RECOMP_NO_PRIM9`: the earlier 10-bit sums.
fn gs_record_prim(maxv: u32) -> String {
    let sums = "((t & 0x3FFu) + xcl_vb) | ((((t >> 10) & 0x3FFu) + xcl_vb) << 10) | ((((t >> 20) & 0x3FFu) + xcl_vb) << 20)";
    if !prim9() {
        return sums.to_string();
    }
    format!("select(any(uint3(t & 0x3FFu, (t >> 10) & 0x3FFu, (t >> 20) & 0x3FFu) + xcl_vb >= {maxv}u), 0x80000000u, {sums})")
}

/// How a group barrier may be written: the group's own (no branch spans it, so every wave of the
/// group arrives), the early-exit-safe `xcl_s_barrier` (a wave may leave before it), or not at all.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Barrier {
    Group,
    Safe,
    Refused,
}

/// The form a group barrier takes: `converges` (`Em::group_sync_converges`: no branch spans it),
/// `safe` (the program's prelude carries `xcl_s_barrier`), and `uniformity`
/// (`barrier_uniformity`: an unproven barrier is refused rather than written).
pub(super) fn barrier_form(converges: bool, safe: bool, uniformity: bool) -> Barrier {
    if converges {
        Barrier::Group
    } else if safe {
        Barrier::Safe
    } else if uniformity {
        Barrier::Refused
    } else {
        Barrier::Group
    }
}

/// Whether a group barrier not every wave of the group reaches is refused. `XCL_BARRIER_UNIFORMITY=0`
/// writes it anyway, for a bisect: it hangs where a wave of the group stays alive without reaching
/// the barrier.
fn barrier_uniformity() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("XCL_BARRIER_UNIFORMITY").is_ok_and(|v| v.trim() == "0"))
}

impl Em {
    pub fn new(opt: Options) -> Self {
        let carry_check = opt.mem_windows > 1 && std::env::var("XCL_DS_VALIDATE").is_ok_and(|v| v != "0");
        let force_spin = opt.split_wave64 && std::env::var("XCL_WAVE64_SPIN").is_ok_and(|v| v.trim() != "0");
        // (the mode's, until `emit_program` gives the program's)
        let loop_budget = super::loop_budget(&[], &opt.mode);
        Em {
            opt,
            material_gate: super::pso::material_gate::current(),
            out: String::new(),
            indent: 1,
            comments: std::env::var_os("XCL_HLSL_COMMENTS").is_some(),
            carry_check,
            lane_window: false,
            sgprs: BTreeSet::new(),
            vgprs: BTreeSet::new(),
            unsupported: BTreeMap::new(),
            unsupported_why: BTreeMap::new(),
            ignored: BTreeMap::new(),
            tmp: 0,
            dpp_enable: None,
            ps_modes: BTreeMap::new(),
            ps_done: false,
            uses_lds: false,
            lds_start: Vec::new(),
            // xsemu: from xcl-dev/xcl nvidia-dev 9b455a1a,67a08dbe crates/xcl/src/gpu/recomp/emit.rs
            writes_lds: false,
            uses_scratch: false,
            x64_words: 1,
            x64_whole_live: BTreeMap::new(),
            exec_full: BTreeSet::new(),
            full: false,
            loose: BTreeMap::new(),
            cur_loose: Vec::new(),
            quad_reads: quad_reads(),
            upper: None,
            upper_reduce: Default::default(),
            cur_pc: 0,
            code_loads: false,
            static_ss: BTreeMap::new(),
            static_used: Vec::new(),
            max_vgpr: 0,
            has_f16_round_op: false,
            fmt_regs: BTreeSet::new(),
            has_f64_round_op: false,
            dynamic_f16_rm: false,
            safe_barrier: false,
            psvs: None,
            mem_coherence: MemCoherence::Plain,
            plain_load: false,
            mesh_export_barriers: false,
            group_sync_edges: Vec::new(),
            group_sync_end: None,
            group_sync_indirect: false,
            packed_mask: None,
            packed_cross_lane_write: None,
            mesh_memory_barrier: false,
            mesh_divergent_lds: false,
            force_spin,
            since_tick: 0,
            page_groups: page_groups(),
            groups: Vec::new(),
            kept: Default::default(),
            kept_record: None,
            blocks_ended: 0,
            outline: false,
            outline_candidate: false,
            loop_budget,
        }
    }

    /// Hardware wave count for Compute / Mesh threadgroups (`None` for other stages).
    fn compute_or_mesh_hw_waves(&self) -> Option<u32> {
        let threads = match &self.opt.mode {
            Mode::Compute(cs) => cs.threads.iter().product::<u32>(),
            Mode::Mesh(ms) => ms.threads,
            _ => return None,
        };
        let hw_lanes = if self.x64() || !self.opt.wave64 { 32 } else { 64 };
        Some(threads.div_ceil(hw_lanes).max(1))
    }

    /// Pre-scan the program for f16/f64 rounding-sensitive ops, non-default `MODE[3:2]` writes,
    /// and multi-warp `s_barrier` usage and convergence.
    pub fn configure_round_modes(&mut self, insts: &[Decoded], stop_at_endpgm: bool) {
        let mut writes_nonzero_dp = false;
        let mut reads_dp = false;
        let mesh = matches!(self.opt.mode, Mode::Mesh(_));
        let compute = matches!(self.opt.mode, Mode::Compute(_));
        self.outline_candidate = compute && self.opt.mem_windows > 1 && outline_from(insts.len());
        self.outline = self.outline_candidate && !self.opt.no_outline;
        if let Mode::Compute(cs) = &self.opt.mode {
            let inputs = self.opt.compute_per_access_coherence.then_some(cs.user_sgprs);
            self.mem_coherence = mem_coherence(insts, inputs);
        }
        let mut has_s_barrier = false;
        let mut barriers = Vec::new();
        let mut branches = Vec::new();
        let mut endpgm = None;
        let mut indirect = false;
        let mut memory_writes = false;
        let mut lds_sites = Vec::new();
        for d in insts {
            let name = d.inst.name.to_ascii_lowercase();
            let ends = matches!(name.as_str(), "s_endpgm" | "s_endpgm_saved" | "s_endpgm_ordered_ps_done");
            if stop_at_endpgm && ends {
                break;
            }
            if name == "s_barrier" {
                has_s_barrier = true;
                if mesh || compute {
                    barriers.push(d.pc);
                }
            }
            if mesh {
                if is_lds(name.as_str()) {
                    lds_sites.push(d.pc);
                } else {
                    memory_writes |= name.contains("_store") || name.contains("_atomic") || name.starts_with("s_dcache_");
                }
            }
            if mesh || compute {
                if ends {
                    endpgm.get_or_insert(d.pc);
                }
                match d.far_target.or_else(|| rdna2::branch_target(d)) {
                    Some(t) => branches.push((d.pc, t)),
                    None => indirect |= matches!(name.as_str(), "s_setpc_b64" | "s_swappc_b64")
                        || (compute && !ends && d.inst.flags & rdna2::F_TERMINATOR != 0),
                }
            }
            if is_f16_rounded_op(&name) {
                self.has_f16_round_op = true;
            }
            if is_f64_rounded_op(&name) {
                self.has_f64_round_op = true;
            }
            match name.as_str() {
                "s_round_mode" => {
                    let simm = rdna2::field_value(d.enc, &d.words, "SIMM16").unwrap_or(0) as u16;
                    if (simm >> 2) & 3 != 0 {
                        writes_nonzero_dp = true;
                    }
                }
                "s_setreg_imm32_b32" => {
                    let simm = rdna2::field_value(d.enc, &d.words, "SIMM16").unwrap_or(0) as u16;
                    let (_, dp_mask, off) = hwreg_mode_round_masks(simm);
                    if dp_mask != 0 && hwreg_imm_field(d.literal.unwrap_or(0), off, 2, dp_mask) != 0 {
                        writes_nonzero_dp = true;
                    }
                }
                "s_setreg_b32" => {
                    let simm = rdna2::field_value(d.enc, &d.words, "SIMM16").unwrap_or(0) as u16;
                    let (_, dp_mask, _) = hwreg_mode_round_masks(simm);
                    if dp_mask != 0 {
                        writes_nonzero_dp = true;
                    }
                }
                "s_getreg_b32" => {
                    let simm = rdna2::field_value(d.enc, &d.words, "SIMM16").unwrap_or(0) as u16;
                    let (id, offset, width) = decode_hwreg(simm);
                    reads_dp |= id == 1 && offset + width <= 4 && offset + width > 2;
                }
                _ => {}
            }
        }
        self.dynamic_f16_rm = writes_nonzero_dp && (self.has_f16_round_op || reads_dp) && !self.has_f64_round_op;
        self.group_sync_edges = branches;
        self.group_sync_end = endpgm;
        self.group_sync_indirect = indirect;
        self.mesh_export_barriers = mesh && self.opt.mesh_native.is_some() && !memory_writes;
        self.mesh_memory_barrier = self.opt.mesh_native.is_some() && has_s_barrier && memory_writes;
        self.mesh_divergent_lds = self.opt.mesh_native.is_some() && !lds_sites.is_empty()
            && lds_sites.iter().chain(&barriers).any(|&p| !self.group_sync_converges(p));
        let converged = (mesh || (compute && !self.x64())) && barriers.iter().all(|&p| self.group_sync_converges(p));
        self.safe_barrier = has_s_barrier && self.compute_or_mesh_hw_waves().is_some_and(|w| w > 1)
            && !self.mesh_export_barriers && !converged
            && (self.opt.mesh_native.is_some() || std::env::var("XCL_SAFE_BARRIER").map_or(true, |v| v.trim() != "0"));
    }

    fn group_sync_converges(&self, pc: u64) -> bool {
        !self.group_sync_indirect && self.group_sync_end.is_none_or(|end| pc < end)
            && self.group_sync_edges.iter().all(|&(a, b)| !(a < pc && pc < b || b <= a && b <= pc))
    }

    /// The line for a group barrier at `d`'s `pc`, at `site`: the group's own barrier where no
    /// branch spans the barrier, the early-exit-safe `xcl_s_barrier` where the prelude carries it,
    /// and otherwise the same barrier refused (`unsupported`: the program is not translated),
    /// because a `GroupMemoryBarrierWithGroupSync()` in control flow not every wave of the group
    /// reaches hangs the GPU: `bar.sync` waits for warps that never arrive, where the console's
    /// `S_BARRIER` never waits for a wave that has left. `XCL_BARRIER_UNIFORMITY=0` writes the
    /// unproven form anyway, for a bisect.
    fn barrier_line(&mut self, d: &Decoded, site: &'static str) -> &'static str {
        match barrier_form(self.group_sync_converges(d.pc), self.safe_barrier, barrier_uniformity()) {
            Barrier::Group => "GroupMemoryBarrierWithGroupSync();",
            Barrier::Safe => "xcl_s_barrier();",
            Barrier::Refused => {
                self.unsupported(
                    d,
                    &format!("{site}: a group barrier in control flow not every wave of the group reaches, and no early-exit-safe barrier is available (XCL_BARRIER_UNIFORMITY=0 writes it unproven)"),
                );
                "GroupMemoryBarrierWithGroupSync();"
            }
        }
    }

    /// A kernel-mode launch that is one hardware wave: the group is that wave, so a group barrier
    /// has nothing to wait for wherever in the program it sits.
    fn kernel_one_wave(&self) -> bool {
        matches!(self.opt.mode, Mode::Kernel) && !self.x64() && !(self.opt.hw_wave == 64 && !self.opt.wave64)
    }

    pub fn take(&mut self) -> String {
        self.groups.clear();
        self.blocks_ended += 1;
        std::mem::take(&mut self.out)
    }

    fn line(&mut self, s: &str) {
        if (!self.groups.is_empty() || self.kept_record.is_some()) && (s.matches('{').count() != s.matches('}').count() || s.trim_start().starts_with('}')) {
            self.groups.clear();
            self.blocks_ended += 1;
        }
        self.out.push_str(pad(self.indent));
        let packed_test;
        let test = if self.packed_wave() && s.contains("exec_") {
            packed_test = format!("{}; hi_xcl_on = {}", super::wave_pack::EXEC_LO, super::wave_pack::EXEC_HI);
            &packed_test
        } else {
            self.exec_test()
        };
        let s = track_exec(s, test);
        if self.lane_window {
            self.out.push_str(&lane_helpers(&s));
        } else {
            self.out.push_str(&s);
        }
        self.out.push('\n');
    }

    fn t(&mut self) -> String {
        self.tmp += 1;
        format!("t{}", self.tmp)
    }

    /// A wave64 program on a GPU with 32-lane waves only: each console wave runs as two
    /// hardware wave32 halves that exchange masks and lane values (`PRELUDE_X64`,
    /// docs/wave64-on-wave32.md).
    fn x64(&self) -> bool {
        self.opt.mesh_native.is_none() && !self.packed_compute() && !self.opt.lane_independent && self.opt.wave64 && self.opt.split_wave64 && matches!(self.opt.mode, Mode::Kernel | Mode::Compute(_) | Mode::Mesh(_) | Mode::Geometry(_))
    }

    /// A wave64 compute program as one console lane per host thread (`lane_independent`): the
    /// program as a wave of 64 copies of the thread runs it. A ballot is the thread's own vote
    /// for every lane, so a mask is all lanes or none and its tests (EXEC / VCC zero, the SCC of
    /// a mask operation, a compare with 0 or -1) are the thread's own; everything else is the
    /// 64-lane form's HLSL. No `WaveSize`, no wave intrinsic, no groupshared word.
    pub(super) fn lane_independent(&self) -> bool {
        self.opt.lane_independent
    }

    /// A compute program whose launch EXEC leaves out the lanes past a dispatch's thread limits
    /// (`Options::thread_limits`, io[`IO_THREAD_LIMIT`]).
    fn thread_limited(&self) -> bool {
        self.opt.thread_limits && matches!(self.opt.mode, Mode::Compute(_))
    }

    /// A compute program that runs a dispatch spread over x and y as the console's groups
    /// (`Options::group_spread`, io[`IO_GROUP_SPREAD`]).
    fn group_spread(&self) -> bool {
        self.opt.group_spread && matches!(self.opt.mode, Mode::Compute(_))
    }

    fn mesh_packed(&self) -> bool {
        self.opt.mesh_native.is_some() && self.opt.wave64 && self.x64_threads() > 32
    }

    /// A mesh group of more than one console wave as one host mesh shader
    /// (`Options::mesh_multi_wave`): the host group holds ceil(threads / 32) waves of 32, each a
    /// console wave.
    fn mesh_multi(&self) -> bool {
        let Mode::Mesh(ms) = &self.opt.mode else { return false };
        self.opt.mesh_native.is_some()
            && self.opt.mesh_multi_wave
            && super::pso::mesh_native_host_threads(ms.threads, self.opt.wave64).is_some_and(|(waves, _)| waves > 1)
    }

    pub(super) fn packed_compute(&self) -> bool {
        self.opt.wave64 && self.opt.split_wave64 && !self.opt.legacy_compute_wave64 && !self.opt.lane_independent && matches!(self.opt.mode, Mode::Compute(_))
    }

    fn packed_wave(&self) -> bool {
        self.packed_compute() || self.mesh_packed()
    }

    /// The program waits for other hardware waves by polling: the split form's counted meets
    /// (`XCL_X_SPIN`) and the counted `s_barrier` (`safe_barrier`). Such a program reports its
    /// progress (`xcl_tick`: every loop iteration, meet and barrier, and every `TICK_EVERY`
    /// instructions in between), which is what those waits give up by (`PRELUDE_TICK`). Every
    /// other program's HLSL has none of it.
    pub(super) fn waits(&self) -> bool {
        self.safe_barrier || (self.x64() && self.x64_spin())
    }

    /// The words of a 64-bit mask as a scalar test of it reads them (EXEC / VCC zero, the SCC
    /// of a mask operation). With counted meets a half can lose the other one (`xcl_x_dead`),
    /// whose bits in a mask saved before that never clear again: it then tests its own word
    /// alone (`xcl_x_klo` / `xcl_x_khi`), or a loop that runs while the mask has bits would
    /// spin until the loop budget is spent.
    fn mask_any(&self, lo: &str, hi: &str) -> String {
        if self.x64() && self.x64_spin() {
            format!("(({lo} & xcl_x_klo) | ({hi} & xcl_x_khi))")
        } else {
            format!("({lo} | {hi})")
        }
    }

    /// `ballot` of the program's wave (both halves' words in the split form).
    fn ballot_fn(&self) -> &'static str {
        if self.x64() {
            "xcl_x_ballot"
        } else {
            "ballot"
        }
    }

    /// Lane read whose source lane the ISA keeps in the reader's 32-lane half (DPP16, DPP8,
    /// ds_swizzle, v_permlane(x)16).
    fn rla_half_fn(&self) -> &'static str {
        if self.packed_wave() {
            "xcl_pack_half"
        } else if self.x64() {
            "xcl_x_rla_half"
        } else {
            "rla"
        }
    }

    /// A lane read whose source is quad lane `p[lane & 3]` of the reader's own quad, where
    /// `rla` would read it through quad reads anyway (a pixel shader's lanes, unpacked): the
    /// quad reads alone, without the wave reads and the helper-lane fix-up `rla` only needs
    /// for lanes of other quads. None elsewhere.
    fn quad_read(&mut self, v: &str, p: Option<[u32; 4]>) -> Option<String> {
        let p = p.filter(|_| self.quad_reads && matches!(self.opt.mode, Mode::Pixel(_)) && self.rla_half_fn() == "rla")?;
        Some(match p {
            [0, 1, 2, 3] => v.to_string(),
            [k, ..] if p.iter().all(|&x| x == k) => format!("QuadReadLaneAt({v}, {k}u)"),
            _ => {
                let t = self.t();
                let mut ks = p.to_vec();
                ks.sort_unstable();
                ks.dedup();
                for k in ks {
                    self.line(&format!("uint {t}_q{k} = QuadReadLaneAt({v}, {k}u);"));
                }
                let q = |i: usize| format!("{t}_q{}", p[i]);
                format!("select((lane_id & 2u) != 0u, select((lane_id & 1u) != 0u, {}, {}), select((lane_id & 1u) != 0u, {}, {}))", q(3), q(2), q(1), q(0))
            }
        })
    }

    /// The page group of a load at constant offset `imm` from the base `key` names (registers
    /// `sgprs`, `vgprs`), whose `calls` accessor calls read the bytes `[imm, imm + span)`, the
    /// first of them at `anchor_addr`. A load joins the group of its base when its bytes lie in
    /// the 64 KiB from the group's anchor on: at most that page and the next, both resolved once.
    /// A group is declared when a second load joins it (or a load of three calls opens it: a
    /// four-address load counted as three before `lone_loads`), so a lone load keeps its accessor.
    /// Before this load's calls.
    #[allow(clippy::too_many_arguments)]
    fn page_group(&mut self, key: String, sgprs: u128, vgprs: Vec<u64>, imm: i64, span: i64, anchor_addr: String, calls: usize) -> Option<usize> {
        if !self.page_groups || self.opt.mem_windows <= 1 || self.packed_wave() || self.code_loads {
            return None;
        }
        let keeps = !self.outline || keep_pages_outlined();
        if let Some(record) = self.kept_record.as_mut().filter(|_| keeps && vgprs.is_empty() && !self.lane_window && (key.starts_with("smem|") || key.starts_with("sbuf|"))) {
            record.sites.push(super::kept_pages::Site { pc: self.cur_pc, key: key.clone(), regs: sgprs, imm, span, block: self.blocks_ended });
        }
        if self.groups.iter().all(|g| g.key != key) {
            if let Some(&n) = self.kept.sites.get(&(self.cur_pc, key.clone())) {
                // a kept resolution: the group is declared for the whole program
                let anchor = self.kept.keys[n].1;
                self.groups.push(PageGroup { key, sgprs, vgprs, anchor, name: Some(format!("xcl_k{n}")), at: self.out.len(), indent: self.indent, anchor_addr, calls: Vec::new(), delta: imm - anchor, fold: group_fold() && !self.outline });
                return Some(self.groups.len() - 1);
            }
        }
        if let Some(i) = self.groups.iter().position(|g| g.key == key) {
            let delta = imm - self.groups[i].anchor;
            if delta >= 0 && delta % 4 == 0 && delta + span <= 65536 {
                self.groups[i].delta = delta;
                self.declare_group(i);
                return Some(i);
            }
            self.groups.remove(i);
        }
        if span > 65536 {
            return None;
        }
        self.groups.push(PageGroup { key, sgprs, vgprs, anchor: imm, name: None, at: self.out.len(), indent: self.indent, anchor_addr, calls: Vec::new(), delta: 0, fold: group_fold() && !self.outline });
        let i = self.groups.len() - 1;
        if calls >= 3 {
            self.declare_group(i);
        }
        Some(i)
    }

    /// Declare group `i`: its anchor and pages before the first load's calls, which then read
    /// through it.
    fn declare_group(&mut self, i: usize) {
        if self.groups[i].name.is_some() {
            return;
        }
        let g = self.t();
        let at = self.groups[i].at;
        let mut from = at;
        let fold = self.groups[i].fold;
        for (call, grouped, folded) in std::mem::take(&mut self.groups[i].calls) {
            let Some(k) = self.out[from..].find(&call) else { continue };
            // (the calls kept until now are those of the load that opened the group, at the anchor)
            let new = if fold { folded } else { grouped }.replace("{G}", &g);
            self.splice_out(from + k..from + k + call.len(), &new);
            from += k + new.len();
        }
        let pages = if fold {
            // the loads of a group are one instruction's kind, so the window is that of this one
            let family = if self.lane_window { "xcl_v" } else { "xcl_m" };
            format!("uint {g}_s = (uint){g}_g & 65535u, {g}_z = (uint){g}_g >> 16; uint4 {g}_r = {family}Fold({g}_g, xcl_group_pages({g}_g));")
        } else {
            format!("uint4 {g}_r = xcl_group_pages({g}_g);")
        };
        let decl = format!("{}uint64_t {g}_g = xcl_operand_va({}); {pages}\n", pad(self.groups[i].indent), self.groups[i].anchor_addr);
        self.splice_out(at..at, &decl);
        self.groups[i].name = Some(g);
    }

    /// Replace `range` of the output with `text`, moving the saved position of every group not
    /// declared yet that lies at or after the end of the range by the change in length.
    fn splice_out(&mut self, range: std::ops::Range<usize>, text: &str) {
        let end = range.end;
        let removed = range.len();
        self.out.replace_range(range, text);
        for g in self.groups.iter_mut().filter(|g| g.name.is_none() && g.at >= end) {
            g.at = g.at - removed + text.len();
        }
    }

    /// The accessor call `mem.{method}(addr)` of a load in group `g` (None: no group), whose
    /// first byte is `within` bytes from the first of its instruction's.
    fn group_call(&mut self, g: Option<usize>, method: &str, addr: &str, within: &str) -> String {
        let mem = if self.plain_load { "memc" } else { "mem" };
        let Some(group) = g.and_then(|i| self.groups.get_mut(i)) else { return format!("{mem}.{method}({addr})") };
        match &group.name {
            Some(n) if group.fold => format!("{mem}.{method}S({n}_s + {}u + {within}, {n}_r)", group.delta),
            Some(n) => format!("{mem}.{method}G({addr}, {n}_g, {n}_r)"),
            None => {
                group.calls.push((format!("{method}({addr})"), format!("{method}G({addr}, {{G}}_g, {{G}}_r)"), format!("{method}S({{G}}_s + {within}, {{G}}_r)")));
                format!("{mem}.{method}({addr})")
            }
        }
    }

    /// A four-address load (`xcl_loadx4`) whose addresses are each a constant offset below 16
    /// from the start of the bytes of group `g`'s load, or 0: through the group's pages.
    /// With the fold (`group_fold`) the addresses are the `dwords` dwords from `within` bytes
    /// after the first of the instruction's on, those of `taken` (a `bool4`) the ones whose
    /// result is taken (the others have address 0).
    fn loadx4(&mut self, g: Option<usize>, addrs: &str, dwords: usize, within: &str, taken: &str) -> String {
        let (cached, mem) = if self.plain_load { ("_cached", "memc") } else { ("", "mem") };
        let call = format!("xcl_loadx4{cached}({addrs})");
        let Some(group) = g.and_then(|i| self.groups.get_mut(i)) else { return call };
        match &group.name {
            Some(n) if group.fold => format!("{mem}.Load{dwords}X({n}_s + {}u + {within}, {n}_z, {n}_r, {taken})", group.delta),
            Some(n) => format!("xcl_loadx4G{cached}({addrs}, {n}_g, {n}_r)"),
            // alone on its base so far (`lone_loads`): the accessor, until a second load joins
            None => {
                group.calls.push((call.clone(), format!("xcl_loadx4G{cached}({addrs}, {{G}}_g, {{G}}_r)"), format!("{mem}.Load{dwords}X({{G}}_s + {within}, {{G}}_z, {{G}}_r, {taken})")));
                call
            }
        }
    }

    /// Resolve the kept group `n` (`kept_pages`) from its base registers as they are now: the
    /// lines of a load at the group's anchor up to its address, then the group's declaration.
    /// The address state of the accesses (`xcl_ea`, `xcl_origin`, `xcl_w`) is left as it was.
    fn keep_pages(&mut self, n: usize) {
        let (key, anchor) = self.kept.keys[n].clone();
        let part: Vec<&str> = key.splitn(4, '|').collect();
        let (t, k) = (self.t(), format!("xcl_k{n}"));
        let lane_window = std::mem::replace(&mut self.lane_window, false);
        self.line(&format!("uint64_t {t}_e = xcl_ea; uint {t}_o = xcl_origin, {t}_k = xcl_w;"));
        let addr = if part[0] == "smem" {
            let (hi, b, soff) = (part[1], part[2], part[3]);
            self.window_read(hi);
            self.line(&format!("xcl_ea = ((((uint64_t){hi}) << 32) | (uint64_t){b}) + (uint64_t)(int64_t)(int){} + (uint64_t){soff};", hex(anchor as u32)));
            format!("({b} + {} + {soff}) & ~3u", hex(anchor as u32))
        } else {
            let (d0, d1, soff) = (part[1], part[2], part[3]);
            self.line(&format!("uint64_t {t}_off = (uint64_t){} + {soff};", hex(anchor as u32)));
            self.window_read(&format!("({d1} & 0xFFFFu)"));
            self.line(&format!("xcl_ea = ((((uint64_t)({d1} & 0xFFFFu)) << 32) | (uint64_t){d0}) + (uint64_t){t}_off;"));
            format!("({d0} + (uint){t}_off) & ~3u")
        };
        let pages = if group_fold() && !self.outline {
            format!("{k}_s = (uint){k}_g & 65535u; {k}_z = (uint){k}_g >> 16; {k}_r = xcl_mFold({k}_g, xcl_group_pages({k}_g));")
        } else {
            format!("{k}_r = xcl_group_pages({k}_g);")
        };
        self.line(&format!("{k}_g = xcl_operand_va({addr}); {pages}"));
        self.line(&format!("xcl_ea = {t}_e; xcl_origin = {t}_o; xcl_w = {t}_k;"));
        self.lane_window = lane_window;
    }

    /// The kept groups a load may read with the registers the program starts with, resolved
    /// before its first instruction.
    pub fn keep_pages_at_entry(&mut self) -> String {
        self.indent = 1;
        for n in self.kept.entry.clone() {
            self.keep_pages(n);
        }
        std::mem::take(&mut self.out)
    }

    /// After an instruction: the groups whose base registers it may write end. A memory write
    /// does not end them: the page directory is the recording's topology, which no program writes.
    fn drop_page_groups(&mut self, d: &Decoded) {
        if self.groups.is_empty() {
            return;
        }
        let name = d.inst.name;
        if name.starts_with("V_MOVREL") || name.starts_with("V_SWAPREL") {
            self.groups.clear();
            return;
        }
        let s = super::x64_masks::may_write(d);
        let (_, v) = rdna2::vgpr_uses(d);
        self.groups.retain(|g| g.sgprs & s == 0 && !g.vgprs.iter().any(|r| v.contains(r)));
    }

    /// Lane read with the same lane index in every lane (v_readlane, v_readfirstlane).
    fn rla_uniform_fn(&self) -> &'static str {
        if self.x64() {
            "xcl_x_rla_uniform"
        } else {
            "rla"
        }
    }

    /// The lane's EXEC bit, kept in `xcl_on` (`track_exec`): one test per EXEC write instead of
    /// one per instruction, which DXC spent much of its time on in big programs. Where EXEC is
    /// the launch EXEC (`full`) that is every lane, unless the launch leaves lanes out
    /// (`thread_limited`): then only a VGPR write goes unguarded (`write32` / `write64`; what a
    /// lane the console never started holds is never defined), and every other effect keeps
    /// the test.
    fn act(&self) -> &'static str {
        if self.full && !self.thread_limited() {
            "true"
        } else {
            "xcl_on"
        }
    }

    fn exec_test(&self) -> &'static str {
        // no short-circuit `?:` (HLSL 2021 makes it a branch – one per instruction at -O0)
        if self.opt.wave64 {
            "lanebit(exec_lo, exec_hi)"
        } else {
            "(((exec_lo >> lane_id) & 1u) != 0u)"
        }
    }

    fn unsupported(&mut self, d: &Decoded, why: &str) {
        let m = rdna2::mnemonic(d);
        *self.unsupported_why.entry(format!("{m}: {why}")).or_default() += 1;
        *self.unsupported.entry(m).or_default() += 1;
        let txt = rdna2::format(d);
        self.line(&format!("/* UNSUPPORTED ({why}): {txt} */"));
    }

    // ---------------------------------------------------------------- registers

    fn sreg(&mut self, code: u64) -> String {
        match sname(code) {
            Some(n) => {
                self.sgprs.insert(code);
                n
            }
            None => "0u".into(),
        }
    }

    fn vreg(&mut self, n: u64) -> String {
        self.vgprs.insert(n);
        format!("v{n}")
    }

    fn mask_zero(&mut self, lo: u64) -> String {
        let l = self.sreg(lo);
        if self.opt.wave64 {
            let h = self.sreg(lo + 1);
            format!("{} == 0u", self.mask_any(&l, &h))
        } else {
            format!("{l} == 0u")
        }
    }

    /// 32-bit value of a scalar source code (0..255) or VALU source (256+ = VGPR).
    fn code32(&mut self, code: u64, lit: Option<u32>, f16: bool) -> Option<String> {
        Some(match code {
            0..=124 | 126 | 127 => self.sreg(code),
            125 => "0u".into(),
            128..=192 => format!("{}u", code - 128),
            193..=208 => hex((-((code - 192) as i64)) as u32),
            240..=248 => {
                if f16 {
                    hex(f16_const(code)?)
                } else {
                    hex(f32_const(code)?.to_bits())
                }
            }
            251 => format!("(uint)({})", self.mask_zero(106)),
            252 => format!("(uint)({})", self.mask_zero(126)),
            253 => "scc".into(),
            255 => hex(lit?),
            256..=511 => self.vreg(code - 256),
            // flat apertures (shared/private base and limit): the flat memory model has none
            235..=238 => "0u".into(),
            // POPS exiting wave id: every overlapping earlier wave has already left, so the
            // ordered-section wait passes at once (no ROV ordering yet – known limitation)
            239 => "0x7FFFFFFFu".into(),
            _ => return None,
        })
    }

    /// 64-bit value (lo, hi) of a scalar source code.
    /// In RDNA2 ISA, a 32-bit literal (`code == 255`) goes in the high 32 bits for f64
    /// operands (`{0, lit}`) and in the low 32 bits for integer/bitmask operands (`{lit, 0}`).
    fn code64(&mut self, code: u64, lit: Option<u32>, f64: bool) -> Option<(String, String)> {
        Some(match code {
            0..=123 | 126 => (self.sreg(code), self.sreg(code + 1)),
            125 => ("0u".into(), "0u".into()),
            128..=192 => (format!("{}u", code - 128), "0u".into()),
            193..=208 => (hex((-((code - 192) as i64)) as u32), hex(0xFFFF_FFFF)),
            248 => (hex(0x6DC9_C882), hex(0x3FC4_5F30)), // 1/(2*pi) as a double
            240..=247 => {
                let b = (f32_const(code)? as f64).to_bits();
                (hex(b as u32), hex((b >> 32) as u32))
            }
            251 => (format!("(uint)({})", self.mask_zero(106)), "0u".into()),
            252 => (format!("(uint)({})", self.mask_zero(126)), "0u".into()),
            253 => ("scc".into(), "0u".into()),
            255 => if f64 { ("0u".into(), hex(lit?)) } else { (hex(lit?), "0u".into()) },
            256..=510 => (self.vreg(code - 256), self.vreg(code - 255)),
            _ => return None,
        })
    }

    fn field(d: &Decoded, f: &str) -> u64 {
        rdna2::field_value(d.enc, &d.words, f).unwrap_or(0) * rdna2::register_scale(f)
    }

    /// Value of an input operand as one 32-bit expression.
    fn read(&mut self, d: &Decoded, o: &Operand, f16: bool) -> Option<String> {
        match o.field {
            Some("LITERAL") => Some(hex(d.literal?)),
            Some(f) => {
                let v = Self::field(d, f);
                let width = d.enc.field_width(f);
                if o.ty.starts_with("OPR_VGPR") && width <= 8 {
                    return Some(self.vreg(v));
                }
                match o.ty {
                    "OPR_SIMM16" => Some(format!("{}u", v)),
                    "OPR_SIMM32" => Some(hex(d.literal?)),
                    _ if width >= 9 => self.code32(v, d.literal, f16),
                    _ => self.code32(v, d.literal, f16),
                }
            }
            None => match o.ty {
                "OPR_VCC" => Some(self.sreg(106)),
                "OPR_EXEC" | "OPR_SDST_EXEC" => Some(self.sreg(126)),
                "OPR_SDST_M0" => Some(self.sreg(124)),
                "OPR_SSRC_SPECIAL_SCC" => Some("scc".into()),
                _ => None,
            },
        }
    }

    fn read64(&mut self, d: &Decoded, o: &Operand, f64: bool) -> Option<(String, String)> {
        match o.field {
            Some(f) => {
                let v = Self::field(d, f);
                if o.ty.starts_with("OPR_VGPR") && d.enc.field_width(f) <= 8 {
                    return Some((self.vreg(v), self.vreg(v + 1)));
                }
                self.code64(v, d.literal, f64)
            }
            None => match o.ty {
                "OPR_VCC" => Some((self.sreg(106), self.sreg(107))),
                "OPR_EXEC" | "OPR_SDST_EXEC" => Some((self.sreg(126), self.sreg(127))),
                _ => None,
            },
        }
    }

    fn dst_of(d: &Decoded, o: &Operand) -> Dst {
        match o.field {
            Some(f) => {
                let v = Self::field(d, f);
                match o.ty {
                    "OPR_EXEC" => Dst::S(126),
                    "OPR_VCC" => Dst::S(106),
                    t if t.starts_with("OPR_VGPR") => Dst::V(v),
                    _ if v == 125 => Dst::Null,
                    _ if v > 127 => Dst::Null,
                    _ => Dst::S(v),
                }
            }
            None => match o.ty {
                "OPR_VCC" => Dst::S(106),
                "OPR_EXEC" => Dst::S(126),
                _ => Dst::Null,
            },
        }
    }

    /// Explicit operands: (outputs, inputs) in spec order.
    fn ops(d: &Decoded) -> (Vec<&'static Operand>, Vec<&'static Operand>) {
        let mut outs = Vec::new();
        let mut ins = Vec::new();
        for o in d.ienc.operands {
            if o.implicit && !(o.field.is_none() && o.ty == "OPR_VCC") {
                continue;
            }
            if o.output {
                outs.push(o);
            } else if o.input {
                ins.push(o);
            }
        }
        (outs, ins)
    }

    fn write32(&mut self, dst: &Dst, val: &str) {
        match dst {
            // select, not `if`: straight-line code (a branch per VALU write was more than the
            // driver's compiler could take on a 15 000-instruction console shader)
            Dst::V(n) => {
                let v = self.vreg(*n);
                let a = self.act();
                if self.full || self.cur_loose.contains(n) {
                    self.line(&format!("{v} = {val};"));
                } else {
                    self.line(&format!("{v} = select({a}, {val}, {v});"));
                }
            }
            Dst::S(n) => {
                let s = self.sreg(*n);
                self.line(&format!("{s} = {val};"));
            }
            Dst::Null => {}
        }
    }

    fn write64(&mut self, dst: &Dst, lo: &str, hi: &str) {
        match dst {
            Dst::V(n) => {
                let (a, b) = (self.vreg(*n), self.vreg(*n + 1));
                let act = self.act();
                if self.full || (self.cur_loose.contains(n) && self.cur_loose.contains(&(*n + 1))) {
                    self.line(&format!("{a} = {lo}; {b} = {hi};"));
                } else {
                    self.line(&format!("{a} = select({act}, {lo}, {a}); {b} = select({act}, {hi}, {b});"));
                }
            }
            Dst::S(n) => {
                let (a, b) = (self.sreg(*n), self.sreg(*n + 1));
                self.line(&format!("{a} = {lo}; {b} = {hi};"));
            }
            Dst::Null => {}
        }
    }

    /// Lane mask from a per-lane condition (inactive lanes give 0) into a register pair.
    fn write_mask(&mut self, dst: &Dst, cond: &str) {
        let a = self.act();
        let m = self.t();
        if self.packed_wave() {
            let start = self.out.len();
            self.write64(dst, &format!("{m}.x"), &format!("{m}.y"));
            self.packed_mask = Some((start, self.out.len(), format!("and({a}, ({cond}))"), m));
            return;
        }
        let mut ballot = self.ballot_fn();
        // no exchange for a mask that is only ever read lane by lane (the half's own word is
        // enough), that goes nowhere, or that is 0 in every lane anyway
        let local = match *dst {
            Dst::S(n) => n < 126 && self.x64_whole_live.get(&self.cur_pc).is_some_and(|live| live & (3u128 << n) == 0),
            Dst::Null => true,
            Dst::V(_) => false,
        };
        if self.x64() && (local || cond == "false") {
            ballot = "xcl_x_ballot_local";
        }
        self.line(&format!("uint2 {m} = {ballot}(and({a}, ({cond})));"));
        if self.opt.wave64 {
            self.write64(dst, &format!("{m}.x"), &format!("{m}.y"));
        } else {
            self.write32(dst, &format!("{m}.x"));
        }
    }

    fn lane_of(&mut self, lo: &str, hi: &str) -> String {
        if self.opt.wave64 {
            format!("lanebit({lo}, {hi})")
        } else {
            format!("lanebit({lo}, 0u)")
        }
    }

    // ---------------------------------------------------------------- one instruction

    pub fn inst(&mut self, d: &Decoded, next: u64) -> Flow {
        let packed = self.packed_wave();
        self.full = !packed && self.exec_full.contains(&d.pc);
        self.cur_loose = if packed { Vec::new() } else { self.loose.get(&d.pc).cloned().unwrap_or_default() };
        self.cur_pc = d.pc;
        let (start, indent, ended) = (self.out.len(), self.indent, self.blocks_ended);
        let flow = self.inst_body(d, next);
        // `XCL_UPPER_LANES_REDUCTION`: the seed of a whole-wave reduction, kept for its read
        // (the fold overwrites its register)
        if let Some(&i) = self.upper_reduce.seeds.get(&d.pc) {
            let (name, v) = (self.upper_reduce.name(i), self.vreg(self.upper_reduce.reds[i].vgpr));
            self.line(&format!("uint {name} = {v};"));
        }
        self.drop_page_groups(d);
        if let Some(record) = &mut self.kept_record {
            // text after the instruction's runs whenever the instruction did: not after a branch,
            // nor where its own text may leave the block. Asked of the text of each translation:
            // a load reads differently where it follows a plan
            let own = self.out.get(start..).unwrap_or("break");
            #[cfg(test)]
            let own = if KEPT_WRITES_CLOSE.get() && self.kept.after.contains_key(&d.pc) { "break" } else { own };
            if !matches!(flow, Flow::Next) || self.indent != indent || self.blocks_ended != ended || ["break", "continue", "return", "discard"].iter().any(|w| own.contains(w)) {
                record.closed.insert(d.pc);
            }
        }
        for n in self.kept.after.get(&d.pc).cloned().unwrap_or_default() {
            self.keep_pages(n);
        }
        self.plain_load = false;
        self.full = false;
        self.cur_loose.clear();
        flow
    }

    fn inst_body(&mut self, d: &Decoded, next: u64) -> Flow {
        if let Some(line) = self.material_gate.as_ref().and_then(|gate| gate.before(d, self.packed_compute())) { self.line(&line); }
        if self.waits() {
            self.since_tick += 1;
            if self.since_tick >= TICK_EVERY {
                self.since_tick = 0;
                self.line("xcl_tick();");
            }
        }
        let lds = d.enc.name == "ENC_DS" && is_lds(&d.inst.name.to_ascii_lowercase());
        let fence = if lds && self.opt.mesh_native.is_some() {
            Some(self.barrier_line(d, "LDS sync fence"))
        } else if lds && self.packed_compute() {
            Some("GroupMemoryBarrier();")
        } else {
            None
        };
        let vector = self.packed_wave() && (d.enc.name.starts_with("ENC_VOP") || d.enc.name.starts_with("VOP") ||
            matches!(d.enc.name, "ENC_MUBUF" | "ENC_MTBUF" | "ENC_EXP" | "ENC_DS" | "ENC_MIMG" | "ENC_FLAT" | "ENC_FLAT_GLBL" | "ENC_FLAT_SCRATCH"))
            && !matches!(d.inst.name, "V_READLANE_B32" | "V_READFIRSTLANE_B32");
        let start = self.out.len();
        let flow = self.inst_once(d, next);
        if !vector || self.out.len() == start {
            if let Some(fence) = fence {
                self.line(fence);
            }
            return flow;
        }
        use super::wave_pack::lane_code;
        let code = self.out.split_off(start);
        self.line("{");
        self.indent += 1;
        if let Some((a, b, predicate, mask)) = self.packed_mask.take() {
            let (a, b) = (a - start, b - start);
            self.out.push_str(&lane_code(&code[..a], false));
            self.line(&format!("uint {mask}_lo = WaveActiveBallot({predicate}).x;"));
            self.line("lane_id = hi_xcl_slot;");
            self.out.push_str(&lane_code(&code[..a], true));
            self.line(&format!("uint2 {mask} = uint2({mask}_lo, WaveActiveBallot({}).x);", lane_code(&predicate, true)));
            self.out.push_str(&code[a..b]);
            self.line("lane_id = xcl_slot;");
            self.out.push_str(&lane_code(&code[b..], false));
            self.line("lane_id = hi_xcl_slot;");
            self.out.push_str(&lane_code(&code[b..], true));
        } else if let Some(write) = self.packed_cross_lane_write.take() {
            let (read, write) = code.split_at(write - start);
            self.out.push_str(&lane_code(read, false));
            self.line("lane_id = hi_xcl_slot;");
            self.out.push_str(&lane_code(read, true));
            self.out.push_str(&lane_code(write, true));
            self.line("lane_id = xcl_slot;");
            self.out.push_str(&lane_code(write, false));
        } else {
            self.out.push_str(&lane_code(&code, false));
            self.line("lane_id = hi_xcl_slot;");
            self.out.push_str(&lane_code(&code, true));
        }
        self.line("lane_id = xcl_slot;");
        self.indent -= 1;
        self.line("}");
        if let Some(fence) = fence {
            self.line(fence);
        }
        flow
    }

    fn inst_once(&mut self, d: &Decoded, next: u64) -> Flow {
        let name = d.inst.name.to_ascii_lowercase();
        self.lane_window = false;
        if self.comments {
            self.line(&format!("// {:04x}: {}", d.pc, rdna2::format(d)));
        }
        self.cur_pc = d.pc;
        if self.opt.mesh_native.is_some() && name.contains("_atomic") {
            self.unsupported(d, "native mesh atomic");
            return Flow::Next;
        }
        // a far jump (`rdna2::resolve_far_jumps`) is an unconditional branch
        if let Some(t) = d.far_target {
            return Flow::Jump(t);
        }
        // geometry mode: the ES's s_setpc_b64 continues into the GS code (ES alone: the end)
        if name == "s_setpc_b64" {
            if let Mode::Geometry(g) = &self.opt.mode {
                return match g.gs_start {
                    Some(s) if s > 0 && self.x64() => Flow::JumpExpr(format!("select(xcl_es_phase, 0xFFFFFFFFu, {s}u)")),
                    Some(s) if s > 0 => Flow::Jump(s),
                    _ => Flow::End,
                };
            }
        }
        // s_sendmsg is a no-op except GS_ALLOC_REQ (mesh) and GS emit/cut (geometry)
        let mesh_msg = name == "s_sendmsg" && matches!(self.opt.mode, Mode::Mesh(_) | Mode::Geometry(_));
        if NOOPS.contains(&name.as_str()) && !mesh_msg {
            *self.ignored.entry(name).or_default() += 1;
            return Flow::Next;
        }
        let r = match d.enc.name {
            "ENC_SOPP" => return self.sopp(d, &name, next),
            "ENC_SOP1" | "ENC_SOP2" | "ENC_SOPC" | "ENC_SOPK" => self.salu(d, &name),
            "ENC_SMEM" => self.smem(d, &name),
            "ENC_MUBUF" | "ENC_MTBUF" => self.mubuf(d, &name),
            "ENC_EXP" => self.export(d),
            "ENC_DS" => self.ds(d, &name),
            "ENC_VINTRP" => self.interp(d, &name),
            "ENC_MIMG" => self.mimg(d, &name),
            "ENC_FLAT" | "ENC_FLAT_GLBL" | "ENC_FLAT_SCRATCH" => self.flat(d, &name),
            e if e.starts_with("ENC_VOP") || e.starts_with("VOP") => self.valu(d, &name),
            _ => Err("encoding"),
        };
        if !self.fmt_regs.is_empty() {
            let written = super::x64_masks::may_write(d);
            for q in self.fmt_regs.clone() {
                if written & (1u128 << q) != 0 {
                    for l in fmt_decode(q, false) {
                        self.line(&l);
                    }
                }
            }
        }
        if let Err(why) = r {
            self.unsupported(d, why);
        }
        Flow::Next
    }

    fn sopp(&mut self, d: &Decoded, name: &str, _next: u64) -> Flow {
        match name {
            "s_endpgm" | "s_endpgm_saved" | "s_endpgm_ordered_ps_done" => Flow::End,
            "s_barrier" => {
                if self.opt.mesh_native.is_some() {
                    return Flow::Next;
                } else if self.x64() && matches!(self.opt.mode, Mode::Geometry(_)) {
                    // split ES+GS: the GS phase runs in the lower hardware wave alone (one console
                    // wave: nothing to wait for), a group barrier there would wait for the other
                    self.line("if (xcl_es_phase) GroupMemoryBarrierWithGroupSync();");
                } else if matches!(self.opt.mode, Mode::Compute(_) | Mode::Mesh(_)) {
                    if self.safe_barrier && (self.x64() || !matches!(self.opt.mode, Mode::Compute(_)) || !self.group_sync_converges(d.pc)) {
                        self.line("xcl_s_barrier();");
                    } else if !self.packed_compute() && self.compute_or_mesh_hw_waves() == Some(1) {
                        self.line("GroupMemoryBarrier();");
                    } else {
                        let line = self.barrier_line(d, "s_barrier");
                        self.line(line);
                    }
                } else if self.kernel_one_wave() {
                    // one hardware wave: nothing a barrier could wait for, wherever it sits
                    self.line("GroupMemoryBarrierWithGroupSync();");
                } else if matches!(self.opt.mode, Mode::Kernel | Mode::Geometry(_)) {
                    let line = self.barrier_line(d, "s_barrier");
                    self.line(line);
                }
                // xsemu: from xcl-dev/xcl nvidia-dev 9b455a1a,67a08dbe crates/xcl/src/gpu/recomp/emit.rs
                // split wave64: both halves made their LDS accesses before the barrier (a half
                // without a partner has nothing to wait for)
                if self.x64() && self.writes_lds {
                    self.line("xcl_x_lw = 0u;");
                }
                Flow::Next
            }
            "s_sendmsg" if matches!(self.opt.mode, Mode::Geometry(_)) => {
                // MSG_GS (2): op 1 cut, 2 emit, 3 emit + cut (stream 0); GS_DONE (3) – nothing to do
                let simm = rdna2::field_value(d.enc, &d.words, "SIMM16").unwrap_or(0);
                let (msg, op, stream) = (simm & 0xF, (simm >> 4) & 3, (simm >> 8) & 3);
                if let (2, 0, Mode::Geometry(g)) = (msg, stream, &self.opt.mode) {
                    let maxt = g.max_vertex_count.saturating_sub(2).max(1);
                    let act = self.act();
                    if op & 2 != 0 {
                        // strip triangle j = (j, j+1, j+2), odd j with the first two swapped
                        self.line(&format!(
                            "if ({act}) {{ uint k = xcl_emitted; if (xcl_strip >= 2u && xcl_ntri < {maxt}u) {{ xcl_tri[xcl_ntri] = ((xcl_strip & 1u) == 0u) ? ((k - 2u) | ((k - 1u) << 10) | (k << 20)) : ((k - 1u) | ((k - 2u) << 10) | (k << 20)); xcl_ntri++; }} xcl_emitted++; xcl_strip++; }}"
                        ));
                    }
                    if op & 1 != 0 {
                        self.line(&format!("if ({act}) xcl_strip = 0u;"));
                    }
                }
                Flow::Next
            }
            "s_sendmsg" if matches!(self.opt.mode, Mode::Mesh(_)) => {
                // GS_ALLOC_REQ: M0 = primitives << 12 | vertices (scalar: whatever EXEC is)
                if rdna2::field_value(d.enc, &d.words, "SIMM16").unwrap_or(0) & 0xF == 9 {
                    let m0 = self.sreg(124);
                    if self.opt.mesh_native.is_some() {
                        // host mesh shader: the counts `SetMeshOutputCounts` gets at the end of main
                        self.line(&format!("if (lane_id == 0u) {{ xcl_ms_nv = {m0} & 0x3FFu; xcl_ms_np = ({m0} >> 12) & 0x7FFu; }}"));
                        return Flow::Next;
                    }
                    self.line(&format!(
                        "if (lane_id == 0u) {{ res.Store(xcl_rec * 4u, {m0} & 0x3FFu); res.Store(xcl_rec * 4u + 4u, ({m0} >> 12) & 0x7FFu); }}"
                    ));
                }
                Flow::Next
            }
            "s_round_mode" => {
                // MODE[3:0] = SIMM16[3:0]: [1:0] = f32 (SP), [3:2] = f64/f16 (DP).
                // 0 = RNE (HLSL default), 1 = +inf, 2 = -inf, 3 = RTZ.
                let simm = rdna2::field_value(d.enc, &d.words, "SIMM16").unwrap_or(0) as u16;
                let sp = (simm & 3) as u32;
                let dp = ((simm >> 2) & 3) as u32;
                if sp != 0 {
                    self.unsupported(d, "non-default f32 round mode");
                } else if dp != 0 && self.has_f64_round_op {
                    self.unsupported(d, "non-default f64 round mode");
                } else if self.dynamic_f16_rm {
                    self.line(&format!("xcl_fp16_rm = {dp}u;"));
                } else {
                    *self.ignored.entry(name.to_string()).or_default() += 1;
                }
                Flow::Next
            }
            _ => {
                let Some(t) = rdna2::branch_target(d) else {
                    if NOOPS.contains(&name) {
                        return Flow::Next;
                    }
                    self.unsupported(d, "SOPP");
                    return Flow::Next;
                };
                match name {
                    "s_branch" => Flow::Jump(t),
                    "s_cbranch_scc0" => Flow::Cond("scc == 0u".into(), t),
                    "s_cbranch_scc1" => Flow::Cond("scc != 0u".into(), t),
                    "s_cbranch_vccz" => Flow::Cond(self.mask_zero(106), t),
                    "s_cbranch_vccnz" => Flow::Cond(format!("!({})", self.mask_zero(106)), t),
                    "s_cbranch_execz" => Flow::Cond(self.mask_zero(126), t),
                    "s_cbranch_execnz" => Flow::Cond(format!("!({})", self.mask_zero(126)), t),
                    _ => {
                        self.unsupported(d, "conditional branch");
                        Flow::Next
                    }
                }
            }
        }
    }

    // ---------------------------------------------------------------- scalar ALU

    fn setreg(&mut self, d: &Decoded, name: &str) -> Result<(), &'static str> {
        let simm = rdna2::field_value(d.enc, &d.words, "SIMM16").unwrap_or(0) as u16;
        let (sp_mask, dp_mask, off) = hwreg_mode_round_masks(simm);
        if sp_mask == 0 && dp_mask == 0 {
            *self.ignored.entry(name.to_string()).or_default() += 1;
            return Ok(());
        }
        if name == "s_setreg_imm32_b32" {
            let imm = d.literal.ok_or("literal")?;
            let sp = hwreg_imm_field(imm, off, 0, sp_mask);
            let dp = hwreg_imm_field(imm, off, 2, dp_mask);
            if sp != 0 {
                return Err("non-default f32 round mode");
            }
            if dp_mask != 0 && dp != 0 && self.has_f64_round_op {
                return Err("non-default f64 round mode");
            }
            if dp_mask != 0 && self.dynamic_f16_rm {
                if dp_mask == 3 {
                    self.line(&format!("xcl_fp16_rm = {dp}u;"));
                } else {
                    let keep = (!dp_mask) & 3;
                    self.line(&format!("xcl_fp16_rm = (xcl_fp16_rm & {keep}u) | {dp}u;"));
                }
            } else {
                *self.ignored.entry(name.to_string()).or_default() += 1;
            }
            return Ok(());
        }
        if sp_mask != 0 {
            return Err("dynamic f32 round mode");
        }
        if self.has_f64_round_op {
            return Err("dynamic f64 round mode");
        }
        if self.dynamic_f16_rm {
            let sd = Self::field(d, "SDST");
            let src = self.code32(sd, None, false).ok_or("register")?;
            let stmt = match dp_mask {
                3 => {
                    let sh = 2 - off;
                    let expr = if sh == 0 { format!("({src} & 3u)") } else { format!("(({src} >> {sh}u) & 3u)") };
                    format!("xcl_fp16_rm = {expr};")
                }
                1 => {
                    let sh = 2 - off;
                    let bit = if sh == 0 { format!("({src} & 1u)") } else { format!("(({src} >> {sh}u) & 1u)") };
                    format!("xcl_fp16_rm = (xcl_fp16_rm & 2u) | {bit};")
                }
                _ => format!("xcl_fp16_rm = (xcl_fp16_rm & 1u) | (({src} & 1u) << 1);"),
            };
            self.line(&stmt);
        } else {
            *self.ignored.entry(name.to_string()).or_default() += 1;
        }
        Ok(())
    }

    fn salu(&mut self, d: &Decoded, name: &str) -> Result<(), &'static str> {
        if matches!(name, "s_setreg_imm32_b32" | "s_setreg_b32") {
            return self.setreg(d, name);
        }
        if name == "s_getreg_b32" {
            let simm = rdna2::field_value(d.enc, &d.words, "SIMM16").ok_or("hardware register operand")? as u16;
            let (id, offset, width) = decode_hwreg(simm);
            if id != 1 || offset + width > 4 {
                return Err("unmodeled hardware register field");
            }
            let mask = (1u32 << width) - 1;
            let value = if self.dynamic_f16_rm && offset + width > 2 {
                format!("(((xcl_fp16_rm << 2u) >> {offset}u) & {mask}u)")
            } else {
                "0u".into()
            };
            let sd = Self::field(d, "SDST");
            if sd != 125 {
                self.write32(&Dst::S(sd), &value);
            }
            return Ok(());
        }
        if matches!(name, "s_movrels_b32" | "s_movrels_b64" | "s_movreld_b32" | "s_movreld_b64" | "s_movrelsd_2_b32") {
            return self.smovrel(d, name);
        }
        let (outs, ins) = Self::ops(d);
        let wide = name.ends_with("_b64") || name.ends_with("_u64") || name.ends_with("_i64");
        let dst = outs.first().map(|o| Self::dst_of(d, o)).unwrap_or(Dst::Null);
        let simm = || rdna2::field_value(d.enc, &d.words, "SIMM16").unwrap_or(0) as u16;
        let base = name.trim_end_matches("_b32").trim_end_matches("_b64");
        // SOPK: SDST is also the first source
        if d.enc.name == "ENC_SOPK" {
            let k_s = simm() as i16 as i32 as u32;
            let k_u = simm() as u32;
            let sd = Self::field(d, "SDST");
            let cur = self.code32(sd, None, false).ok_or("register")?;
            let dst = Dst::S(sd);
            match name {
                "s_movk_i32" => self.write32(&dst, &hex(k_s)),
                "s_cmovk_i32" => self.write32(&dst, &format!("select(scc != 0u, {}, {cur})", hex(k_s))),
                "s_addk_i32" => {
                    let t = self.t();
                    self.line(&format!("uint {t} = {cur} + {};", hex(k_s)));
                    self.line(&format!("scc = ((({cur} ^ {t}) & ({} ^ {t})) >> 31);", hex(k_s)));
                    self.write32(&dst, &t);
                }
                "s_mulk_i32" => self.write32(&dst, &format!("(uint)((int){cur} * {})", k_s as i32)),
                _ if name.starts_with("s_cmpk_") => {
                    let (op, signed) = cmp_op(&name[7..]).ok_or("comparison")?;
                    let (a, b) = if signed { (format!("(int){cur}"), format!("{}", k_s as i32)) } else { (cur.clone(), format!("{k_u}u")) };
                    self.line(&format!("scc = (uint)({a} {op} {b});"));
                }
                _ => return Err("SOPK"),
            }
            return Ok(());
        }
        if d.enc.name == "ENC_SOPC" {
            if matches!(name, "s_bitcmp0_b64" | "s_bitcmp1_b64") {
                let (a0, a1) = self.read64(d, ins[0], false).ok_or("op")?;
                let b = self.read(d, ins[1], false).ok_or("op")?;
                let bit = format!("((select(({b} & 32u) == 0u, {a0}, {a1}) >> ({b} & 31u)) & 1u)");
                if name == "s_bitcmp0_b64" {
                    self.line(&format!("scc = (uint)({bit} == 0u);"));
                } else {
                    self.line(&format!("scc = {bit};"));
                }
                return Ok(());
            }
            let a64 = name.ends_with("_u64");
            if a64 {
                let (a, b) = (self.read64(d, ins[0], false).ok_or("op")?, self.read64(d, ins[1], false).ok_or("op")?);
                let op = match name {
                    "s_cmp_eq_u64" => "==",
                    "s_cmp_lg_u64" => "!=",
                    _ => return Err("SOPC"),
                };
                if self.x64() && self.x64_spin() {
                    // two masks compared (`mask_any`)
                    let any = self.mask_any(&format!("({} ^ {})", a.0, b.0), &format!("({} ^ {})", a.1, b.1));
                    self.line(&format!("scc = (uint)({any} {op} 0u);"));
                    return Ok(());
                }
                let j = if op == "==" { "&&" } else { "||" };
                self.line(&format!("scc = (uint)({} {op} {} {j} {} {op} {});", a.0, b.0, a.1, b.1));
                return Ok(());
            }
            let (a, b) = (self.read(d, ins[0], false).ok_or("op")?, self.read(d, ins[1], false).ok_or("op")?);
            if let Some(rest) = name.strip_prefix("s_cmp_") {
                let (op, signed) = cmp_op(rest).ok_or("comparison")?;
                let (a, b) = if signed { (format!("(int){a}"), format!("(int){b}")) } else { (a, b) };
                self.line(&format!("scc = (uint)({a} {op} {b});"));
                return Ok(());
            }
            match name {
                "s_bitcmp0_b32" => self.line(&format!("scc = (uint)((({a} >> ({b} & 31u)) & 1u) == 0u);")),
                "s_bitcmp1_b32" => self.line(&format!("scc = (({a} >> ({b} & 31u)) & 1u);")),
                _ => return Err("SOPC"),
            }
            return Ok(());
        }
        // SOP1 / SOP2
        let saveexec = name.contains("saveexec") || name.contains("wrexec");
        if saveexec {
            let op = |a: &str, e: &str| -> Option<String> {
                Some(match base.split('_').nth(1)? {
                    "and" => format!("{a} & {e}"),
                    "or" => format!("{a} | {e}"),
                    "xor" => format!("{a} ^ {e}"),
                    "andn2" => format!("{a} & ~{e}"),
                    "orn2" => format!("{a} | ~{e}"),
                    "nand" => format!("~({a} & {e})"),
                    "nor" => format!("~({a} | {e})"),
                    "xnor" => format!("~({a} ^ {e})"),
                    "andn1" => format!("~{a} & {e}"),
                    "orn1" => format!("~{a} | {e}"),
                    _ => return None,
                })
            };
            if !self.opt.wave64 || name.ends_with("_b32") {
                let s0 = self.read(d, ins[0], false).ok_or("op")?;
                let el = self.sreg(126);
                let nl = op(&s0, &el).ok_or("saveexec")?;
                let (t0, o0) = (self.t(), self.t());
                self.line(&format!("uint {o0} = {el};"));
                self.line(&format!("uint {t0} = {nl};"));
                self.line(&format!("{el} = {t0};"));
                self.line(&format!("scc = (uint)({t0} != 0u);"));
                let v = if name.contains("wrexec") { t0 } else { o0 };
                self.write32(&dst, &v);
            } else {
                let s0 = self.read64(d, ins[0], false).ok_or("op")?;
                let (el, eh) = (self.sreg(126), self.sreg(127));
                let (nl, nh) = (op(&s0.0, &el).ok_or("saveexec")?, op(&s0.1, &eh).ok_or("saveexec")?);
                let (t0, t1, o0, o1) = (self.t(), self.t(), self.t(), self.t());
                self.line(&format!("uint {o0} = {el}; uint {o1} = {eh};"));
                self.line(&format!("uint {t0} = {nl}; uint {t1} = {nh};"));
                self.line(&format!("{el} = {t0}; {eh} = {t1};"));
                let any = self.mask_any(&t0, &t1);
                self.line(&format!("scc = (uint)({any} != 0u);"));
                let (a, b) = if name.contains("wrexec") { (t0, t1) } else { (o0, o1) };
                self.write64(&dst, &a, &b);
            }
            return Ok(());
        }
        if name == "s_swappc_b64" || name == "s_setpc_b64" {
            // s_swappc_b64 s[n:n+1], s[n:n+1] at the start of a VS: call of the fetch shader
            // the console driver builds from the input layout; here the attributes are
            // already in their VGPRs (kernel mode) – other indirect jumps are not supported
            let (sd, s0) = (Self::field(d, "SDST"), Self::field(d, "SSRC0"));
            if name == "s_swappc_b64" && sd == s0 {
                self.line("/* fetch shader call – the input attributes are already in VGPRs */");
                *self.ignored.entry("s_swappc_b64 (fetch shader)".into()).or_default() += 1;
                return Ok(());
            }
            return Err("indirect branch");
        }
        if name == "s_getpc_b64" {
            // the code region is addressed from 0 in this model
            let pc = d.pc + d.len as u64;
            self.write64(&dst, &hex(pc as u32), if self.code_loads { CODE_HI } else { "0u" });
            return Ok(());
        }
        if matches!(name, "s_bitset0_b64" | "s_bitset1_b64") {
            let i = self.read(d, ins[0], false).ok_or("op")?;
            let (lo, hi) = match &dst {
                Dst::S(n) => (self.sreg(*n), self.sreg(*n + 1)),
                _ => ("0u".into(), "0u".into()),
            };
            let mask = format!("(1u << ({i} & 31u))");
            let (nl, nh) = if name == "s_bitset1_b64" {
                (format!("{lo} | select(({i} & 32u) == 0u, {mask}, 0u)"), format!("{hi} | select(({i} & 32u) != 0u, {mask}, 0u)"))
            } else {
                (format!("{lo} & ~select(({i} & 32u) == 0u, {mask}, 0u)"), format!("{hi} & ~select(({i} & 32u) != 0u, {mask}, 0u)"))
            };
            self.write64(&dst, &nl, &nh);
            return Ok(());
        }
        if name == "s_bitreplicate_b64_b32" {
            let a = self.read(d, ins.first().ok_or("op")?, false).ok_or("op")?;
            let (lo, hi) = (self.t(), self.t());
            self.line(&format!("uint {lo} = bitrep16({a}); uint {hi} = bitrep16({a} >> 16u);"));
            self.write64(&dst, &lo, &hi);
            return Ok(());
        }
        if wide {
            return self.salu64(d, name, &dst, &ins);
        }
        let a = match ins.first() {
            Some(o) => self.read(d, o, false).ok_or("op")?,
            None => String::new(),
        };
        let b = match ins.get(1) {
            Some(o) => self.read(d, o, false).ok_or("op")?,
            None => String::new(),
        };
        let t = self.t();
        // (result expression, SCC expression over the result `t` or None)
        let (res, scc): (String, Option<String>) = match name {
            "s_mov_b32" => (a.clone(), None),
            "s_cmov_b32" => {
                let cur = match &dst {
                    Dst::S(n) => self.sreg(*n),
                    _ => "0u".into(),
                };
                (format!("select(scc != 0u, {a}, {cur})"), None)
            }
            "s_not_b32" => (format!("~{a}"), Some(format!("{t} != 0u"))),
            "s_brev_b32" => (format!("reversebits({a})"), None),
            "s_bcnt0_i32_b32" => (format!("32u - countbits({a})"), Some(format!("{t} != 0u"))),
            "s_bcnt1_i32_b32" => (format!("countbits({a})"), Some(format!("{t} != 0u"))),
            "s_ff0_i32_b32" => (format!("firstbitlow(~{a})"), None),
            "s_ff1_i32_b32" => (format!("firstbitlow({a})"), None),
            "s_flbit_i32_b32" => (format!("(({a}) == 0u ? 0xFFFFFFFFu : 31u - firstbithigh({a}))"), None),
            "s_flbit_i32" => (format!("ffbh_i({a})"), None),
            "s_abs_i32" => (format!("(uint)abs((int){a})"), Some(format!("{t} != 0u"))),
            "s_sext_i32_i8" => (format!("(uint)(((int)({a} << 24)) >> 24)"), None),
            "s_sext_i32_i16" => (format!("(uint)(((int)({a} << 16)) >> 16)"), None),
            "s_and_b32" => (format!("{a} & {b}"), Some(format!("{t} != 0u"))),
            "s_or_b32" => (format!("{a} | {b}"), Some(format!("{t} != 0u"))),
            "s_xor_b32" => (format!("{a} ^ {b}"), Some(format!("{t} != 0u"))),
            "s_andn2_b32" => (format!("{a} & ~{b}"), Some(format!("{t} != 0u"))),
            "s_orn2_b32" => (format!("{a} | ~{b}"), Some(format!("{t} != 0u"))),
            "s_nand_b32" => (format!("~({a} & {b})"), Some(format!("{t} != 0u"))),
            "s_nor_b32" => (format!("~({a} | {b})"), Some(format!("{t} != 0u"))),
            "s_xnor_b32" => (format!("~({a} ^ {b})"), Some(format!("{t} != 0u"))),
            "s_add_u32" => (format!("{a} + {b}"), Some(format!("{t} < {a}"))),
            "s_sub_u32" => (format!("{a} - {b}"), Some(format!("{b} > {a}"))),
            "s_addc_u32" => (format!("{a} + {b} + scc"), Some(format!("((uint64_t){a} + (uint64_t){b} + (uint64_t)scc) > 0xFFFFFFFFull"))),
            "s_subb_u32" => (format!("{a} - {b} - scc"), Some(format!("((uint64_t){b} + (uint64_t)scc) > (uint64_t){a}"))),
            "s_add_i32" => (format!("{a} + {b}"), Some(format!("((({a} ^ {t}) & ({b} ^ {t})) >> 31) != 0u"))),
            "s_sub_i32" => (format!("{a} - {b}"), Some(format!("((({a} ^ {b}) & ({a} ^ {t})) >> 31) != 0u"))),
            "s_mul_i32" => (format!("(uint)((int){a} * (int){b})"), None),
            "s_mul_hi_u32" => (format!("mul_hi_u32({a}, {b})"), None),
            "s_mul_hi_i32" => (format!("(uint)(((int64_t)(int){a} * (int64_t)(int){b}) >> 32)"), None),
            "s_lshl_b32" => (format!("{a} << ({b} & 31u)"), Some(format!("{t} != 0u"))),
            "s_lshr_b32" => (format!("{a} >> ({b} & 31u)"), Some(format!("{t} != 0u"))),
            "s_ashr_i32" => (format!("(uint)((int){a} >> ({b} & 31u))"), Some(format!("{t} != 0u"))),
            "s_lshl1_add_u32" | "s_lshl2_add_u32" | "s_lshl3_add_u32" | "s_lshl4_add_u32" => {
                let k = &name[6..7];
                (format!("({a} << {k}u) + {b}"), Some(format!("((((uint64_t){a}) << {k}) + (uint64_t){b}) > 0xFFFFFFFFull")))
            }
            "s_bfm_b32" => (format!("((({a} & 31u) == 0u ? 0u : (0xFFFFFFFFu >> (32u - ({a} & 31u))))) << ({b} & 31u)"), None),
            "s_bfe_u32" => (format!("sbfe_u({a}, {b})"), Some(format!("{t} != 0u"))),
            "s_bfe_i32" => (format!("(uint)sbfe_i({a}, {b})"), Some(format!("{t} != 0u"))),
            "s_min_u32" => (format!("min({a}, {b})"), Some(format!("{a} < {b}"))),
            "s_max_u32" => (format!("max({a}, {b})"), Some(format!("{a} > {b}"))),
            "s_min_i32" => (format!("(uint)min((int){a}, (int){b})"), Some(format!("(int){a} < (int){b}"))),
            "s_max_i32" => (format!("(uint)max((int){a}, (int){b})"), Some(format!("(int){a} > (int){b}"))),
            "s_cselect_b32" => (format!("select(scc != 0u, {a}, {b})"), None),
            "s_wqm_b32" => (format!("wqm({a})"), Some(format!("{t} != 0u"))),
            "s_quadmask_b32" => (format!("quadmask({a})"), Some(format!("{t} != 0u"))),
            "s_bitset0_b32" | "s_bitset1_b32" => {
                let cur = match &dst {
                    Dst::S(n) => self.sreg(*n),
                    _ => "0u".into(),
                };
                if name == "s_bitset1_b32" {
                    (format!("{cur} | (1u << ({a} & 31u))"), None)
                } else {
                    (format!("{cur} & ~(1u << ({a} & 31u))"), None)
                }
            }
            "s_absdiff_i32" => (format!("(uint)abs((int){a} - (int){b})"), Some(format!("{t} != 0u"))),
            "s_pack_ll_b32_b16" => (format!("({a} & 0xFFFFu) | ({b} << 16)"), None),
            "s_pack_lh_b32_b16" => (format!("({a} & 0xFFFFu) | ({b} & 0xFFFF0000u)"), None),
            "s_pack_hh_b32_b16" => (format!("({a} >> 16) | ({b} & 0xFFFF0000u)"), None),
            _ => return Err("SALU"),
        };
        self.line(&format!("uint {t} = {res};"));
        let lanes_left = matches!(name, "s_and_b32" | "s_andn2_b32")
            && matches!(self.opt.mode, Mode::Pixel(_))
            && d.enc.name == "ENC_SOP2"
            && ["SSRC0", "SSRC1", "SDST"].iter().any(|f| matches!(Self::field(d, f), 106 | 126));
        if lanes_left {
            self.line(&format!("scc = (uint)(({t} & ballot(true).x) != 0u);"));
        } else if let Some(c) = scc {
            self.line(&format!("scc = (uint)({c});"));
        }
        self.write32(&dst, &t);
        Ok(())
    }

    /// Scalar relative moves: uniform M0 selects an SGPR from the encoded base. HLSL has
    /// no dynamically indexed scalar locals, so use the same bounded switch representation
    /// as v_movrel. Reads are captured before writes to preserve overlapping moves.
    fn smovrel(&mut self, d: &Decoded, name: &str) -> Result<(), &'static str> {
        let dst = Self::field(d, "SDST");
        let src = Self::field(d, "SSRC0");
        if dst > 123 || src > 123 {
            return Err("scalar movrel register");
        }
        let m0 = self.sreg(124);
        let (rd, wr, wide) = match name {
            "s_movrels_b32" => (Some(m0.clone()), None, false),
            "s_movrels_b64" => (Some(m0.clone()), None, true),
            "s_movreld_b32" => (None, Some(m0.clone()), false),
            "s_movreld_b64" => (None, Some(m0.clone()), true),
            "s_movrelsd_2_b32" => (Some(format!("({m0} & 0x3FFu)")), Some(format!("(({m0} >> 16) & 0x3FFu)")), false),
            _ => return Err("scalar movrel"),
        };
        let words = if wide { 2 } else { 1 };
        let mut vals = Vec::new();
        for word in 0..words {
            let t = self.t();
            if let Some(idx) = &rd {
                let mut cases = String::new();
                for k in 0..=123u64.saturating_sub(src + word) {
                    cases.push_str(&format!(" case {k}u: {t} = {}; break;", self.sreg(src + word + k)));
                }
                self.line(&format!("uint {t} = 0u; switch ({idx}) {{{cases} default: break; }}"));
            } else {
                let v = self.sreg(src + word);
                self.line(&format!("uint {t} = {v};"));
            }
            vals.push(t);
        }
        if let Some(idx) = &wr {
            let mut cases = String::new();
            for k in 0..=123u64.saturating_sub(dst + words - 1) {
                let writes = (0..words).map(|w| format!("{} = {};", self.sreg(dst + k + w), vals[w as usize])).collect::<Vec<_>>().join(" ");
                cases.push_str(&format!(" case {k}u: {writes} break;"));
            }
            self.line(&format!("switch ({idx}) {{{cases} default: break; }}"));
        } else {
            for word in 0..words {
                let d = self.sreg(dst + word);
                self.line(&format!("{d} = {};", vals[word as usize]));
            }
        }
        Ok(())
    }

    fn salu64(&mut self, d: &Decoded, name: &str, dst: &Dst, ins: &[&Operand]) -> Result<(), &'static str> {
        let a = match ins.first() {
            Some(o) => Some(self.read64(d, o, false).ok_or("op")?),
            None => None,
        };
        let b = match ins.get(1) {
            Some(o) => {
                // shift amounts / bfe controls are 32-bit
                if o.size == 32 {
                    let v = self.read(d, o, false).ok_or("op")?;
                    Some((v, "0u".into()))
                } else {
                    Some(self.read64(d, o, false).ok_or("op")?)
                }
            }
            None => None,
        };
        let (al, ah) = a.clone().unwrap_or_default();
        let (bl, bh) = b.clone().unwrap_or_default();
        let (t0, t1) = (self.t(), self.t());
        let nz = format!("({t0} | {t1}) != 0u");
        // the SCC of a mask operation (`mask_any`)
        let mask_nz = format!("{} != 0u", self.mask_any(&t0, &t1));
        let bitwise = |op: &str| -> Option<(String, String)> {
            Some(match op {
                "and" => (format!("{al} & {bl}"), format!("{ah} & {bh}")),
                "or" => (format!("{al} | {bl}"), format!("{ah} | {bh}")),
                "xor" => (format!("{al} ^ {bl}"), format!("{ah} ^ {bh}")),
                "andn2" => (format!("{al} & ~{bl}"), format!("{ah} & ~{bh}")),
                "orn2" => (format!("{al} | ~{bl}"), format!("{ah} | ~{bh}")),
                "nand" => (format!("~({al} & {bl})"), format!("~({ah} & {bh})")),
                "nor" => (format!("~({al} | {bl})"), format!("~({ah} | {bh})")),
                "xnor" => (format!("~({al} ^ {bl})"), format!("~({ah} ^ {bh})")),
                _ => return None,
            })
        };
        let (lo, hi, scc): (String, String, Option<String>) = match name {
            "s_mov_b64" => (al.clone(), ah.clone(), None),
            "s_cmov_b64" => {
                let cur = match dst {
                    Dst::S(n) => (self.sreg(*n), self.sreg(*n + 1)),
                    _ => ("0u".into(), "0u".into()),
                };
                (format!("select(scc != 0u, {al}, {})", cur.0), format!("select(scc != 0u, {ah}, {})", cur.1), None)
            }
            "s_not_b64" => (format!("~{al}"), format!("~{ah}"), Some(mask_nz.clone())),
            "s_cselect_b64" => (format!("select(scc != 0u, {al}, {bl})"), format!("select(scc != 0u, {ah}, {bh})"), None),
            "s_wqm_b64" => (format!("wqm({al})"), format!("wqm({ah})"), Some(nz.clone())),
            "s_quadmask_b64" => (format!("quadmask({al}) | (quadmask({ah}) << 8u)"), "0u".into(), Some(nz.clone())),
            "s_brev_b64" => (format!("reversebits({ah})"), format!("reversebits({al})"), None),
            "s_bcnt1_i32_b64" => (format!("countbits({al}) + countbits({ah})"), "0u".into(), Some(format!("{t0} != 0u"))),
            "s_bcnt0_i32_b64" => (format!("64u - countbits({al}) - countbits({ah})"), "0u".into(), Some(format!("{t0} != 0u"))),
            "s_ff1_i32_b64" => {
                (format!("select({al} != 0u, firstbitlow({al}), select({ah} != 0u, 32u + firstbitlow({ah}), 0xFFFFFFFFu))"), "0u".into(), None)
            }
            "s_ff0_i32_b64" => {
                (format!("select(~{al} != 0u, firstbitlow(~{al}), select(~{ah} != 0u, 32u + firstbitlow(~{ah}), 0xFFFFFFFFu))"), "0u".into(), None)
            }
            "s_flbit_i32_b64" => (
                format!("select({ah} != 0u, 31u - firstbithigh({ah}), select({al} != 0u, 63u - firstbithigh({al}), 0xFFFFFFFFu))"),
                "0u".into(),
                None,
            ),
            "s_flbit_i32_i64" => {
                // signed: invert both halves when the i64 sign is set, then count from bit 63
                let (nl, nh) = (self.t(), self.t());
                self.line(&format!("uint {nl} = select((int){ah} < 0, ~{al}, {al}); uint {nh} = select((int){ah} < 0, ~{ah}, {ah});"));
                (
                    format!("select({nh} != 0u, 31u - firstbithigh({nh}), select({nl} != 0u, 63u - firstbithigh({nl}), 0xFFFFFFFFu))"),
                    "0u".into(),
                    None,
                )
            }
            "s_lshl_b64" | "s_lshr_b64" | "s_ashr_i64" => {
                let v = format!("(((uint64_t){ah} << 32) | (uint64_t){al})");
                let e = match name {
                    "s_lshl_b64" => format!("({v} << ({bl} & 63u))"),
                    "s_lshr_b64" => format!("({v} >> ({bl} & 63u))"),
                    _ => format!("(uint64_t)((int64_t){v} >> ({bl} & 63u))"),
                };
                let w = self.t();
                self.line(&format!("uint64_t {w} = {e};"));
                (format!("(uint){w}"), format!("(uint)({w} >> 32)"), Some(nz.clone()))
            }
            "s_bfm_b64" => {
                let w = self.t();
                self.line(&format!(
                    "uint64_t {w} = ((({al} & 63u) == 0u) ? 0ull : (0xFFFFFFFFFFFFFFFFull >> (64u - ({al} & 63u)))) << ({bl} & 63u);"
                ));
                (format!("(uint){w}"), format!("(uint)({w} >> 32)"), None)
            }
            "s_bfe_u64" | "s_bfe_i64" => {
                let v = format!("(((uint64_t){ah} << 32) | (uint64_t){al})");
                let w = self.t();
                let o = self.t();
                let x = self.t();
                let r = self.t();
                if name == "s_bfe_u64" {
                    self.line(&format!("uint {w} = ({bl} >> 16) & 0x7Fu; uint {o} = {bl} & 63u; uint64_t {x} = {v} >> {o};"));
                    self.line(&format!(
                        "uint64_t {r} = ({w} == 0u) ? 0ull : (({w} >= 64u) ? {x} : ({x} & (0xFFFFFFFFFFFFFFFFull >> (64u - {w}))));"
                    ));
                } else {
                    self.line(&format!("uint {w} = ({bl} >> 16) & 0x7Fu; uint {o} = {bl} & 63u; int64_t {x} = ((int64_t){v}) >> {o};"));
                    self.line(&format!(
                        "uint64_t {r} = ({w} == 0u) ? 0ull : (({w} >= 64u) ? (uint64_t){x} : (uint64_t)(((int64_t)({x} << ((64u - {w}) & 63u))) >> ((64u - {w}) & 63u)));"
                    ));
                }
                (format!("(uint){r}"), format!("(uint)({r} >> 32)"), Some(nz.clone()))
            }
            _ => {
                let op = name.trim_start_matches("s_").trim_end_matches("_b64");
                match bitwise(op) {
                    Some((l, h)) => (l, h, Some(mask_nz.clone())),
                    None => return Err("SALU64"),
                }
            }
        };
        self.line(&format!("uint {t0} = {lo}; uint {t1} = {hi};"));
        if let Some(c) = scc {
            self.line(&format!("scc = (uint)({c});"));
        }
        if matches!(name, "s_bcnt0_i32_b64" | "s_bcnt1_i32_b64" | "s_ff0_i32_b64" | "s_ff1_i32_b64" | "s_flbit_i32_b64" | "s_flbit_i32_i64") {
            self.write32(dst, &t0);
        } else {
            self.write64(dst, &t0, &t1);
        }
        Ok(())
    }

    // ---------------------------------------------------------------- memory (flat model)

    fn smem(&mut self, d: &Decoded, name: &str) -> Result<(), &'static str> {
        if name == "s_memtime" || name == "s_memrealtime" {
            // no clock in this model: a constant time (profiling deltas come out 0)
            let sdata = Self::field(d, "SDATA");
            let (lo, hi) = (self.sreg(sdata), self.sreg(sdata + 1));
            self.line(&format!("{lo} = 0u; {hi} = 0u;"));
            return Ok(());
        }
        let count: usize = match name.trim_start_matches("s_buffer_load_").trim_start_matches("s_load_") {
            "dword" => 1,
            "dwordx2" => 2,
            "dwordx4" => 4,
            "dwordx8" => 8,
            "dwordx16" => 16,
            _ => return Err("SMEM"),
        };
        let sdata = Self::field(d, "SDATA");
        let sbase = Self::field(d, "SBASE");
        let imm = rdna2::field_value(d.enc, &d.words, "OFFSET").unwrap_or(0) as u32;
        let soff_code = rdna2::field_value(d.enc, &d.words, "SOFFSET").unwrap_or(125);
        let soff = if soff_code == 125 { "0u".to_string() } else { self.code32(soff_code, None, false).ok_or("op")? };
        let soff_regs = if soff_code < 128 { 1u128 << soff_code } else { 0 };
        let t = self.t();
        let mut vals = Vec::new();
        self.plain_load = matches!(self.mem_coherence, MemCoherence::PlainBefore(pc) if d.pc < pc);
        if name.starts_with("s_buffer_load") {
            // V#: base = dw0 | dw1[15:0] << 32, stride = dw1[29:16], num_records = dw2
            let (d0, d1, d2) = (self.sreg(sbase), self.sreg(sbase + 1), self.sreg(sbase + 2));
            let uint = if self.opt.mem_windows > 1 { "uint64_t" } else { "uint" };
            self.line(&format!("{uint} {t}_off = ({uint}){} + {soff};", hex(imm)));
            self.line(&format!("uint {t}_st = ({d1} >> 16) & 0x3FFFu;"));
            self.line(&format!("{uint} {t}_lim = select({t}_st == 0u, ({uint}){d2}, ({uint}){d2} * {t}_st);"));
            if self.opt.mem_windows > 1 {
                self.window_read(&format!("({d1} & 0xFFFFu)"));
                self.effective_address(&format!("({d1} & 0xFFFFu)"), &format!("((((uint64_t)({d1} & 0xFFFFu)) << 32) | (uint64_t){d0}) + (uint64_t){t}_off"));
            }
            self.line(&format!("uint {t}_a = ({d0} + (uint){t}_off) & ~3u;"));
            // Branch-free: a dword past num_records reads offset 0 (always in the window) and
            // comes out 0. HLSL 2021's `?:` is a branch, and with several memory windows every
            // access checks its window (`windowed`): one per dword made DXC several times
            // slower on big programs. Four dwords share one check (`xcl_loadx4`).
            if count == 1 {
                self.line(&format!("bool {t}_in = {t}_off < {t}_lim;"));
                let group = self.page_group(format!("sbuf|{d0}|{d1}|{soff}"), 3u128 << sbase | soff_regs, Vec::new(), imm as i64, 4, format!("{t}_a"), 1);
                let load = self.group_call(group, "Load", &format!("select({t}_in, {t}_a, 0u)"), "0u");
                self.line(&format!("uint {t}_0 = select({t}_in, {load}, 0u);"));
                vals.push(format!("{t}_0"));
            } else {
                let group = self.page_group(format!("sbuf|{d0}|{d1}|{soff}"), 3u128 << sbase | soff_regs, Vec::new(), imm as i64, 4 * count as i64, format!("{t}_a"), if count <= 4 && lone_loads() { 1 } else { 3 });
                let turns = if count >= 8 && self.opt.mem_windows > 1 && !self.outline && load_loop() { count / 4 } else { 0 };
                if turns != 0 {
                    // one call for the load (`load_loop`): turn j has the addresses, the test and the
                    // result of the call for dwords 4j to 4j + 3
                    let names: Vec<String> = (0..turns).map(|g| format!("{t}_g{g}")).collect();
                    self.line(&format!("uint4 {};", names.iter().map(|n| format!("{n} = uint4(0u, 0u, 0u, 0u)")).collect::<Vec<_>>().join(", ")));
                    let load = self.loadx4(group, &format!("select({t}_in, {t}_a + {t}_o, 0u)"), 4, &format!("16u * {t}_j"), &format!("{t}_in"));
                    let keep: Vec<String> = names.iter().enumerate().map(|(g, n)| format!("{n} = select({t}_j == {g}u, {t}_q, {n});")).collect();
                    self.line(&format!(
                        "[loop] for (uint {t}_j = 0u; {t}_j < {turns}u; {t}_j++) {{ uint4 {t}_o = 16u * {t}_j + uint4(0u, 4u, 8u, 12u); \
                         bool4 {t}_in = {t}_off + vector<{uint}, 4>({t}_o.x, {t}_o.y, {t}_o.z, {t}_o.w) < {t}_lim; uint4 {t}_q = select({t}_in, {load}, 0u); {} }}",
                        keep.join(" ")
                    ));
                    vals.extend(names.iter().flat_map(|n| ["x", "y", "z", "w"].map(|c| format!("{n}.{c}"))));
                }
                for g in 0..if turns != 0 { 0 } else { count.div_ceil(4) } {
                    let n = (count - 4 * g).min(4);
                    let o = (0..4).map(|k| format!("{}u", 16 * g + 4 * k.min(n - 1))).collect::<Vec<_>>().join(", ");
                    self.line(&format!("bool4 {t}_in{g} = {t}_off + vector<{uint}, 4>({o}) < {t}_lim;"));
                    let load = self.loadx4(group, &format!("select({t}_in{g}, {t}_a + uint4({o}), 0u)"), n, &format!("{}u", 16 * g), &format!("{t}_in{g}"));
                    self.line(&format!("uint4 {t}_g{g} = select({t}_in{g}, {load}, 0u);"));
                    vals.extend(["x", "y", "z", "w"][..n].iter().map(|c| format!("{t}_g{g}.{c}")));
                }
            }
        } else {
            let imm = ((imm << 11) as i32 >> 11) as u32; // 21-bit signed
            let b = self.sreg(sbase);
            let hi = self.sreg(sbase + 1);
            // an address in the code region is no guest address: its window is that of a null
            // high dword, and its dwords come from the table
            let hi = if self.code_loads {
                self.line(&format!("bool {t}_pc = {hi} == {CODE_HI};"));
                format!("select({t}_pc, 0u, {hi})")
            } else {
                hi
            };
            // the dwords are contiguous: Load2 / Load4 (one window switch per four dwords)
            if self.opt.mem_windows > 1 {
                self.window_read(&hi);
                self.effective_address(&hi, &format!("((((uint64_t){hi}) << 32) | (uint64_t){b}) + (uint64_t)(int64_t)(int){} + (uint64_t){soff}", hex(imm)));
            }
            self.line(&format!("uint {t}_a = ({b} + {} + {soff}) & ~3u;", hex(imm)));
            let load = if matches!(self.mem_coherence, MemCoherence::CachedBefore(pc) if d.pc < pc) {
                "xcl_m_cachedLoad"
            } else if self.plain_load {
                "memc.Load"
            } else {
                "mem.Load"
            };
            let group = if load != "xcl_m_cachedLoad" {
                self.page_group(format!("smem|{hi}|{b}|{soff}"), 3u128 << sbase | soff_regs, Vec::new(), imm as i32 as i64, 4 * count as i64, format!("{t}_a"), count.div_ceil(4))
            } else {
                None
            };
            let turns = if count >= 8 && self.opt.mem_windows > 1 && !self.code_loads && !self.outline && load_loop() { count / 4 } else { 0 };
            if turns != 0 {
                // one call for the load (`load_loop`): turn j reads dwords 4j to 4j + 3
                let names: Vec<String> = (0..turns).map(|g| format!("{t}_g{g}")).collect();
                self.line(&format!("uint4 {};", names.iter().map(|n| format!("{n} = uint4(0u, 0u, 0u, 0u)")).collect::<Vec<_>>().join(", ")));
                let addr = format!("{t}_a + 16u * {t}_j");
                let call = match group {
                    Some(_) => self.group_call(group, "Load4", &addr, &format!("16u * {t}_j")),
                    None => format!("{load}4({addr})"),
                };
                let keep: Vec<String> = names.iter().enumerate().map(|(g, n)| format!("{n} = select({t}_j == {g}u, {t}_q, {n});")).collect();
                self.line(&format!("[loop] for (uint {t}_j = 0u; {t}_j < {turns}u; {t}_j++) {{ uint4 {t}_q = {call}; {} }}", keep.join(" ")));
                vals.extend(names.iter().flat_map(|n| ["x", "y", "z", "w"].map(|c| format!("{n}.{c}"))));
            }
            let mut calls = Vec::new();
            for g in 0..if turns != 0 { 0 } else { count.div_ceil(4) } {
                let (method, addr) = match count {
                    1 => ("Load", format!("{t}_a")),
                    2 => ("Load2", format!("{t}_a")),
                    _ => ("Load4", format!("{t}_a + {}u", 16 * g)),
                };
                calls.push(match group {
                    Some(_) => self.group_call(group, method, &addr, &format!("{}u", 16 * g)),
                    None => format!("{load}{}({addr})", &method[4..]),
                });
            }
            let code_loads = self.code_loads;
            // n dwords from the code region's dword first on: the table's when the address is the code's
            let dwords = |n: usize, name: &str, first: usize, mem: String| {
                let ty = if n == 1 { "uint".to_string() } else { format!("uint{n}") };
                if !code_loads {
                    return format!("{ty} {name} = {mem};");
                }
                let words: Vec<String> = (first..first + n).map(|k| format!("xcl_code({t}_a + {}u)", 4 * k)).collect();
                let table = if n == 1 { words[0].clone() } else { format!("{ty}({})", words.join(", ")) };
                format!("{ty} {name}; if ({t}_pc) {{ {name} = {table}; }} else {{ {name} = {mem}; }}")
            };
            match count {
                _ if turns != 0 => {}
                1 => {
                    self.line(&dwords(1, &format!("{t}_0"), 0, calls[0].clone()));
                    vals.push(format!("{t}_0"));
                }
                2 => {
                    self.line(&dwords(2, &format!("{t}_g0"), 0, calls[0].clone()));
                    vals.extend([format!("{t}_g0.x"), format!("{t}_g0.y")]);
                }
                _ => {
                    for g in 0..count / 4 {
                        self.line(&dwords(4, &format!("{t}_g{g}"), 4 * g, calls[g].clone()));
                        vals.extend(["x", "y", "z", "w"].iter().map(|c| format!("{t}_g{g}.{c}")));
                    }
                }
            }
        }
        // split wave64, a coherent load (GLC / DLC: memory other waves may be writing): both
        // halves take the lower half's values, so they cannot see two different ones
        let coherent = ["GLC", "DLC"].iter().any(|f| rdna2::field_value(d.enc, &d.words, f) == Some(1));
        if self.x64() && coherent {
            self.x64_words = self.x64_words.max(vals.len());
            for (i, v) in vals.iter().enumerate() {
                self.line(&format!("xcl_x_put({i}u, {v});"));
            }
            let get: Vec<String> = vals.iter().enumerate().map(|(i, v)| format!("{v} = xcl_x_get({i}u);")).collect();
            self.line(&format!("if (xcl_x_meet() && xcl_half != 0u) {{ {} }}", get.join(" ")));
        }
        for (i, v) in vals.iter().enumerate() {
            let s = self.sreg(sdata + i as u64);
            if self.packed_compute() && coherent {
                self.line(&format!("{s} = WaveReadLaneFirst({v});"));
            } else {
                self.line(&format!("{s} = {v};"));
            }
        }
        Ok(())
    }

    /// Several memory windows: select the window for a READ whose high dword (bits 32..63) is
    /// `hi`. 32-bit console descriptor table pointers pass `hi == 0` (window 0); any other `hi`
    /// outside `[xcl_uma_base, xcl_uma_base + mem_windows)` selects the null view (reads 0,
    /// never aliases another window).
    fn window_read(&mut self, hi: &str) {
        if self.opt.mem_windows > 1 {
            let t = self.t();
            self.line(&format!("uint {t}_hi = {hi}; xcl_origin = {t}_hi; uint {t}_w = select({t}_hi == 0u, 0u, {t}_hi - xcl_uma_base); {}", self.clamp_window(&format!("{t}_w"))));
        }
    }

    /// The window (`xcl_w`, or `xcl_wv` for a per-lane address) = `w`, or the null view
    /// (`MEM_NULL_VIEW`) when `w` is past the program's windows.
    fn clamp_window(&self, w: &str) -> String {
        let (n, null) = (self.opt.mem_windows.clamp(1, 4), super::MEM_NULL_VIEW);
        let var = if self.lane_window { "xcl_wv" } else { "xcl_w" };
        if n == null {
            format!("{var} = min({w}, {null}u);")
        } else {
            format!("{var} = select({w} < {n}u, {w}, {null}u);")
        }
    }

    /// Several memory windows: select the window for a WRITE / ATOMIC whose high dword is `hi`.
    /// Unlike reads, `hi == 0` is NOT mapped to window 0 (unless `xcl_uma_base == 0`), so null
    /// pointers and out-of-UMA addresses are dropped instead of clobbering window 0 descriptor
    /// heaps or coherent window 3 CPU memory.
    fn window_write(&mut self, hi: &str) {
        if self.opt.mem_windows > 1 {
            let t = self.t();
            self.line(&format!("uint {t}_w = ({hi}) - xcl_uma_base; xcl_origin = select(({hi}) == 0u, 0xffffffffu, ({hi})); {}", self.clamp_window(&format!("{t}_w"))));
        }
    }

    /// `XCL_DS_VALIDATE`: an active lane whose 64-bit address `full` is not in the window of its
    /// scalar base (high dword `base_hi`) reports it (`xcl_carried`): the resolver still uses the full sum.
    fn effective_address(&mut self, base_hi: &str, full: &str) {
        if self.opt.mem_windows > 1 {
            self.line(&format!("xcl_ea = {full};"));
        }
        if self.carry_check {
            let act = self.act();
            self.line(&format!("if (and({act}, (uint)(xcl_ea >> 32) != {base_hi})) xcl_carried();"));
        }
    }

    /// Compute the effective FLAT/GLOBAL address and the original window selector. Keep the
    /// unaligned 64-bit sum for the resolver and the low dword for instruction helpers.
    #[allow(clippy::too_many_arguments)]
    fn emit_flat_addr(&mut self, global: bool, addtid: bool, saddr: u64, addr: u64, off: u32, align_mask: u32, is_write: bool, t: &str) {
        let has_saddr = (addtid || global) && saddr != 0x7D && saddr != 0x7F;
        if self.opt.mem_windows > 1 && !has_saddr {
            self.lane_window = true;
            let off64 = if global { format!("(uint64_t)(int64_t)(int){}", hex(off)) } else { format!("(uint64_t){}", hex(off)) };
            let ea = if addtid {
                format!("(uint64_t)(4u * lane_id) + {off64}")
            } else {
                let (v_lo, v_hi) = (self.vreg(addr), self.vreg(addr + 1));
                format!("((((uint64_t){v_hi}) << 32) | (uint64_t){v_lo}) + {off64}")
            };
            self.line(&format!("uint64_t {t}_ea = {ea};"));
            if is_write {
                self.window_write(&format!("(uint)({t}_ea >> 32)"));
            } else if self.code_loads {
                self.line(&format!("bool {t}_pc = (uint)({t}_ea >> 32) == {CODE_HI};"));
                self.window_read(&format!("select({t}_pc, 0u, (uint)({t}_ea >> 32))"));
            } else {
                self.window_read(&format!("(uint)({t}_ea >> 32)"));
            }
            self.line(&format!("xcl_ea = {t}_ea;"));
            if !addtid {
                let hi = self.vreg(addr + 1);
                self.line(&format!("xcl_origin = select(or({hi} > 65535u, and({hi} == 0u, (uint)({t}_ea >> 32) != 0u)), 0xffffffffu, xcl_origin);"));
            }
            let mask = if align_mask == 0 { String::new() } else { format!(" & ~{align_mask}u") };
            self.line(&format!("uint {t}_a = (uint){t}_ea{mask};"));
        } else {
            let tagged = self.code_loads && !is_write;
            if tagged {
                let hi = if has_saddr { self.sreg(saddr + 1) } else if addtid { "0u".into() } else { self.vreg(addr + 1) };
                self.line(&format!("bool {t}_pc = {hi} == {CODE_HI};"));
            }
            if self.opt.mem_windows > 1 {
                let (s_lo, s_hi) = (self.sreg(saddr), self.sreg(saddr + 1));
                let s_hi = if tagged { format!("select({t}_pc, 0u, {s_hi})") } else { s_hi };
                if is_write {
                    self.window_write(&s_hi);
                } else {
                    self.window_read(&s_hi);
                }
                let lane = if addtid { "4u * lane_id".to_string() } else { self.vreg(addr) };
                let off64 = if global { format!("(uint64_t)(int64_t)(int){}", hex(off)) } else { format!("(uint64_t){}", hex(off)) };
                self.effective_address(&s_hi, &format!("((((uint64_t){s_hi}) << 32) | (uint64_t){s_lo}) + (uint64_t)({lane}) + {off64}"));
            }
            let base = if addtid {
                if has_saddr {
                    format!("{} + 4u * lane_id", self.sreg(saddr))
                } else {
                    "4u * lane_id".to_string()
                }
            } else {
                let v_lo = self.vreg(addr);
                if has_saddr {
                    format!("{} + {v_lo}", self.sreg(saddr))
                } else {
                    v_lo
                }
            };
            if align_mask == 0 {
                self.line(&format!("uint {t}_a = {base} + {};", hex(off)));
            } else {
                self.line(&format!("uint {t}_a = ({base} + {}) & ~{align_mask}u;", hex(off)));
            }
        }
    }

    /// The sampler of the MIMG instruction at `pc`: a static sampler when its S# is constant
    /// (register `static_sampler_base + i`, space 1), else the sampler heap entry S# word 3
    /// [11:0] names (XCL shader ABI).
    fn sampler_ref(&mut self, pc: u64, comparison: bool, s3: &str) -> String {
        let Some(&w) = self.static_ss.get(&pc) else { return format!("SamplerDescriptorHeap[NonUniformResourceIndex({s3} & 0xFFFu)]") };
        let i = match self.static_used.iter().position(|&x| x == (w, comparison)) {
            Some(i) => i,
            None => {
                self.static_used.push((w, comparison));
                self.static_used.len() - 1
            }
        };
        format!("xcl_ss{}", self.opt.static_sampler_base as usize + i)
    }

    /// MUBUF / MTBUF: raw loads and stores, typed (format) loads.
    fn mubuf(&mut self, d: &Decoded, name: &str) -> Result<(), &'static str> {
        if name.starts_with("buffer_atomic_") {
            return self.buffer_atomic(d, name);
        }
        // sub-dword accesses: (bytes, signed load?, store?)
        let small = match name {
            "buffer_load_ubyte" => Some((1u32, false, false)),
            "buffer_load_sbyte" => Some((1, true, false)),
            "buffer_load_ushort" => Some((2, false, false)),
            "buffer_load_sshort" => Some((2, true, false)),
            "buffer_store_byte" => Some((1, false, true)),
            "buffer_store_short" => Some((2, false, true)),
            _ => None,
        };
        if let Some((n, signed, store, half)) = d16_small(name.trim_start_matches("buffer_")) {
            return self.mubuf_d16(d, n, signed, store, half);
        }
        let d16_format = buffer_format_d16(name);
        let (kind, count) = match (small, d16_format) {
            (Some(_), _) => (BufKind::Load, 1),
            (None, Some((kind, components, _))) => (kind, (components + 1) / 2),
            (None, None) => buffer_op(name).ok_or("MUBUF")?,
        };
        let f = |n: &str| rdna2::field_value(d.enc, &d.words, n).unwrap_or(0);
        if f("LDS") != 0 || f("TFE") != 0 {
            return Err("MUBUF lds/tfe");
        }
        let (vdata, vaddr, srsrc) = (f("VDATA"), f("VADDR"), Self::field(d, "SRSRC"));
        let soff = self.code32(f("SOFFSET"), None, false).ok_or("op")?;
        let (offen, idxen) = (f("OFFEN") != 0, f("IDXEN") != 0);
        let (d0, d1, d2, d3) = (self.sreg(srsrc), self.sreg(srsrc + 1), self.sreg(srsrc + 2), self.sreg(srsrc + 3));
        let index = if idxen { self.vreg(vaddr) } else { "0u".into() };
        let voff = if offen { self.vreg(vaddr + idxen as u64) } else { "0u".into() };
        let t = self.t();
        let is_store = small.map_or(matches!(kind, BufKind::Store | BufKind::FormatStore), |(_, _, s)| s);
        self.line(&format!("uint {t}_stride = ({d1} >> 16) & 0x3FFFu;"));
        if self.opt.mem_windows > 1 {
            self.line(&format!("uint64_t {t}_off = (uint64_t){voff} + (uint64_t){}u;", f("OFFSET")));
            if is_store {
                self.window_write(&format!("({d1} & 0xFFFFu)"));
            } else {
                self.window_read(&format!("({d1} & 0xFFFFu)"));
            }
            self.effective_address(&format!("({d1} & 0xFFFFu)"), &format!("((((uint64_t)({d1} & 0xFFFFu)) << 32) | (uint64_t){d0}) + (uint64_t){soff} + {t}_off + (uint64_t){t}_stride * (uint64_t){index}"));
            self.line(&format!("uint {t}_a = {d0} + {soff} + (uint){t}_off + {t}_stride * {index};"));
        } else {
            self.line(&format!("uint {t}_off = {voff} + {}u;", f("OFFSET")));
            self.line(&format!("uint {t}_a = {d0} + {soff} + {t}_off + {t}_stride * {index};"));
        }
        let act = self.act();
        let multi = self.opt.mem_windows > 1;
        let in_range = |bytes: String| {
            if multi {
                format!("select({t}_stride == 0u, {t}_off + (uint64_t)({bytes}) <= (uint64_t){d2}, {index} < {d2})")
            } else {
                format!("select({t}_stride == 0u, {t}_off + {bytes} <= {d2}, {index} < {d2})")
            }
        };
        if let Some((n, signed, store)) = small {
            let ok = in_range(format!("{n}u"));
            let v = self.vreg(vdata);
            if store {
                self.line(&format!("if (and({act}, {ok})) st_bytes({t}_a, uint4({v}, 0u, 0u, 0u), {n}u);"));
            } else {
                let bits = 8 * n;
                let val = if signed {
                    format!("(uint)(((int)(ld_raw({t}_a).x << {}u)) >> {}u)", 32 - bits, 32 - bits)
                } else {
                    format!("(ld_raw({t}_a).x & {}u)", (1u64 << bits) - 1)
                };
                self.line(&format!("if ({act}) {v} = {ok} ? {val} : 0u;"));
            }
            return Ok(());
        }
        match kind {
            BufKind::Load => {
                // branch-free (see `smem`): a lane that is inactive or out of range reads offset
                // 0 and keeps its register / gets 0; one window switch per four dwords
                self.line(&format!("bool {t}_act = {act};"));
                if count == 1 {
                    let ok = in_range("4u".into());
                    let v = self.vreg(vdata);
                    self.line(&format!("bool {t}_ok = {ok};"));
                    let soff_code = f("SOFFSET");
                    let sgprs = 3u128 << srsrc | if soff_code < 128 { 1u128 << soff_code } else { 0 };
                    let vgprs = (0..(idxen as u64 + offen as u64)).map(|k| vaddr + k).collect();
                    let key = format!("mubuf|{d0}|{d1}|{soff}|{voff}|{index}");
                    let group = self.page_group(key, sgprs, vgprs, f("OFFSET") as i64, 4, format!("{t}_a & ~3u"), 1);
                    let load = self.group_call(group, "Load", &format!("select(and({t}_act, {t}_ok), {t}_a & ~3u, 0u)"), "0u");
                    self.line(&format!("uint {t}_v = {load};"));
                    self.line(&format!("{v} = select({t}_act, select({t}_ok, {t}_v, 0u), {v});"));
                } else {
                    let oks: Vec<String> = (0..4).map(|i| in_range(format!("{}u", 4 * i.min(count - 1) + 4))).collect();
                    let o = (0..4).map(|i| format!("{}u", 4 * i.min(count - 1))).collect::<Vec<_>>().join(", ");
                    self.line(&format!("bool4 {t}_ok = bool4({});", oks.join(", ")));
                    let soff_code = f("SOFFSET");
                    let sgprs = 3u128 << srsrc | if soff_code < 128 { 1u128 << soff_code } else { 0 };
                    let vgprs = (0..(idxen as u64 + offen as u64)).map(|k| vaddr + k).collect();
                    let key = format!("mubuf|{d0}|{d1}|{soff}|{voff}|{index}");
                    let group = self.page_group(key, sgprs, vgprs, f("OFFSET") as i64, 4 * count as i64, format!("{t}_a & ~3u"), if lone_loads() { 1 } else { 3 });
                    let load = self.loadx4(group, &format!("select(and({t}_act, {t}_ok), ({t}_a & ~3u) + uint4({o}), 0u)"), count as usize, "0u", &format!("and({t}_act, {t}_ok)"));
                    self.line(&format!("uint4 {t}_v = {load};"));
                    for i in 0..count {
                        let v = self.vreg(vdata + i);
                        let c = ["x", "y", "z", "w"][i as usize];
                        self.line(&format!("{v} = select({t}_act, select({t}_ok.{c}, {t}_v.{c}, 0u), {v});"));
                    }
                }
            }
            BufKind::Store => {
                let mut st = Vec::new();
                for i in 0..count {
                    let ok = in_range(format!("{}u", 4 * i + 4));
                    let v = self.vreg(vdata + i);
                    st.push(format!("if ({ok}) mem.Store(({t}_a + {}u) & ~3u, {v});", 4 * i));
                }
                self.line(&format!("if ({act}) {{ {} }}", st.join(" ")));
            }
            BufKind::FormatLoad => {
                let mtbuf = d.enc.name == "ENC_MTBUF";
                let fmt = if mtbuf { format!("{}u", f("FORMAT")) } else { format!("(({d3} >> 12) & 0x7Fu)") };
                let pick = |k: u64| format!("{t}_s{k}");
                // what the descriptor's dword 3 gives, decoded where that SGPR is written
                // (`fmt_regs`), or here
                let decoded = !mtbuf && self.fmt_regs.contains(&(srsrc + 3));
                let c = if decoded { format!("xcl_f{}", srsrc + 3) } else { t.clone() };
                if !decoded {
                    self.line(&format!("uint {c}_info = FMT_INFO[min({fmt}, 77u)];"));
                    self.line(&format!("bool {c}_int = ((({c}_info >> 3) & 7u) == 4u) || ((({c}_info >> 3) & 7u) == 5u);"));
                    self.line(&format!("uint {c}_size = fmt_bytes({c}_info);"));
                    self.line(&format!("uint {c}_fi = min({fmt}, 77u) * 4u;"));
                    if d16_half_bits() && d16_format.is_some() {
                        self.line(&format!(
                            "bool {c}_d16b = {c}_int || (((({c}_info >> 3) & 7u) == 6u) && ((({c}_info >> 8) & 63u) == 16u));"
                        ));
                    }
                }
                self.line(&format!("bool {t}_ok = and(({c}_info & 7u) != 0u, {});", in_range(format!("{c}_size"))));
                self.line(&format!("bool {t}_odd16 = {c}_size == 2u && ({t}_a & 1u) != 0u;"));
                self.line(&format!("uint4 {t}_r = ld_raw(select({t}_odd16, 0u, {t}_a));"));
                // only the components the destination registers get: each decodes one
                let picked: Vec<u64> = match d16_format {
                    Some((_, _, true)) => vec![0],
                    Some((_, components, false)) => (0..2 * count).filter(|&k| k < components).collect(),
                    None => (0..count).collect(),
                };
                for k in picked {
                    if d16_half_bits() && d16_format.is_some() && mtbuf {
                        self.line(&format!("uint {t}_b{k} = fmt_pick_d16({t}_r, FMT_COMP[{c}_fi + {k}u], {c}_int, true, 0u, {t}_odd16);"));
                    }
                    if mtbuf {
                        self.line(&format!("uint {t}_s{k} = select({t}_odd16, 0u, fmt_comp({t}_r, FMT_COMP[{c}_fi + {k}u]));"));
                        continue;
                    }
                    if !decoded {
                        let sel = format!("(({d3} >> {}u) & 7u)", 3 * k);
                        self.line(&format!("uint4 {c}_e{k} = fmt_slot({c}_fi, {sel});"));
                        self.line(&format!("bool {c}_d{k} = {sel} >= 2u;"));
                        self.line(&format!("uint {c}_v{k} = fmt_const({sel}, {c}_int);"));
                        if d16_half_bits() && d16_format.is_some() {
                            self.line(&format!("uint {c}_hc{k} = fmt_const_half({sel}, {c}_int);"));
                        }
                    }
                    if d16_half_bits() && d16_format.is_some() {
                        self.line(&format!("uint {t}_b{k} = fmt_pick_d16({t}_r, {c}_e{k}, {c}_int, {c}_d{k}, {c}_hc{k}, {t}_odd16);"));
                    }
                    self.line(&format!("uint {t}_s{k} = fmt_pick({t}_r, {c}_e{k}, {c}_d{k}, {c}_v{k}, {t}_odd16);"));
                }
                if let Some((_, components, high)) = d16_format {
                    let half = |component: u64| {
                        let selected = pick(component);
                        if d16_half_bits() {
                            format!("select({c}_d16b, {t}_b{component} & 0xFFFFu, f32tof16(asfloat({selected})))")
                        } else {
                            format!("select({c}_int, {selected} & 0xFFFFu, f32tof16(asfloat({selected})))")
                        }
                    };
                    let mut assigns = Vec::new();
                    if high {
                        let v = self.vreg(vdata);
                        assigns.push(format!("{v} = ({v} & 0xFFFFu) | ({t}_ok ? ({} << 16) : 0u);", half(0)));
                    } else {
                        for i in 0..count {
                            let lo = half(2 * i);
                            let hi = if 2 * i + 1 < components { half(2 * i + 1) } else { "0u".into() };
                            let v = self.vreg(vdata + i);
                            assigns.push(format!("{v} = {t}_ok ? ({lo} | ({hi} << 16)) : 0u;"));
                        }
                    }
                    self.line(&format!("if ({act}) {{ {} }}", assigns.join(" ")));
                    return Ok(());
                }
                let mut assigns = Vec::new();
                for i in 0..count {
                    let v = self.vreg(vdata + i);
                    assigns.push(format!("{v} = select({t}_ok, {}, 0u);", pick(i)));
                }
                self.line(&format!("if ({act}) {{ {} }}", assigns.join(" ")));
            }
            BufKind::FormatStore => {
                let fmt = if d.enc.name == "ENC_MTBUF" { format!("{}u", f("FORMAT")) } else { format!("(({d3} >> 12) & 0x7Fu)") };
                self.line(&format!("uint {t}_info = FMT_INFO[min({fmt}, 77u)];"));
                self.line(&format!("bool {t}_ok = and(({t}_info & 7u) != 0u, {});", in_range(format!("fmt_bytes({t}_info)"))));
                if let Some((_, components, high)) = d16_format {
                    self.line(&format!("uint {t}_ty = ({t}_info >> 3) & 7u;"));
                    let mut half = |component: u64| {
                        let v = self.vreg(vdata + if high { 0 } else { component / 2 });
                        let shift = if high || component & 1 != 0 { " >> 16" } else { "" };
                        format!("(({v}{shift}) & 0xFFFFu)")
                    };
                    let mut source = |component: u64| {
                        let h = half(component);
                        format!("select({t}_ty == 4u, {h}, select({t}_ty == 5u, (uint)(((int)({h} << 16)) >> 16), asuint(f16tof32({h}))))")
                    };
                    let vals: Vec<String> = (0..4).map(|i| if i < components { source(i) } else { "0u".into() }).collect();
                    if d16_half_bits() {
                        let bits: Vec<String> = (0..4).map(|i| if i < components { half(i) } else { "0u".into() }).collect();
                        self.line(&format!(
                            "bool {t}_h16 = (({t}_info >> 3) & 7u) == 6u && ((({t}_info >> 8) & 63u) == 16u);"
                        ));
                        self.line(&format!(
                            "if (and({act}, {t}_ok)) st_bytes({t}_a, select({t}_h16, fmt_pack_d16(uint4({}), {t}_info), fmt_pack(uint4({}), {t}_info)), fmt_bytes({t}_info));",
                            bits.join(", "),
                            vals.join(", ")
                        ));
                    } else {
                        self.line(&format!("if (and({act}, {t}_ok)) st_bytes({t}_a, fmt_pack(uint4({}), {t}_info), fmt_bytes({t}_info));", vals.join(", ")));
                    }
                    return Ok(());
                }
                let vals: Vec<String> = (0..4).map(|i| if i < count { self.vreg(vdata + i) } else { "0u".into() }).collect();
                self.line(&format!("if (and({act}, {t}_ok)) st_bytes({t}_a, fmt_pack(uint4({}), {t}_info), fmt_bytes({t}_info));", vals.join(", ")));
            }
        }
        Ok(())
    }

    fn export(&mut self, d: &Decoded) -> Result<(), &'static str> {
        let f = |n: &str| rdna2::field_value(d.enc, &d.words, n).unwrap_or(0);
        let (en, tgt, compr) = (f("EN"), f("TGT"), f("COMPR") != 0);
        let srcs: Vec<String> = (0..4).map(|i| self.vreg(f(&format!("VSRC{i}")))).collect();
        if !matches!(self.opt.mode, Mode::Kernel) {
            return self.export_graphics(d, en, tgt, compr, &srcs);
        }
        let act = self.act();
        let mut st = Vec::new();
        for c in 0..4u64 {
            let val = if compr {
                let r = &srcs[(c / 2) as usize];
                if c % 2 == 0 {
                    format!("({r} & 0xFFFFu)")
                } else {
                    format!("({r} >> 16)")
                }
            } else {
                srcs[c as usize].clone()
            };
            let bit = if compr { 1 << (c / 2 * 2) | 2 << (c / 2 * 2) } else { 1 << c };
            if en & bit == 0 {
                continue;
            }
            st.push(format!("res.Store(({}u + (({tgt}u * {}u + xcl_hw_lane) * 4u + {c}u)) * 4u, {val});", KERNEL_EXPORTS, KERNEL_LANES));
        }
        if !st.is_empty() {
            self.line(&format!("if ({act}) {{ {} }}", st.join(" ")));
        }
        Ok(())
    }

    /// Raw component `c` of an export (compressed: 16-bit halves of two registers).
    fn exp_comp(srcs: &[String], compr: bool, c: usize) -> String {
        if compr {
            let r = &srcs[c / 2];
            if c % 2 == 0 {
                format!("({r} & 0xFFFFu)")
            } else {
                format!("({r} >> 16)")
            }
        } else {
            srcs[c].clone()
        }
    }

    fn export_graphics(&mut self, d: &Decoded, en: u64, tgt: u64, compr: bool, srcs: &[String]) -> Result<(), &'static str> {
        let act = self.act();
        let done = rdna2::field_value(d.enc, &d.words, "DONE") == Some(1);
        let enabled = |c: usize| if compr { en >> (c / 2 * 2) & 3 != 0 } else { en >> c & 1 == 1 };
        let mut st = Vec::new();
        match (&self.opt.mode, tgt) {
            (Mode::Vertex(_), 12) => {
                for c in 0..4 {
                    if enabled(c) {
                        st.push(format!("xo.pos[{c}] = asfloat({});", Self::exp_comp(srcs, compr, c)));
                    }
                }
            }
            (Mode::Vertex(_), 13..=15) => {} // misc vector / clip distances: SV_ClipDistance comes from its param
            (Mode::Vertex(vs), 32..=63) => {
                // param N is a register: channel c goes to component c of every element there
                let k = (tgt - 32) as usize;
                let params = ranked(&vs.outputs, true);
                let at = vs_param_register(vs, k).map(|r| elements_at(&vs.outputs, true, r)).unwrap_or_default();
                if at.is_empty() {
                    self.line("/* param without an OSG1 element (dummy) */");
                    return Ok(());
                }
                for j in at {
                    let e = params[j];
                    let n = out_comps(e);
                    for c in 0..n {
                        if enabled(c) {
                            let v = Self::exp_comp(srcs, compr, c);
                            let v = if e.component_type == 3 { format!("asfloat({v})") } else { format!("{v}") };
                            let comp = if n == 1 { String::new() } else { format!("[{c}]") };
                            st.push(format!("xo.p{j}{comp} = {v};"));
                        }
                    }
                }
            }
            (Mode::Pixel(ps), 0..=7) => {
                let Some(e) = ps.outputs.iter().find(|e| e.system_value == 64 && e.index as u64 == tgt) else {
                    self.line("/* export to an undeclared SV_Target */");
                    if done {
                        self.ps_done = true;
                        self.line(&format!("if ({act}) xcl_live = true;"));
                    }
                    return Ok(());
                };
                for c in 0..4 {
                    if !enabled(c) {
                        continue;
                    }
                    let raw = Self::exp_comp(srcs, compr, c);
                    let v = match (e.component_type, compr) {
                        (3, true) => format!("f16tof32({raw})"),
                        (3, false) => format!("asfloat({raw})"),
                        (2, true) => format!("(((int)({raw} << 16)) >> 16)"),
                        (2, false) => format!("(int){raw}"),
                        (_, _) => raw,
                    };
                    let v = if e.component_type == 3 {
                        let bits = format!("asuint({v})");
                        scrubbed(&v, &bits, "0.0f", "a pixel shader's float colour export")
                    } else {
                        v
                    };
                    st.push(format!("xo.t{tgt}[{c}] = {v};"));
                }
            }
            (Mode::Pixel(ps), 8) => {
                if en & 1 == 1 && ps.outputs.iter().any(|e| matches!(e.system_value, 65 | 67 | 68)) {
                    st.push(format!("xo.xcl_depth = asfloat({});", srcs[0]));
                }
            }
            (Mode::Pixel(_), 9) => {}
            (Mode::Mesh(_), 12) => {
                for c in 0..4 {
                    if enabled(c) {
                        st.push(mesh_vertex_store(self.opt.mesh_native.is_some(), c, &Self::exp_comp(srcs, compr, c)));
                    }
                }
            }
            (Mode::Mesh(_), 13..=15) => {} // misc vector / clip distances (from their params)
            (Mode::Mesh(ms), 32..=63) => {
                // param N is a register: its record slot is that of every element there (the
                // pass-through reads an element's slot as the whole register, as for the GS)
                let k = (tgt - 32) as usize;
                let at = param_registers(&ms.outputs, true).get(k).map(|&r| elements_at(&ms.outputs, true, r)).unwrap_or_default();
                if at.is_empty() {
                    self.line("/* param without an OSG1 element (dummy) */");
                    return Ok(());
                }
                for j in at {
                    for c in 0..4 {
                        if enabled(c) {
                            st.push(mesh_vertex_store(self.opt.mesh_native.is_some(), 4 * (j + 1) + c, &Self::exp_comp(srcs, compr, c)));
                        }
                    }
                }
            }
            (Mode::Mesh(_), 20) if self.opt.mesh_native.is_some() => st.push(format!("xcl_op = {};", srcs[0])),
            (Mode::Mesh(_), 20) => st.push(format!("res.Store(xcl_prm * 4u, {});", srcs[0])),
            (Mode::Mesh(_), 9) => {}
            _ => return Err("export target"),
        }
        if !st.is_empty() {
            self.line(&format!("if ({act}) {{ {} }}", st.join(" ")));
        }
        if done && matches!(self.opt.mode, Mode::Pixel(_)) {
            self.ps_done = true;
            self.line(&format!("if ({act}) xcl_live = true;"));
        }
        Ok(())
    }

    /// (vdst, I/J VGPR or interp_mov parameter, attribute, channel)
    fn interp_fields(d: &Decoded) -> (u64, u64, u64, u64) {
        let f = |n: &str| rdna2::field_value(d.enc, &d.words, n).unwrap_or(0);
        if d.enc.name == "ENC_VINTRP" {
            (f("VDST"), f("VSRC"), f("ATTR"), f("ATTRCHAN"))
        } else {
            let s1 = f("SRC1");
            (f("VDST"), if s1 >= 256 { s1 - 256 } else { s1 }, f("SRC0") & 0x3F, f("SRC0") >> 6 & 3)
        }
    }

    /// v_interp_*: attributes come interpolated from the PC rasteriser (PS mode).
    fn interp(&mut self, d: &Decoded, name: &str) -> Result<(), &'static str> {
        let Mode::Pixel(ps) = &self.opt.mode else { return Err("interpolation outside PS") };
        let (vdst, ij, attr, chan) = Self::interp_fields(d);
        let Some(slot) = ps_attribute_slot(ps, attr as usize, chan as usize) else {
            return Err("attribute outside ISG1");
        };
        let src = format!("xi.a{slot}[{chan}]");
        let act = self.act();
        match name {
            "v_interp_p1_f32" | "v_interp_p1ll_f16" | "v_interp_p1lv_f16" => {
                self.line("/* first half of the interpolation – p2 produces the value */");
            }
            "v_interp_p2_f32" => {
                let v = self.vreg(vdst);
                // P2 supplies a floating-point interpolation result.
                self.line(&format!("{v} = select({act}, asuint((float){src}), {v});"));
            }
            "v_interp_mov_f32" => {
                if ij != 2 {
                    return Err("v_interp_mov p10/p20");
                }
                let v = self.vreg(vdst);
                // P0 loads the parameter word, including integer selector bits (#249).
                self.line(&format!("{v} = select({act}, asuint({src}), {v});"));
            }
            "v_interp_p2_f16" => {
                let v = self.vreg(vdst);
                let hi = rdna2::field_value(d.enc, &d.words, "OP_SEL").unwrap_or(0) >> 3 & 1 == 1;
                let h = to_f16_expr(self.dynamic_f16_rm, &format!("(float){src}"));
                let e = if hi { format!("({v} & 0xFFFFu) | ({h} << 16)") } else { format!("({v} & 0xFFFF0000u) | {h}") };
                self.line(&format!("{v} = select({act}, {e}, {v});"));
            }
            _ => return Err("interpolation"),
        }
        Ok(())
    }

    // ---------------------------------------------------------------- images (MIMG)

    /// MIMG → SM 6.6 dynamic resources. XCL image descriptors (T#, 8 dwords) keep the GFX10
    /// layout, but BASE_ADDRESS (word 0) holds the index of the SRV in the CBV/SRV/UAV heap
    /// (UAV at +1); FORMAT (word 1 [28:20]) selects the typed view (float/uint/sint).
    /// Sampler descriptors (S#, 4 dwords) hold the sampler heap index in BORDER_COLOR_PTR
    /// (word 3 [11:0]). Address layout with A16 (16-bit bias/coordinates/lod, 32-bit offset,
    /// compare) as AnyPS5's `componentShape` describes it (read as a reference for the
    /// hardware behaviour; no code taken).
    /// `float3 {t}_o{sfx}`: an MIMG texel offset (`o`, three 6-bit signed fields) in the texture
    /// coordinates of mip `level` – offset / that level's size (array layers do not move).
    fn texel_offset(&mut self, t: &str, dim: u64, o: &str, level: &str, sfx: &str) {
        let (w, h, z, n) = (format!("{t}_w{sfx}"), format!("{t}_h{sfx}"), format!("{t}_d{sfx}"), format!("{t}_n{sfx}"));
        let dims = match dim {
            0 => format!("{t}_T.GetDimensions({level}, {w}, {n});"),
            1 => format!("{t}_T.GetDimensions({level}, {w}, {h}, {n});"),
            2 => format!("{t}_T.GetDimensions({level}, {w}, {h}, {z}, {n});"),
            4 => format!("{t}_T.GetDimensions({level}, {w}, {z}, {n}); {z} = 1u;"),
            _ => format!("{t}_T.GetDimensions({level}, {w}, {h}, {z}, {n}); {z} = 1u;"),
        };
        self.line(&format!("uint {w} = 1u, {h} = 1u, {z} = 1u, {n}; {dims}"));
        self.line(&format!(
            "float3 {t}_o{sfx} = float3((float)(((int)({o} << 26)) >> 26) / (float){w}, (float)(((int)({o} << 18)) >> 26) / (float){h}, (float)(((int)({o} << 10)) >> 26) / (float){z});"
        ));
    }

    fn mimg(&mut self, d: &Decoded, name: &str) -> Result<(), &'static str> {
        let f = |n: &str| rdna2::field_value(d.enc, &d.words, n).unwrap_or(0);
        if f("TFE") != 0 || f("LWE") != 0 {
            return Err("MIMG tfe/lwe");
        }
        let (a16, d16) = (f("A16") == 1, f("D16") == 1);
        let dim = f("DIM");
        let dmask = f("DMASK");
        let (vdata, srsrc, ssamp) = (f("VDATA"), Self::field(d, "SRSRC"), Self::field(d, "SSAMP"));
        let nsa = f("NSA");
        // non-sequential addresses: VADDR, then VADDRA, VADDRB … (4 per extra dword)
        let nsa_enc = rdna2::encoding(&format!("MIMG_NSA{nsa}"));
        let addr_reg = |j: u64| -> u64 {
            match nsa_enc {
                Some(e) if nsa > 0 && j > 0 => {
                    let letter = (b'A' + (j - 1).min(25) as u8) as char;
                    rdna2::field_value(e, &d.words, &format!("VADDR{letter}")).unwrap_or(0)
                }
                _ => f("VADDR") + j,
            }
        };
        let base = name.trim_start_matches("image_");
        if base == "bvh_intersect_ray" || base == "bvh64_intersect_ray" {
            if self.opt.rt_all_miss {
                // every ray misses (`rt_all_miss`): no node is read, the result is the null
                // structure's 0xFFFFFFFF - except a triangle node, whose miss is the console's own
                // four words with `XCL_RT_MISS_SHAPE` (t = +inf, denominator 1, and 0 where the
                // triangle id and hit status (mode 0) or i/j (mode 1) go), and GPR3 alone without it
                // where the mode reads a hit status (GDK 261000,
                // rt-hardware-design.md, "Intersection return data"); the node word is a
                // register, so still no memory is read
                let (act, status_reg) = (self.act(), self.vreg(vdata + 3));
                if self.opt.rt_miss_shape {
                    miss_shape_engaged("the every-ray-a-miss form");
                    let node = self.vreg(addr_reg(0));
                    let t = self.t();
                    let mut st = vec![format!(
                        "uint4 {t} = ({node} & 7u) <= 3u ? uint4(0x7F800000u, 0x3F800000u, 0u, 0u) : uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);"
                    )];
                    st.extend((0..4).map(|c| format!("{} = {t}.{};", self.vreg(vdata + c), ["x", "y", "z", "w"][c as usize])));
                    self.line(&format!("if ({act}) {{ {} }}", st.join(" ")));
                    return Ok(());
                }
                let st: Vec<String> = (0..3).map(|c| format!("{} = 0xFFFFFFFFu;", self.vreg(vdata + c))).collect();
                let status = if self.opt.bvh_spec {
                    format!("(({} & 7u) <= 3u ? 0u : 0xFFFFFFFFu)", self.vreg(addr_reg(0)))
                } else {
                    "0xFFFFFFFFu".to_string()
                };
                self.line(&format!("if ({act}) {{ {} {status_reg} = {status}; }}", st.join(" ")));
                return Ok(());
            }
            // ray tracing: one BVH node per instruction (public RDNA2 / RADV node format)
            let r = |s: &mut Self, j: u64| s.vreg(addr_reg(j));
            let wide = base == "bvh64_intersect_ray";
            let node = r(self, 0);
            let node_hi = if wide { Some(r(self, 1)) } else { None };
            let k = if wide { 2 } else { 1 };
            let fl = |s: &mut Self, j: u64| format!("asfloat({})", r(s, j));
            let extent = fl(self, k);
            let origin = format!("float3({}, {}, {})", fl(self, k + 1), fl(self, k + 2), fl(self, k + 3));
            let (dir, inv) = if a16 {
                // A16: dir.xy | dir.z inv.x | inv.yz as half pairs
                let (h0, h1, h2) = (r(self, k + 4), r(self, k + 5), r(self, k + 6));
                (
                    format!("float3(f16tof32({h0}), f16tof32({h0} >> 16), f16tof32({h1}))"),
                    format!("float3(f16tof32({h1} >> 16), f16tof32({h2}), f16tof32({h2} >> 16))"),
                )
            } else {
                (
                    format!("float3({}, {}, {})", fl(self, k + 4), fl(self, k + 5), fl(self, k + 6)),
                    format!("float3({}, {}, {})", fl(self, k + 7), fl(self, k + 8), fl(self, k + 9)),
                )
            };
            let (d0, d1) = (self.sreg(srsrc), self.sreg(srsrc + 1));
            let a = self.t();
            let t = self.t();
            let act = self.act();
            // descriptor: 48-bit base address in 256-byte units (word 0 + word 1 [7:0]),
            // box sorting = word 1 bit 31; node offset is 32-bit (bvh) or 64-bit (bvh64) in 8-byte units
            let off = match node_hi {
                Some(hi) => format!("((((uint64_t){hi} << 32) | (uint64_t)({node} & ~7u)) << 3)"),
                None => format!("((uint64_t)({node} & ~7u) << 3)"),
            };
            self.line(&format!("uint64_t {a} = ((((uint64_t)({d1} & 0xFFu) << 32) | (uint64_t){d0}) << 8) + {off};"));
            let hit = if self.opt.bvh_node_fix {
                let d3 = self.sreg(srsrc + 3);
                if self.opt.mem_windows > 1 {
                    self.lane_window = true;
                    self.window_read(&format!("(uint)({a} >> 32)"));
                    self.line(&format!("xcl_ea = {a};"));
                } else {
                    self.effective_address(&format!("((({d1} & 0xFFu) << 8) | ({d0} >> 24))"), &a);
                }
                // `bvh_spec`: the tuple and box test follow the descriptor's fields (`bvh_intersect`
                // in `PRELUDE_BVH_NODE_FIX`); false asks for the form it replaced
                format!("bvh_intersect({node} & 7u, (uint){a}, {extent}, {origin}, {dir}, {inv}, {d1} >> 23, ({d3} & 0x01000000u) != 0u, {})", self.opt.bvh_spec)
            } else {
                if wide && self.opt.mem_windows > 1 {
                    self.lane_window = true;
                    self.window_read(&format!("(uint)({a} >> 32)"));
                    self.line(&format!("xcl_ea = {a};"));
                } else {
                    self.window_read(&format!("((({d1} & 0xFFu) << 8) | ({d0} >> 24))"));
                    self.effective_address(&format!("((({d1} & 0xFFu) << 8) | ({d0} >> 24))"), &a);
                }
                format!("bvh_intersect({node} & 7u, (uint){a}, {extent}, {origin}, {dir}, {inv}, ({d1} >> 31) != 0u)")
            };
            let st: Vec<String> = (0..4).map(|c| format!("{} = {t}.{};", self.vreg(vdata + c), ["x", "y", "z", "w"][c as usize])).collect();
            self.line(&format!("if ({act}) {{ uint4 {t} = {hit}; {} }}", st.join(" ")));
            return Ok(());
        }
        // body coordinates per DIM: 1D, 2D, 3D, CUBE, 1D_ARRAY, 2D_ARRAY, 2D_MSAA, 2D_MSAA_ARRAY
        let body = [1u64, 2, 3, 3, 2, 3, 3, 4][dim as usize];
        let sampling = base.starts_with("sample") || base.starts_with("gather4");
        let rest = base.trim_start_matches("sample").trim_start_matches("gather4");
        let mods: Vec<&str> = if sampling { rest.split('_').filter(|x| !x.is_empty()).collect() } else { Vec::new() };
        // `cd` (coarse derivatives) samples like `d`: the gradients are the instruction's own
        let (has_cl, has_o) = (mods.contains(&"cl"), mods.contains(&"o"));
        let (has_b, has_c, has_d, has_l, has_lz) =
            (mods.contains(&"b"), mods.contains(&"c"), mods.contains(&"d") || mods.contains(&"cd"), mods.contains(&"l"), mods.contains(&"lz"));
        let grad_n = if has_d { [1u64, 2, 3, 2, 1, 2, 2, 2][dim as usize] } else { 0 };
        // address components: (16-bit?, starts a dword?)
        let h = if a16 { 16 } else { 32 };
        let mut shape: Vec<(u32, bool)> = Vec::new();
        let (mut i_bias, mut i_cmp, mut i_grad, mut i_body, mut i_extra, mut i_clamp) = (None, None, 0usize, 0usize, None, None);
        if sampling {
            // address order: offset, bias, z-compare, derivatives, body, lod / clamp
            if has_o {
                shape.push((32, true));
            }
            if has_b {
                i_bias = Some(shape.len());
                shape.push((h, !a16));
            }
            if has_c {
                i_cmp = Some(shape.len());
                shape.push((32, true));
            }
            let gradient_width = if mods.contains(&"g16") { 16 } else { 32 };
            i_grad = shape.len();
            for _ in 0..2 {
                for k in 0..grad_n {
                    shape.push((gradient_width, k == 0));
                }
            }
            i_body = shape.len();
            for k in 0..body {
                shape.push((h, !a16 || (grad_n != 0 && k == 0)));
            }
            if has_l {
                i_extra = Some(shape.len());
                shape.push((h, !a16));
            }
            if has_cl {
                i_clamp = Some(shape.len());
                shape.push((h, !a16));
            }
        } else if base == "get_resinfo" {
            i_extra = Some(0);
            shape.push((32, true));
        } else {
            i_body = 0;
            for _ in 0..body {
                shape.push((h, !a16));
            }
            if base.ends_with("_mip") {
                i_extra = Some(shape.len());
                shape.push((h, !a16));
            }
        }
        let mut pos: Vec<(u64, Option<u64>)> = Vec::new();
        let mut cursor = 0u64; // in 16-bit units
        for &(w, starts) in &shape {
            if (w == 32 || starts) && cursor % 2 == 1 {
                cursor += 1;
            }
            pos.push((cursor / 2, (w == 16).then_some(cursor % 2)));
            cursor += if w == 32 { 2 } else { 1 };
        }
        let compf = |s: &mut Self, i: usize| -> String {
            let (dw, half) = pos[i];
            let v = s.vreg(addr_reg(dw));
            match half {
                None => format!("asfloat({v})"),
                Some(hh) => format!("f16tof32(({v} >> {}u) & 0xFFFFu)", 16 * hh),
            }
        };
        let compu = |s: &mut Self, i: usize| -> String {
            let (dw, half) = pos[i];
            let v = s.vreg(addr_reg(dw));
            match half {
                None => v,
                Some(hh) => format!("(({v} >> {}u) & 0xFFFFu)", 16 * hh),
            }
        };
        let t = self.t();
        let tw0 = self.sreg(srsrc);
        let tw1 = self.sreg(srsrc + 1);
        let act = self.act();
        let ps = matches!(self.opt.mode, Mode::Pixel(_));
        let comps: Vec<u64> = (0..4).filter(|c| dmask >> c & 1 == 1).collect();
        // write the selected result components (`r` is a uint4 of raw bits); D16 packs halves
        let write_result = |s: &mut Self, r: &str, n: usize, sel: &dyn Fn(usize) -> u64, half: &dyn Fn(&str) -> String| {
            // selects, not `if (act)`: a branch per image instruction is work for DXC on big
            // programs, and the result is computed for every lane anyway
            let a = format!("{r}_act");
            s.line(&format!("bool {a} = {act};"));
            if d16 {
                for k in (0..n).step_by(2) {
                    let v = s.vreg(vdata + k as u64 / 2);
                    let lo = half(&format!("{r}.{}", ["x", "y", "z", "w"][sel(k) as usize]));
                    let hi = if k + 1 < n { half(&format!("{r}.{}", ["x", "y", "z", "w"][sel(k + 1) as usize])) } else { "0u".into() };
                    s.line(&format!("{v} = select({a}, ({lo} & 0xFFFFu) | ({hi} << 16), {v});"));
                }
            } else {
                for k in 0..n {
                    let v = s.vreg(vdata + k as u64);
                    s.line(&format!("{v} = select({a}, {r}.{}, {v});", ["x", "y", "z", "w"][sel(k) as usize]));
                }
            }
        };
        let f16 = |e: &str| format!("f32tof16(asfloat({e}))");

        if sampling {
            if matches!(dim, 6 | 7) {
                return Err("MIMG sample MSAA");
            }
            let bias = i_bias.map(|i| compf(self, i));
            let cmp = i_cmp.map(|i| compf(self, i));
            let grads = if has_d {
                let dx: Vec<String> = (0..grad_n as usize).map(|k| compf(self, i_grad + k)).collect();
                let dy: Vec<String> = (0..grad_n as usize).map(|k| compf(self, i_grad + grad_n as usize + k)).collect();
                Some((dx, dy))
            } else {
                None
            };
            let coords: Vec<String> = (0..body as usize).map(|k| compf(self, i_body + k)).collect();
            let lod = i_extra.map(|i| compf(self, i));
            let cl = i_clamp.map(|i| compf(self, i));
            // the clamp overloads take an offset first (none for cubes)
            let zoff = match dim {
                0 | 4 => Some("0"),
                1 | 5 => Some("int2(0, 0)"),
                2 => Some("int3(0, 0, 0)"),
                _ => None,
            };
            let tail = |args: String| -> String {
                match (&cl, zoff) {
                    (Some(c), Some(z)) => format!("{args}, {z}, {c}"),
                    (Some(c), None) => format!("{args}, {c}"),
                    _ => args,
                }
            };
            let s3 = self.sreg(ssamp + 3);
            // texel offsets come from a VGPR (6-bit fields); SM 6.6 takes only immediate offsets, so
            // the coordinates move by offset / size of the sampled mip (exact for lz / integer l /
            // gather; an implicit LOD with a linear mip filter is sampled per mip further down)
            let offset = if has_o {
                if dim == 3 {
                    return Err("MIMG offset cube");
                }
                let o = compu(self, 0);
                Some(o)
            } else {
                None
            };
            let coord0 = sample_coord(dim, &coords);
            let coords_unmoved = coords.clone();
            let coords: Vec<String> = if offset.is_some() { moved_coords(dim, &coords, &format!("{t}_o")) } else { coords };
            let (ty, coord) = match dim {
                0 => ("Texture1D<float4>", coords[0].clone()),
                1 => ("Texture2D<float4>", format!("float2({}, {})", coords[0], coords[1])),
                2 => ("Texture3D<float4>", format!("float3({}, {}, {})", coords[0], coords[1], coords[2])),
                // every cube T# is a cube array view; the face coordinate is face + 8 · slice
                3 => ("TextureCubeArray<float4>", format!("float4(cube_dir({0}, {1}, {2}), cube_slice({2}))", coords[0], coords[1], coords[2])),
                4 => ("Texture1DArray<float4>", format!("float2({}, round({}))", coords[0], coords[1])),
                5 => ("Texture2DArray<float4>", format!("float3({}, {}, round({}))", coords[0], coords[1], coords[2])),
                _ => return Err("MIMG dim"),
            };
            let gather_lod = lod.as_ref().filter(|_| base.starts_with("gather4") && matches!(dim, 1 | 5));
            if f("UNORM") != 0 && dim != 3 && gather_lod.is_none() {
                return Err("MIMG unorm");
            }
            let samp = if has_c { "SamplerComparisonState" } else { "SamplerState" };
            self.line(&format!("{ty} {t}_T = ResourceDescriptorHeap[NonUniformResourceIndex({tw0})];"));
            let sampler = self.sampler_ref(d.pc, has_c, &s3);
            self.line(&format!("{samp} {t}_S = {sampler};"));
            if let (Some(o), None) = (&offset, gather_lod) {
                // the mip the console reads: the given LOD, else that of the given gradients or the
                // pixel's own (none outside PS), plus the bias
                let level = if has_lz || base.starts_with("gather4") {
                    "0u".to_string()
                } else if let Some(l) = &lod {
                    format!("(uint)max(round({l}), 0.0f)")
                } else if grads.is_none() && bias.is_none() && !(ps && has_c) {
                    if ps { format!("(uint)max(round({t}_T.CalculateLevelOfDetail({t}_S, {coord0})), 0.0f)") } else { "0u".to_string() }
                } else {
                    // mip 0's size for the gradients' LOD, and the view's levels: a bias can pass the last
                    self.texel_offset(&t, dim, o, "0u", "0");
                    // S# word 1: MIN_LOD [11:0], MAX_LOD [23:12] (4.8), applied after the bias
                    let w1 = match self.static_ss.get(&d.pc) {
                        Some(w) => format!("{}u", w[1]),
                        None => self.sreg(ssamp + 1),
                    };
                    let size = [format!("{t}_w0"), format!("{t}_h0"), format!("{t}_d0")];
                    let len = |x: &[String]| format!("length(float{}({}))", x.len(), x.iter().zip(&size).map(|(a, w)| format!("{a} * (float){w}")).collect::<Vec<_>>().join(", "));
                    let grad_lod = |dx: &[String], dy: &[String]| format!("log2(max(max({}, {}), 1e-8f))", len(dx), len(dy));
                    // the LOD before any clamp, so that the bias sees a magnified (negative) one;
                    // CalculateLevelOfDetail takes no comparison sampler: the screen derivatives
                    let screen = |op: &str| (0..[1, 2, 3, 3, 1, 2][dim as usize]).map(|k| format!("{op}({})", coords_unmoved[k])).collect::<Vec<_>>();
                    let l = match &grads {
                        Some((dx, dy)) => grad_lod(dx, dy),
                        None if ps && has_c => grad_lod(&screen("ddx"), &screen("ddy")),
                        None if ps => format!("{t}_T.CalculateLevelOfDetailUnclamped({t}_S, {coord0})"),
                        None => "0.0f".to_string(),
                    };
                    let l = match &bias {
                        Some(b) => format!("{l} + {b}"),
                        None => l,
                    };
                    let lod_min = format!("(float)(({w1}) & 0xFFFu) / 256.0f");
                    let lod_max = format!("(float)((({w1}) >> 12) & 0xFFFu) / 256.0f");
                    format!("min((uint)round(clamp({l}, {lod_min}, max({lod_min}, {lod_max}))), max({t}_n0, 1u) - 1u)")
                };
                self.texel_offset(&t, dim, o, &level, "");
            }
            let gather = base.starts_with("gather4");
            let call = if gather {
                if comps.len() != 1 {
                    return Err("gather4 dmask");
                }
                let ch = ["Red", "Green", "Blue", "Alpha"][comps[0] as usize];
                match (&cmp, gather_lod) {
                    (_, Some(level)) => {
                        let [w0, w1, w2, w3] = match self.static_ss.get(&d.pc) {
                            Some(w) => w.map(|x| format!("{x}u")),
                            None => [self.sreg(ssamp), self.sreg(ssamp + 1), self.sreg(ssamp + 2), s3],
                        };
                        let dims = |m: &str| {
                            let layer = if dim == 5 { format!("{t}_gd, ") } else { String::new() };
                            format!("{t}_T.GetDimensions({m}, {t}_gw, {t}_gh, {layer}{t}_gn);")
                        };
                        self.line(&format!("uint {t}_gw = 1u, {t}_gh = 1u, {t}_gd = 1u, {t}_gn = 1u; {}", dims("0u")));
                        self.line(&format!("float {t}_gt = (float)(({tw1} >> 8) & 4095u) / 256.0f;"));
                        self.line(&format!(
                            "float {t}_glo = (float)({w1} & 4095u) / 256.0f; float {t}_ghi = (float)(({w1} >> 12) & 4095u) / 256.0f; float {t}_gb = (float)(((int)({w2} << 18)) >> 18) / 256.0f;"
                        ));
                        self.line(&format!(
                            "float {t}_gm = max(clamp({level} + {t}_gb, {t}_glo, max({t}_glo, {t}_ghi)), {t}_gt); uint {t}_gl = min((uint)floor((({w2} >> 26) & 3u) == 0u ? {t}_gt : {t}_gm + 0.501953125f), max({t}_gn, 1u) - 1u); {}",
                            dims(&format!("{t}_gl"))
                        ));
                        let offset = offset.as_ref().map(|o| format!(" + int2(((int)({o} << 26)) >> 26, ((int)({o} << 18)) >> 26)")).unwrap_or_default();
                        let scale = if f("UNORM") == 0 { format!(" * ((({w0} >> 15) & 1u) == 0u ? float2({t}_gw, {t}_gh) : float2(1.0f, 1.0f))") } else { String::new() };
                        self.line(&format!(
                            "int2 {t}_gp = int2(floor(float2({}, {}){scale} - 0.5f)){offset}; int2 {t}_gs = int2(max({t}_gw, 1u), max({t}_gh, 1u));",
                            coords_unmoved[0], coords_unmoved[1]
                        ));
                        self.line(&format!(
                            "int4 {t}_ga = int4(gather_axis({t}_gp.x, {t}_gs.x, {w0} & 7u), gather_axis({t}_gp.x + 1, {t}_gs.x, {w0} & 7u), gather_axis({t}_gp.y, {t}_gs.y, ({w0} >> 3) & 7u), gather_axis({t}_gp.y + 1, {t}_gs.y, ({w0} >> 3) & 7u));"
                        ));
                        let c = ["r", "g", "b", "a"][comps[0] as usize];
                        let border = if c == "a" { format!("((({w3} >> 30) - 1u < 2u) ? 1.0f : 0.0f)") } else { format!("(({w3} >> 30) == 2u ? 1.0f : 0.0f)") };
                        let (load, layer) = if dim == 5 {
                            self.line(&format!("int {t}_ga_layer = clamp((int)round({}), 0, (int)max({t}_gd, 1u) - 1);", coords_unmoved[2]));
                            ("int4", format!(", {t}_ga_layer"))
                        } else {
                            ("int3", String::new())
                        };
                        let tap = |x: char, y: char| {
                            let (x, y) = (format!("{t}_ga.{x}"), format!("{t}_ga.{y}"));
                            let value = format!("(({x} < 0 || {y} < 0) ? {border} : {t}_T.Load({load}({x}, {y}{layer}, (int){t}_gl)).{c})");
                            match &cmp {
                                Some(z) => format!("gather_compare({z}, {value}, ({w0} >> 12) & 7u)"),
                                None => value,
                            }
                        };
                        format!("float4({}, {}, {}, {})", tap('x', 'w'), tap('y', 'w'), tap('y', 'z'), tap('x', 'z'))
                    }
                    (Some(z), _) => format!("{t}_T.GatherCmp{ch}({t}_S, {coord}, {z})"),
                    (None, _) => {
                        let typed = |vt: &str, v: &str| format!("{} {t}_T{v} = ResourceDescriptorHeap[NonUniformResourceIndex({tw0})]; {t}_gi = asuint({t}_T{v}.Gather{ch}({t}_S, {coord}));", ty.replace("float4", vt));
                        self.line(&format!("uint {t}_gc = img_cls(({tw1} >> 20) & 0x1FFu); uint4 {t}_gi;"));
                        self.line(&format!(
                            "if ({t}_gc == 1u) {{ {} }} else if ({t}_gc == 2u) {{ {} }} else {{ {t}_gi = asuint({t}_T.Gather{ch}({t}_S, {coord})); }}",
                            typed("uint4", "u"),
                            typed("int4", "i")
                        ));
                        format!("asfloat({t}_gi)")
                    }
                }
            } else {
                // outside PS there are no implicit derivatives: LOD 0 (bias = LOD), raised by the clamp
                let floor = |l: String| match &cl {
                    Some(c) => format!("max({l}, {c})"),
                    None => l,
                };
                match (&cmp, &grads, &lod, &bias) {
                    (Some(z), _, _, _) if has_lz || !ps => format!("float4({t}_T.SampleCmpLevelZero({t}_S, {coord}, {z}).xxxx)"),
                    (Some(z), _, _, _) => format!("float4({t}_T.SampleCmp({t}_S, {}).xxxx)", tail(format!("{coord}, {z}"))),
                    (None, Some((dx, dy)), _, _) => {
                        let v = |x: &[String]| match dim {
                            3 => format!("cube_face_vector(2.0f * {}, 2.0f * {}, 0.0f, {})", x[0], x[1], coords[2]),
                            _ if x.len() == 1 => x[0].clone(),
                            _ => format!("float{}({})", x.len(), x.join(", ")),
                        };
                        format!("{t}_T.SampleGrad({t}_S, {})", tail(format!("{coord}, {}, {}", v(dx), v(dy))))
                    }
                    (None, None, Some(l), _) => format!("{t}_T.SampleLevel({t}_S, {coord}, {l})"),
                    (None, None, None, Some(b)) if ps => format!("{t}_T.SampleBias({t}_S, {})", tail(format!("{coord}, {b}"))),
                    (None, None, None, Some(b)) => format!("{t}_T.SampleLevel({t}_S, {coord}, {})", floor(b.clone())),
                    _ if has_lz || !ps => format!("{t}_T.SampleLevel({t}_S, {coord}, {})", floor("0.0f".into())),
                    // implicit LOD with an offset and a linear mip filter: the console moves each of
                    // the two blended mips by the offset in its own texels – sampled per mip and
                    // blended here. Anisotropic or point-mip samplers keep the one-mip form above.
                    _ if offset.is_some() => {
                        let o = offset.clone().unwrap_or_default();
                        let (w0, w2) = match self.static_ss.get(&d.pc) {
                            Some(w) => (format!("{}u", w[0]), format!("{}u", w[2])),
                            None => (self.sreg(ssamp), self.sreg(ssamp + 2)),
                        };
                        // the level a clamp past the last mip asks for is the last mip ({t}_n: the view's levels)
                        let lod = floor(format!("{t}_T.CalculateLevelOfDetail({t}_S, {coord0})"));
                        self.line(&format!("float {t}_L = min({lod}, (float)(max({t}_n, 1u) - 1u)); float {t}_l0 = floor({t}_L);"));
                        let l1 = format!("min((uint){t}_l0 + 1u, max({t}_n, 1u) - 1u)");
                        self.texel_offset(&t, dim, &o, &format!("(uint){t}_l0"), "a");
                        self.texel_offset(&t, dim, &o, &l1, "b");
                        let c0 = sample_coord(dim, &moved_coords(dim, &coords_unmoved, &format!("{t}_oa")));
                        let c1 = sample_coord(dim, &moved_coords(dim, &coords_unmoved, &format!("{t}_ob")));
                        self.line(&format!("float4 {t}_m0 = {t}_T.SampleLevel({t}_S, {c0}, {t}_l0);"));
                        self.line(&format!("float4 {t}_m1 = {t}_T.SampleLevel({t}_S, {c1}, (float)({l1}));"));
                        self.line(&format!("float4 {t}_s1 = {t}_T.Sample({t}_S, {});", tail(coord.clone())));
                        // S# word 2: XY_MAG_FILTER [21:20], XY_MIN_FILTER [23:22], MIP_FILTER [27:26];
                        // word 0: MAX_ANISO_RATIO [11:9] – anisotropic only with an aniso min / mag
                        // filter, as `desc::sampler_d3d12` decides. A level-0 SampleLevel filters with
                        // the mag filter, so mip 0 of a minified sample needs min = mag.
                        self.line(&format!(
                            "uint {t}_mag = (({w2}) >> 20) & 3u, {t}_min = (({w2}) >> 22) & 3u; bool {t}_pm = ((({w2}) >> 26) & 3u) == 2u && !(({t}_mag >= 2u || {t}_min >= 2u) && ((({w0}) >> 9) & 7u) != 0u) && ({t}_l0 >= 1.0f || (({t}_mag | ({t}_mag >> 1)) & 1u) == (({t}_min | ({t}_min >> 1)) & 1u));"
                        ));
                        format!("({t}_pm ? lerp({t}_m0, {t}_m1, {t}_L - {t}_l0) : {t}_s1)")
                    }
                    _ => format!("{t}_T.Sample({t}_S, {})", tail(coord.clone())),
                }
            };
            self.line(&format!("uint4 {t}_r = asuint({call});"));
            let n = if gather { 4 } else { comps.len() };
            let comps2 = comps.clone();
            let sel = move |k: usize| if gather { k as u64 } else { comps2[k] };
            write_result(self, &format!("{t}_r"), n, &sel, &f16);
            return Ok(());
        }

        if base == "get_lod" {
            if !ps {
                return Err("image_get_lod outside PS");
            }
            let coords: Vec<String> = (0..body as usize).map(|k| compf(self, i_body + k)).collect();
            let (ty, coord) = match dim {
                0 => ("Texture1D<float4>", coords[0].clone()),
                1 => ("Texture2D<float4>", format!("float2({}, {})", coords[0], coords[1])),
                2 => ("Texture3D<float4>", format!("float3({}, {}, {})", coords[0], coords[1], coords[2])),
                // a cube array's level of detail takes the direction only
                3 => ("TextureCubeArray<float4>", format!("cube_dir({}, {}, {})", coords[0], coords[1], coords[2])),
                4 => ("Texture1DArray<float4>", format!("float2({}, round({}))", coords[0], coords[1])),
                5 => ("Texture2DArray<float4>", format!("float3({}, {}, round({}))", coords[0], coords[1], coords[2])),
                _ => return Err("MIMG dim"),
            };
            let s3 = self.sreg(ssamp + 3);
            self.line(&format!("{ty} {t}_T = ResourceDescriptorHeap[NonUniformResourceIndex({tw0})];"));
            let sampler = self.sampler_ref(d.pc, false, &s3);
            self.line(&format!("SamplerState {t}_S = {sampler};"));
            self.line(&format!(
                "uint4 {t}_r = asuint(float4({t}_T.CalculateLevelOfDetail({t}_S, {coord}), {t}_T.CalculateLevelOfDetailUnclamped({t}_S, {coord}), 0.0f, 0.0f));"
            ));
            let comps2 = comps.clone();
            write_result(self, &format!("{t}_r"), comps.len(), &move |k| comps2[k], &f16);
            return Ok(());
        }

        if base == "get_resinfo" {
            let mipv = compu(self, 0);
            let (ty, call) = match dim {
                0 => ("Texture1D", format!("{t}_T.GetDimensions({mipv}, {t}_w, {t}_n); {t}_h = 1u; {t}_d = 1u;")),
                1 => ("Texture2D", format!("{t}_T.GetDimensions({mipv}, {t}_w, {t}_h, {t}_n); {t}_d = 1u;")),
                2 => ("Texture3D", format!("{t}_T.GetDimensions({mipv}, {t}_w, {t}_h, {t}_d, {t}_n);")),
                // the hardware returns the layers (6 per cube), as for a 2D array
                3 => ("TextureCubeArray", format!("{t}_T.GetDimensions({mipv}, {t}_w, {t}_h, {t}_d, {t}_n); {t}_d *= 6u;")),
                4 => ("Texture1DArray", format!("{t}_T.GetDimensions({mipv}, {t}_w, {t}_d, {t}_n); {t}_h = 1u;")),
                5 => ("Texture2DArray", format!("{t}_T.GetDimensions({mipv}, {t}_w, {t}_h, {t}_d, {t}_n);")),
                _ => return Err("get_resinfo dim"),
            };
            self.line(&format!("{ty}<float4> {t}_T = ResourceDescriptorHeap[NonUniformResourceIndex({tw0})];"));
            self.line(&format!("uint {t}_w, {t}_h, {t}_d, {t}_n; {call}"));
            self.line(&format!("uint4 {t}_r = uint4({t}_w, {t}_h, {t}_d, {t}_n);"));
            let comps2 = comps.clone();
            write_result(self, &format!("{t}_r"), comps.len(), &move |k| comps2[k], &|e: &str| e.to_string());
            return Ok(());
        }

        // integer coordinates for load / store / atomics
        let ic: Vec<String> = (0..body as usize).map(|k| compu(self, i_body + k)).collect();
        let mip = i_extra.map(|i| compu(self, i)).unwrap_or("0u".into());
        let (rty, icoord, load_arg) = match dim {
            0 => ("1D", format!("int({})", ic[0]), format!("int2({}, {mip})", ic[0])),
            1 => ("2D", format!("int2({}, {})", ic[0], ic[1]), format!("int3({}, {}, {mip})", ic[0], ic[1])),
            2 => ("3D", format!("int3({}, {}, {})", ic[0], ic[1], ic[2]), format!("int4({}, {}, {}, {mip})", ic[0], ic[1], ic[2])),
            4 => ("1DArray", format!("int2({}, {})", ic[0], ic[1]), format!("int3({}, {}, {mip})", ic[0], ic[1])),
            5 | 3 => ("2DArray", format!("int3({}, {}, {})", ic[0], ic[1], ic[2]), format!("int4({}, {}, {}, {mip})", ic[0], ic[1], ic[2])),
            6 => ("2DMS", format!("int2({}, {})", ic[0], ic[1]), String::new()),
            _ => return Err("MIMG dim"),
        };
        if dim == 3 && base.starts_with("load") {
            return Err("image_load cube");
        }
        self.line(&format!("uint {t}_cls = img_cls(({tw1} >> 20) & 0x1FFu);"));
        match base {
            "load" | "load_mip" => {
                self.line(&format!("uint4 {t}_r;"));
                let ld = if dim == 6 { format!("{t}_T.Load({icoord}, {})", ic.get(2).cloned().unwrap_or("0u".into())) } else { format!("{t}_T.Load({load_arg})") };
                let tex = |vt: &str| format!("Texture{rty}<{vt}4> {t}_T = ResourceDescriptorHeap[NonUniformResourceIndex({tw0})];");
                self.line(&format!(
                    "if ({t}_cls == 1u) {{ {} {t}_r = {ld}; }} else if ({t}_cls == 2u) {{ {} {t}_r = asuint({ld}); }} else {{ {} {t}_r = asuint({ld}); }}",
                    tex("uint"),
                    tex("int"),
                    tex("float")
                ));
                let cls = format!("{t}_cls");
                let half = move |e: &str| format!("(({cls} == 0u) ? f32tof16(asfloat({e})) : ({e} & 0xFFFFu))");
                let comps2 = comps.clone();
                write_result(self, &format!("{t}_r"), comps.len(), &move |k| comps2[k], &half);
            }
            "store" | "store_mip" => {
                if base == "store_mip" {
                    return Err("image_store_mip");
                }
                if let Some(line) = self.material_gate.as_ref().and_then(|gate| gate.store(self.cur_pc, dim, &tw0, &icoord, act)) { self.line(&line); }
                let mut vals = Vec::new();
                for c in 0..4u64 {
                    vals.push(match comps.iter().position(|&x| x == c) {
                        Some(k) if d16 => {
                            let v = self.vreg(vdata + k as u64 / 2);
                            let hpart = format!("(({v} >> {}u) & 0xFFFFu)", 16 * (k % 2));
                            format!("(({t}_cls == 0u) ? asuint(f16tof32({hpart})) : {hpart})")
                        }
                        Some(k) => self.vreg(vdata + k as u64),
                        None => "0u".into(),
                    });
                }
                let v4 = format!("uint4({})", vals.join(", "));
                let uav = |vt: &str| format!("RWTexture{rty}<{vt}4> {t}_U = ResourceDescriptorHeap[NonUniformResourceIndex({tw0} + 1u)];");
                let f4 = scrubbed(&format!("asfloat({v4})"), &v4, "(float4)0", "a float image store");
                self.line(&format!(
                    "if ({act}) {{ if ({t}_cls == 1u) {{ {} {t}_U[{icoord}] = {v4}; }} else if ({t}_cls == 2u) {{ {} {t}_U[{icoord}] = (int4){v4}; }} else {{ {} {t}_U[{icoord}] = {f4}; }} }}",
                    uav("uint"),
                    uav("int"),
                    uav("float")
                ));
            }
            _ if matches!(base, "atomic_fcmpswap" | "atomic_fmin" | "atomic_fmax") => {
                let (v, cmp) = (self.vreg(vdata), self.vreg(vdata + 1));
                let dst = format!("{t}_U[{icoord}]");
                let old = format!("{t}_old");
                let float = rmw32(&base[7..], &At::FloatRef(dst.clone()), &v, &cmp, &old, &t).ok_or("image_atomic")?;
                let raw = rmw32(&base[7..], &At::Ref(dst), &v, &cmp, &old, &t).ok_or("image_atomic")?;
                let view = |ty| format!("RWTexture{rty}<{ty}> {t}_U = ResourceDescriptorHeap[NonUniformResourceIndex({tw0} + 1u)];");
                self.line(&format!(
                    "uint {old} = 0u; if ({act}) {{ if ({t}_cls == 0u) {{ {} {float} }} else {{ {} {raw} }} }}",
                    view("float"), view("uint")
                ));
                if f("GLC") == 1 {
                    self.line(&format!("if ({act}) {v} = {old};"));
                }
            }
            _ if base.starts_with("atomic_") && matches!(&base[7..], "cmpswap" | "sub" | "inc" | "dec") => {
                // the operations without an int view: on the uint texel (CAS loops where needed)
                let (v, cmp) = (self.vreg(vdata), self.vreg(vdata + 1));
                self.line(&format!("RWTexture{rty}<uint> {t}_U = ResourceDescriptorHeap[NonUniformResourceIndex({tw0} + 1u)];"));
                self.line(&format!("uint {t}_old = 0u;"));
                let body = rmw32(&base[7..], &At::Ref(format!("{t}_U[{icoord}]")), &v, &cmp, &format!("{t}_old"), &t).ok_or("image_atomic")?;
                self.line(&format!("if ({act}) {{ {body} }}"));
                if f("GLC") == 1 {
                    self.line(&format!("if ({act}) {v} = {t}_old;"));
                }
            }
            _ if base.starts_with("atomic_") => {
                let op = match &base[7..] {
                    "add" => "InterlockedAdd",
                    "smin" | "umin" => "InterlockedMin",
                    "smax" | "umax" => "InterlockedMax",
                    "and" => "InterlockedAnd",
                    "or" => "InterlockedOr",
                    "xor" => "InterlockedXor",
                    "swap" => "InterlockedExchange",
                    _ => return Err("image_atomic"),
                };
                let signed = base.ends_with("smin") || base.ends_with("smax");
                let v = self.vreg(vdata);
                let vt = if signed { "int" } else { "uint" };
                let val = if signed { format!("(int){v}") } else { v.clone() };
                self.line(&format!("RWTexture{rty}<{vt}> {t}_U = ResourceDescriptorHeap[NonUniformResourceIndex({tw0} + 1u)];"));
                self.line(&format!("{vt} {t}_old = 0;"));
                self.line(&format!("if ({act}) {{ {op}({t}_U[{icoord}], {val}, {t}_old); }}"));
                if f("GLC") == 1 {
                    self.line(&format!("if ({act}) {v} = (uint){t}_old;"));
                }
            }
            _ => return Err("MIMG"),
        }
        Ok(())
    }

    // ---------------------------------------------------------------- vector ALU

    /// Source/output modifiers of a VALU instruction, wherever the encoding keeps them.
    fn mods(d: &Decoded) -> Mods {
        let fv = |e: &Encoding, n: &str| rdna2::field_value(e, &d.words, n).unwrap_or(0);
        let bit = |e: &Encoding, n: &str| fv(e, n) == 1;
        match d.variant {
            Variant::Sdwa => match ext_encoding(d) {
                Some(e) => Mods {
                    abs: [bit(e, "SRC0_ABS"), bit(e, "SRC1_ABS"), false],
                    neg: [bit(e, "SRC0_NEG"), bit(e, "SRC1_NEG"), false],
                    omod: fv(e, "OMOD"),
                    clamp: bit(e, "CLAMP"),
                    opsel: 0,
                },
                None => Mods::default(),
            },
            Variant::Dpp16 => match ext_encoding(d) {
                Some(e) => Mods {
                    abs: [bit(e, "SRC0_ABS"), bit(e, "SRC1_ABS"), false],
                    neg: [bit(e, "SRC0_NEG"), bit(e, "SRC1_NEG"), false],
                    ..Default::default()
                },
                None => Mods::default(),
            },
            Variant::Dpp8 => Mods::default(),
            Variant::Plain => {
                let e = d.enc;
                let (abs, neg) = (fv(e, "ABS"), fv(e, "NEG"));
                Mods {
                    abs: [abs & 1 == 1, abs >> 1 & 1 == 1, abs >> 2 & 1 == 1],
                    neg: [neg & 1 == 1, neg >> 1 & 1 == 1, neg >> 2 & 1 == 1],
                    omod: fv(e, "OMOD"),
                    clamp: bit(e, "CLAMP"),
                    opsel: fv(e, "OP_SEL"),
                }
            }
        }
    }

    /// Float view of source `i` with abs/neg.
    fn fsrc(m: &Mods, i: usize, u: &str) -> String {
        let mut s = format!("asfloat({u})");
        if m.abs[i] {
            s = format!("abs({s})");
        }
        if m.neg[i] {
            s = format!("(-{s})");
        }
        s
    }

    fn sign_mods(m: &Mods, i: usize, bits: &str, sign: u32) -> String {
        let mut expr = bits.to_owned();
        if m.abs[i] {
            expr = format!("({expr} & {:#X}u)", !sign);
        }
        if m.neg[i] {
            expr = format!("({expr} ^ {sign:#X}u)");
        }
        expr
    }

    /// Float result with output modifiers, as u32.
    fn fres(m: &Mods, e: &str) -> String {
        format!("asuint({})", Self::out_mods(m, e))
    }

    /// The output modifiers on an f32 expression: omod, then clamp.
    fn out_mods(m: &Mods, e: &str) -> String {
        let s = match m.omod {
            1 => format!("(({e}) * 2.0f)"),
            2 => format!("(({e}) * 4.0f)"),
            3 => format!("(({e}) * 0.5f)"),
            _ => format!("({e})"),
        };
        if m.clamp {
            format!("saturate({s})")
        } else {
            s
        }
    }

    /// u32 source expressions in operand order; SGPR-pair masks come as "lo|hi".
    /// SDWA selects/extends its two sources, DPP reads src0 from another lane.
    fn sources(&mut self, d: &Decoded, ins: &[&Operand], src_f16: bool) -> Result<Vec<String>, &'static str> {
        let mut u = Vec::new();
        for o in ins {
            if (d.variant != Variant::Plain && o.field == Some("SRC0")) || (d.variant == Variant::Sdwa && o.field == Some("VSRC1")) {
                u.push("0u".into()); // replaced below
                continue;
            }
            match o.ty {
                "OPR_SREG" | "OPR_VCC" if o.size == 64 => {
                    let (l, h) = self.read64(d, o, false).ok_or("op")?;
                    u.push(format!("{l}|{h}"));
                }
                _ if o.size == 64 => return Err("operand 64-bit"),
                _ => u.push(self.read(d, o, src_f16).ok_or("op")?),
            }
        }
        match d.variant {
            Variant::Plain => {}
            Variant::Sdwa => {
                let e = ext_encoding(d).ok_or("SDWA")?;
                let fv = |n: &str| rdna2::field_value(e, &d.words, n).unwrap_or(0);
                let s0 = if fv("S0") == 1 { self.code32(fv("VSRC0"), None, src_f16).ok_or("op")? } else { self.vreg(fv("VSRC0")) };
                if !u.is_empty() {
                    u[0] = format!("sdwa_sel({s0}, {}u, {})", fv("SRC0_SEL"), fv("SRC0_SEXT") == 1);
                }
                if d.enc.field("VSRC1").is_some() && u.len() > 1 {
                    let v1 = fv("VSRC1");
                    let s1 = if fv("S1") == 1 { self.code32(v1, None, src_f16).ok_or("op")? } else { self.vreg(v1) };
                    u[1] = format!("sdwa_sel({s1}, {}u, {})", fv("SRC1_SEL"), fv("SRC1_SEXT") == 1);
                }
            }
            Variant::Dpp16 | Variant::Dpp8 => {
                let e = ext_encoding(d).ok_or("DPP")?;
                let fv = |n: &str| rdna2::field_value(e, &d.words, n).unwrap_or(0);
                let v = self.vreg(fv("VSRC0"));
                let (el, eh) = (self.sreg(126), self.sreg(127));
                let eh = if self.opt.wave64 { eh } else { "0u".into() };
                let t = self.t();
                if d.variant == Variant::Dpp16 {
                    let ctrl = fv("DPP_CTRL");
                    let (fi, bound) = (fv("FI") == 1, fv("BOUND_CTRL") == 1);
                    let src = dpp16_src(ctrl).ok_or("DPP_CTRL")?;
                    self.line(&format!("int {t}_l = {src};"));
                    self.line(&format!(
                        "bool {t}_ok = and({t}_l >= 0, or({fi}, lanebit_at({el}, {eh}, (uint){t}_l)));"
                    ));
                    let read = match self.quad_read(&v, dpp16_quad(ctrl)) {
                        Some(q) => q,
                        None => format!("{}({v}, (uint)max({t}_l, 0))", self.rla_half_fn()),
                    };
                    self.line(&format!("uint {t} = {read};"));
                    let (rm, bm) = (fv("ROW_MASK"), fv("BANK_MASK"));
                    // write enable: row/bank masks, and an invalid source either reads 0 (bound_ctrl) or disables
                    let mut en = vec![if rm == 0xF { "lane_id < 64u".to_string() } else { format!("(({rm}u >> (lane_id >> 4)) & 1u) != 0u") }];
                    if bm != 0xF {
                        en.push(format!("(({bm}u >> ((lane_id >> 2) & 3u)) & 1u) != 0u"));
                    }
                    if bound {
                        self.line(&format!("{t} = select({t}_ok, {t}, 0u);"));
                    } else {
                        en.push(format!("{t}_ok"));
                    }
                    self.dpp_enable = Some(en.into_iter().reduce(|a, b| format!("and({a}, {b})")).unwrap());
                } else {
                    let sel: u64 = (0..8).map(|i| fv(&format!("LANE_SEL_{i}")) << (3 * i)).sum();
                    let fi = rdna2::field_value(d.enc, &d.words, "SRC0").unwrap_or(0) == 0xEA;
                    self.line(&format!("uint {t}_l = (lane_id & ~7u) | (({sel}u >> (3u * (lane_id & 7u))) & 7u);"));
                    let read = match self.quad_read(&v, quad_pattern(8, |i| Some(dpp8_lane(sel, i)))) {
                        Some(q) => q,
                        None => format!("{}({v}, {t}_l)", self.rla_half_fn()),
                    };
                    self.line(&format!("uint {t} = {read};"));
                    if !fi {
                        self.line(&format!("{t} = select(lanebit_at({el}, {eh}, {t}_l), {t}, 0u);"));
                    }
                }
                if !u.is_empty() {
                    u[0] = t;
                }
            }
        }
        Ok(u)
    }

    /// Write a VALU result, honouring SDWA dst_sel/dst_unused and DPP write enables.
    fn vwrite(&mut self, d: &Decoded, dst: &Dst, val: &str) {
        let mut val = val.to_string();
        if d.variant == Variant::Sdwa {
            if let (Some(e), Dst::V(n)) = (ext_encoding(d), dst) {
                let fv = |k: &str| rdna2::field_value(e, &d.words, k).unwrap_or(0);
                if e.field("DST_SEL").is_some() {
                    let cur = self.vreg(*n);
                    val = format!("sdwa_dst({val}, {cur}, {}u, {}u)", fv("DST_SEL"), fv("DST_UNUSED"));
                }
            }
        }
        match (self.dpp_enable.take(), dst) {
            (Some(en), Dst::V(n)) => {
                let v = self.vreg(*n);
                let a = self.act();
                self.line(&format!("{v} = select(and({a}, {en}), {val}, {v});"));
            }
            _ => self.write32(dst, &val),
        }
    }

    /// VOP3P packed math (two 16-bit halves; op_sel picks the source half for the low result,
    /// op_sel_hi for the high one; neg / neg_hi per half), v_pk_fmac_f16 (VOP2) and the dots.
    fn valu_pk(&mut self, d: &Decoded, name: &str) -> Result<(), &'static str> {
        if d.variant != Variant::Plain {
            return Err("VOP3P SDWA/DPP");
        }
        let (outs, ins) = Self::ops(d);
        let vop3p = d.enc.name == "ENC_VOP3P";
        let fv = |n: &str| rdna2::field_value(d.enc, &d.words, n).unwrap_or(0);
        let (sel, sel_hi) = if vop3p { (fv("OP_SEL"), fv("OP_SEL_HI") | fv("OP_SEL_HI_2") << 2) } else { (0, 0b111) };
        let (neg, neg_hi) = if vop3p { (fv("NEG"), fv("NEG_HI")) } else { (0, 0) };
        let clamp = vop3p && fv("CLAMP") == 1;
        let u: Vec<_> = ins
            .iter()
            .map(|o| {
                let half = name.ends_with("_f16") && !(name == "v_dot2_f32_f16" && o.field == Some("SRC2"));
                self.read(d, o, half).ok_or("op")
            })
            .collect::<Result<_, _>>()?;
        let dst = outs.first().map(|o| Self::dst_of(d, o)).unwrap_or(Dst::Null);
        let cur = match &dst {
            Dst::V(n) => self.vreg(*n),
            _ => "0u".into(),
        };
        let src = |i: usize| u.get(i).cloned().unwrap_or_else(|| "0u".into());
        let h = |i: usize, hi: bool| -> String {
            let s = src(i);
            if (if hi { sel_hi } else { sel }) >> i & 1 == 1 {
                format!("(({s}) >> 16)")
            } else {
                format!("(({s}) & 0xFFFFu)")
            }
        };
        let fh = |i: usize, hi: bool| -> String {
            let v = format!("f16tof32({})", h(i, hi));
            if (if hi { neg_hi } else { neg }) >> i & 1 == 1 {
                format!("(-{v})")
            } else {
                v
            }
        };
        let si = |i: usize, hi: bool| format!("(((int)({} << 16)) >> 16)", h(i, hi));
        let dyn_rm = self.dynamic_f16_rm;
        let fr = |e: String| {
            let s = if clamp { format!("saturate({e})") } else { e };
            to_f16_expr(dyn_rm, &s)
        };
        let t = self.t();
        // dot products: one 32-bit result
        let dot: Option<String> = match name {
            "v_dot2_f32_f16" => {
                let mut c = format!("asfloat({})", src(2));
                if neg >> 2 & 1 == 1 {
                    c = format!("(-{c})");
                }
                let e = format!("mad({}, {}, mad({}, {}, {c}))", fh(0, true), fh(1, true), fh(0, false), fh(1, false));
                Some(if clamp { format!("asuint(saturate({e}))") } else { format!("asuint({e})") })
            }
            "v_dot2c_f32_f16" => Some(format!("asuint(mad({}, {}, mad({}, {}, asfloat({cur}))))", fh(0, true), fh(1, true), fh(0, false), fh(1, false))),
            // the packed 8-bit dot products as SM 6.4's intrinsics (the GPU's own instruction): FSR4's
            // network passes are thousands of them, and the shift-and-multiply form made one pass
            // 1.5 MB of DXIL that the AMD driver could not compile (E_OUTOFMEMORY)
            "v_dot4c_i32_i8" => Some(format!("(uint)dot4add_i8packed({}, {}, (int){cur})", src(0), src(1))),
            // with clamp the sum saturates: the products alone stay in range (a 16-bit pair
            // product up to 2^31 is summed in 64 bits)
            "v_dot2_i32_i16" if clamp => Some(format!(
                "sat_i32((int64_t){} * (int64_t){} + (int64_t){} * (int64_t){} + (int64_t)(int){})",
                si(0, false),
                si(1, false),
                si(0, true),
                si(1, true),
                src(2)
            )),
            "v_dot2_u32_u16" if clamp => Some(format!(
                "sat_u32((uint64_t)({} * {}) + (uint64_t)({} * {}) + (uint64_t){})",
                h(0, false),
                h(1, false),
                h(0, true),
                h(1, true),
                src(2)
            )),
            "v_dot4_u32_u8" if clamp => Some(format!("sat_u32((uint64_t)dot4_u8({}, {}, 0u) + (uint64_t){})", src(0), src(1), src(2))),
            "v_dot4_i32_i8" if clamp => Some(format!("sat_i32((int64_t)(int)dot4_i8({}, {}, 0u) + (int64_t)(int){})", src(0), src(1), src(2))),
            "v_dot8_u32_u4" if clamp => Some(format!("sat_u32((uint64_t)dot8_u4({}, {}, 0u) + (uint64_t){})", src(0), src(1), src(2))),
            "v_dot8_i32_i4" if clamp => Some(format!("sat_i32((int64_t)(int)dot8_i4({}, {}, 0u) + (int64_t)(int){})", src(0), src(1), src(2))),
            "v_dot2_i32_i16" => Some(format!("(uint)({} * {} + {} * {} + (int){})", si(0, false), si(1, false), si(0, true), si(1, true), src(2))),
            "v_dot2_u32_u16" => Some(format!("({} * {} + {} * {} + {})", h(0, false), h(1, false), h(0, true), h(1, true), src(2))),
            "v_dot4_u32_u8" => Some(format!("dot4add_u8packed({}, {}, {})", src(0), src(1), src(2))),
            "v_dot4_i32_i8" => Some(format!("(uint)dot4add_i8packed({}, {}, (int){})", src(0), src(1), src(2))),
            "v_dot8_u32_u4" => Some(format!("dot8_u4({}, {}, {})", src(0), src(1), src(2))),
            "v_dot8_i32_i4" => Some(format!("dot8_i4({}, {}, {})", src(0), src(1), src(2))),
            _ => None,
        };
        if let Some(e) = dot {
            self.line(&format!("uint {t} = {e};"));
            self.write32(&dst, &t);
            return Ok(());
        }
        let half = |hi: bool| -> Option<String> {
            let (a, b, c) = (h(0, hi), h(1, hi), h(2, hi));
            let curh = if hi { format!("({cur} >> 16)") } else { format!("({cur} & 0xFFFFu)") };
            Some(match name {
                "v_pk_add_f16" => fr(format!("{} + {}", fh(0, hi), fh(1, hi))),
                "v_pk_mul_f16" => fr(format!("{} * {}", fh(0, hi), fh(1, hi))),
                "v_pk_fma_f16" => fr(format!("mad({}, {}, {})", fh(0, hi), fh(1, hi), fh(2, hi))),
                "v_pk_fmac_f16" => fr(format!("mad({}, {}, f16tof32({curh}))", fh(0, hi), fh(1, hi))),
                "v_pk_min_f16" => fr(format!("xcl_fmin({}, {})", fh(0, hi), fh(1, hi))),
                "v_pk_max_f16" => fr(format!("xcl_fmax({}, {})", fh(0, hi), fh(1, hi))),
                // integer clamp saturates each half
                "v_pk_add_u16" if clamp => format!("min({a} + {b}, 0xFFFFu)"),
                "v_pk_sub_u16" if clamp => format!("select({a} < {b}, 0u, {a} - {b})"),
                "v_pk_add_i16" if clamp => format!("sat_i16({} + {})", si(0, hi), si(1, hi)),
                "v_pk_sub_i16" if clamp => format!("sat_i16({} - {})", si(0, hi), si(1, hi)),
                "v_pk_mul_lo_u16" if clamp => format!("min({a} * {b}, 0xFFFFu)"),
                "v_pk_mad_u16" if clamp => format!("min({a} * {b} + {c}, 0xFFFFu)"),
                "v_pk_mad_i16" if clamp => format!("sat_i16({} * {} + {})", si(0, hi), si(1, hi), si(2, hi)),
                "v_pk_add_u16" => format!("(({a} + {b}) & 0xFFFFu)"),
                "v_pk_sub_u16" => format!("(({a} - {b}) & 0xFFFFu)"),
                "v_pk_add_i16" => format!("((uint)({} + {}) & 0xFFFFu)", si(0, hi), si(1, hi)),
                "v_pk_sub_i16" => format!("((uint)({} - {}) & 0xFFFFu)", si(0, hi), si(1, hi)),
                "v_pk_mul_lo_u16" => format!("(({a} * {b}) & 0xFFFFu)"),
                "v_pk_mad_u16" => format!("(({a} * {b} + {c}) & 0xFFFFu)"),
                "v_pk_mad_i16" => format!("((uint)({} * {} + {}) & 0xFFFFu)", si(0, hi), si(1, hi), si(2, hi)),
                "v_pk_lshlrev_b16" => format!("(({b} << ({a} & 15u)) & 0xFFFFu)"),
                "v_pk_lshrrev_b16" => format!("({b} >> ({a} & 15u))"),
                "v_pk_ashrrev_i16" => format!("((uint)({} >> ({a} & 15u)) & 0xFFFFu)", si(1, hi)),
                "v_pk_max_u16" => format!("max({a}, {b})"),
                "v_pk_min_u16" => format!("min({a}, {b})"),
                "v_pk_max_i16" => format!("((uint)max({}, {}) & 0xFFFFu)", si(0, hi), si(1, hi)),
                "v_pk_min_i16" => format!("((uint)min({}, {}) & 0xFFFFu)", si(0, hi), si(1, hi)),
                _ => return None,
            })
        };
        let (lo, hi) = (half(false).ok_or("VOP3P")?, half(true).ok_or("VOP3P")?);
        self.line(&format!("uint {t} = {lo} | ({hi} << 16);"));
        self.write32(&dst, &t);
        Ok(())
    }

    /// v_movrel*: VGPR indexing with the (uniform) M0 – a switch over the registers the
    /// program uses from the base upwards.
    fn movrel(&mut self, d: &Decoded, name: &str) -> Result<(), &'static str> {
        if d.variant != Variant::Plain {
            return Err("movrel SDWA/DPP");
        }
        let f = |n: &str| rdna2::field_value(d.enc, &d.words, n).unwrap_or(0);
        let vop3 = d.enc.name == "ENC_VOP3";
        let src_code = f("SRC0");
        let vdst = f("VDST");
        let m0 = self.sreg(124);
        let act = self.act();
        let top = self.max_vgpr.max(vdst).max(src_code.saturating_sub(256));
        let _ = vop3;
        let t = self.t();
        let (rd_idx, wr_idx) = match name {
            "v_movrels_b32" => (Some(m0.clone()), None),
            "v_movreld_b32" => (None, Some(m0.clone())),
            "v_movrelsd_b32" => (Some(m0.clone()), Some(m0.clone())),
            "v_movrelsd_2_b32" => (Some(format!("({m0} & 0x3FFu)")), Some(format!("(({m0} >> 16) & 0x3FFu)"))),
            _ => return Err("movrel"),
        };
        let value = match &rd_idx {
            Some(idx) => {
                if src_code < 256 {
                    return Err("movrels: the source is not a VGPR");
                }
                let base = src_code - 256;
                let mut cases = String::new();
                for k in 0..=top.saturating_sub(base) {
                    let v = self.vreg(base + k);
                    cases.push_str(&format!(" case {k}u: {t} = {v}; break;"));
                }
                self.line(&format!("uint {t} = 0u; switch ({idx}) {{{cases} default: break; }}"));
                t.clone()
            }
            None => self.code32(src_code, d.literal, false).ok_or("op")?,
        };
        match &wr_idx {
            Some(idx) => {
                let mut cases = String::new();
                for k in 0..=top.saturating_sub(vdst) {
                    let v = self.vreg(vdst + k);
                    cases.push_str(&format!(" case {k}u: {v} = {value}; break;"));
                }
                self.line(&format!("if ({act}) {{ switch ({idx}) {{{cases} default: break; }} }}"));
            }
            None => {
                let v = self.vreg(vdst);
                self.line(&format!("if ({act}) {v} = {value};"));
            }
        }
        Ok(())
    }

    /// v_swaprel_b32: exchange the VGPR at VDST + M0[25:16] with the one at SRC0 + M0[9:0]
    /// (RDNA 2 ISA, VOP1 opcode 104), the two indices of `v_movrelsd_2_b32`. Both old values
    /// are captured before either write – an overlapping pair degenerates to a no-op. Writes
    /// honor EXEC.
    fn swaprel(&mut self, d: &Decoded) -> Result<(), &'static str> {
        if d.variant != Variant::Plain {
            return Err("swaprel SDWA/DPP");
        }
        let f = |n: &str| rdna2::field_value(d.enc, &d.words, n).unwrap_or(0);
        let vdst = f("VDST");
        let src_code = f("SRC0");
        if src_code < 256 {
            return Err("swaprel: the source is not a VGPR");
        }
        let base = src_code - 256;
        let top = self.max_vgpr.max(vdst).max(base);
        let m0 = self.sreg(124);
        let act = self.act();
        let (td, ts) = (self.t(), self.t());
        let (src_idx, dst_idx) = (format!("({m0} & 0x3FFu)"), format!("(({m0} >> 16) & 0x3FFu)"));
        // (old value, index, first register) of each side
        let sides = [(&td, &dst_idx, vdst), (&ts, &src_idx, base)];
        for (t, idx, first) in sides {
            let mut cases = String::new();
            for k in 0..=top.saturating_sub(first) {
                cases.push_str(&format!(" case {k}u: {t} = {}; break;", self.vreg(first + k)));
            }
            self.line(&format!("uint {t} = 0u; switch ({idx}) {{{cases} default: break; }}"));
        }
        // VGPR[dst] = old VGPR[src], then VGPR[src] = old VGPR[dst]
        let mut body = String::new();
        for (value, idx, first) in [(&ts, &dst_idx, vdst), (&td, &src_idx, base)] {
            let mut cases = String::new();
            for k in 0..=top.saturating_sub(first) {
                cases.push_str(&format!(" case {k}u: {} = {value}; break;", self.vreg(first + k)));
            }
            body.push_str(&format!(" switch ({idx}) {{{cases} default: break; }}"));
        }
        self.line(&format!("if ({act}) {{{body} }}"));
        Ok(())
    }

    fn valu_qsad(&mut self, d: &Decoded, name: &str) -> Result<(), &'static str> {
        if d.variant != Variant::Plain {
            return Err("quad-SAD SDWA/DPP");
        }
        let (outs, ins) = Self::ops(d);
        let wide = name == "v_mqsad_u32_u8";
        let clamp = Self::mods(d).clamp;
        let Dst::V(dst) = Self::dst_of(d, outs.first().ok_or("op")?) else {
            return Err("quad-SAD destination is not a VGPR range");
        };
        let max_dst = if wide { 252 } else { 254 };
        if dst > max_dst {
            return Err("quad-SAD destination range exceeds VGPRs");
        }
        let (lo, hi) = self.read64(d, ins.first().ok_or("op")?, false).ok_or("op")?;
        let reference = self.read(d, ins.get(1).ok_or("op")?, false).ok_or("op")?;
        let src2 = ins.get(2).ok_or("op")?;
        let sad = if name == "v_qsad_pk_u16_u8" { "sad_u8" } else { "msad_u8" };
        let t = self.t();
        self.line(&format!("uint {t}_lo = {lo}, {t}_hi = {hi}, {t}_ref = {reference};"));
        for i in 0..4 {
            let bits = i * 8;
            let window = if bits == 0 {
                format!("{t}_lo")
            } else {
                format!("(({t}_lo >> {bits}) | ({t}_hi << {}))", 32 - bits)
            };
            self.line(&format!("uint {t}_sad{i} = {sad}({window}, {t}_ref);"));
        }
        if wide {
            let src = Self::field(d, src2.field.ok_or("op")?);
            if !(256..=508).contains(&src) {
                return Err("quad-SAD accumulator is not a 4-VGPR range");
            }
            for i in 0..4 {
                let acc = self.vreg(src - 256 + i);
                let sum = format!("{acc} + {t}_sad{i}");
                let sum = if clamp { format!("sat_u32((uint64_t){acc} + {t}_sad{i})") } else { sum };
                self.line(&format!("uint {t}_r{i} = {sum};"));
            }
            for i in 0..4 {
                self.write32(&Dst::V(dst + i), &format!("{t}_r{i}"));
            }
        } else {
            let (acc_lo, acc_hi) = self.read64(d, src2, false).ok_or("op")?;
            self.line(&format!("uint {t}_r0 = pk_sad_u16({acc_lo}, {t}_sad0, {t}_sad1, {clamp});"));
            self.line(&format!("uint {t}_r1 = pk_sad_u16({acc_hi}, {t}_sad2, {t}_sad3, {clamp});"));
            self.write64(&Dst::V(dst), &format!("{t}_r0"), &format!("{t}_r1"));
        }
        Ok(())
    }

    /// 16-bit VALU (f16 / u16 / i16 / b16): sources are the low halves (VOP3 op_sel picks the
    /// high half per source), results go to the low half (op_sel[3]: high half) and the other
    /// half is preserved, as AnyPS5's `write16Bits` describes it (reference only; no code taken).
    fn valu16(&mut self, d: &Decoded, name: &str) -> Result<(), &'static str> {
        let (outs, ins) = Self::ops(d);
        let m = Self::mods(d);
        let src_f16 = name.contains("f16") && !matches!(name, "v_cvt_f16_u16" | "v_cvt_f16_i16");
        let u = self.sources(d, &ins, src_f16)?;
        let plain = d.variant == Variant::Plain;
        let half = |i: usize| -> String {
            let s = u.get(i).map(String::as_str).unwrap_or("0u");
            if plain && m.opsel >> i & 1 == 1 {
                format!("(({s}) >> 16)")
            } else {
                format!("(({s}) & 0xFFFFu)")
            }
        };
        let fh = |i: usize| -> String {
            let mut s = format!("f16tof32({})", half(i));
            if m.abs[i.min(2)] {
                s = format!("abs({s})");
            }
            if m.neg[i.min(2)] {
                s = format!("(-{s})");
            }
            s
        };
        let hb = |i: usize| -> String {
            let mut s = half(i);
            if m.abs[i.min(2)] {
                s = format!("({s} & 0x7FFFu)");
            }
            if m.neg[i.min(2)] {
                s = format!("({s} ^ 0x8000u)");
            }
            s
        };
        let si = |i: usize| format!("(((int)({} << 16)) >> 16)", half(i));
        let dyn_rm = self.dynamic_f16_rm;
        let fr = |e: String| -> String {
            let mut s = match m.omod {
                1 => format!("(({e}) * 2.0f)"),
                2 => format!("(({e}) * 4.0f)"),
                3 => format!("(({e}) * 0.5f)"),
                _ => format!("({e})"),
            };
            if m.clamp {
                s = format!("saturate({s})");
            }
            to_f16_expr(dyn_rm, &s)
        };
        let dst = outs.first().map(|o| Self::dst_of(d, o)).unwrap_or(Dst::Null);
        let cur = match &dst {
            Dst::V(n) => self.vreg(*n),
            _ => "0u".into(),
        };
        let curh = if plain && m.opsel >> 3 & 1 == 1 { format!("({cur} >> 16)") } else { format!("({cur} & 0xFFFFu)") };
        let (a, b, c) = (half(0), half(1), half(2));
        let r: String = match name {
            "v_add_f16" => fr(format!("{} + {}", fh(0), fh(1))),
            "v_sub_f16" => fr(format!("{} - {}", fh(0), fh(1))),
            "v_subrev_f16" => fr(format!("{} - {}", fh(1), fh(0))),
            "v_mul_f16" => fr(format!("{} * {}", fh(0), fh(1))),
            "v_min_f16" => fr(format!("xcl_fmin({}, {})", fh(0), fh(1))),
            "v_max_f16" => fr(format!("xcl_fmax({}, {})", fh(0), fh(1))),
            "v_fma_f16" => fr(format!("mad({}, {}, {})", fh(0), fh(1), fh(2))),
            "v_med3_f16" => fr(format!("med3f({}, {}, {})", fh(0), fh(1), fh(2))),
            "v_min3_f16" => fr(format!("xcl_fmin(xcl_fmin({}, {}), {})", fh(0), fh(1), fh(2))),
            "v_max3_f16" => fr(format!("xcl_fmax(xcl_fmax({}, {}), {})", fh(0), fh(1), fh(2))),
            "v_med3_u16" => format!("med3u({a}, {b}, {c})"),
            "v_min3_u16" => format!("min(min({a}, {b}), {c})"),
            "v_max3_u16" => format!("max(max({a}, {b}), {c})"),
            "v_med3_i16" => format!("((uint)med3i({}, {}, {}) & 0xFFFFu)", si(0), si(1), si(2)),
            "v_min3_i16" => format!("((uint)min(min({}, {}), {}) & 0xFFFFu)", si(0), si(1), si(2)),
            "v_max3_i16" => format!("((uint)max(max({}, {}), {}) & 0xFFFFu)", si(0), si(1), si(2)),
            "v_frexp_mant_f16" => fr(format!("frexp_mant({})", fh(0))),
            "v_frexp_exp_i16_f16" => format!("((uint)frexp_exp({}) & 0xFFFFu)", fh(0)),
            "v_cndmask_b16" => return Err("VALU 16-bit"),
            "v_mad_f16" => {
                let rm = if dyn_rm { "xcl_fp16_rm" } else { "0u" };
                fr(format!("mad_nf_f16({}, {}, {}, {rm})", fh(0), fh(1), fh(2)))
            }
            "v_fmac_f16" => fr(format!("mad({}, {}, f16tof32({curh}))", fh(0), fh(1))),
            "v_fmamk_f16" => fr(format!("mad({}, f16tof32({} & 0xFFFFu), {})", fh(0), u[1], fh(2))),
            "v_fmaak_f16" => fr(format!("mad({}, {}, f16tof32({} & 0xFFFFu))", fh(0), fh(1), u[2])),
            "v_ldexp_f16" => fr(format!("ldexp_f({}, {})", fh(0), si(1))),
            "v_rcp_f16" => fr(format!("rcp({})", fh(0))),
            "v_rsq_f16" => fr(format!("rsqrt({})", fh(0))),
            "v_sqrt_f16" => fr(format!("sqrt({})", fh(0))),
            "v_log_f16" => fr(format!("log2({})", fh(0))),
            "v_exp_f16" => fr(format!("exp2({})", fh(0))),
            "v_sin_f16" => fr(format!("trig_turns({}, false)", fh(0))),
            "v_cos_f16" => fr(format!("trig_turns({}, true)", fh(0))),
            "v_fract_f16" => fr(format!("fract_f({}, f16tof32(0x3BFFu))", fh(0))),
            "v_floor_f16" => fr(format!("floor({})", fh(0))),
            "v_ceil_f16" => fr(format!("ceil({})", fh(0))),
            "v_trunc_f16" => fr(format!("trunc({})", fh(0))),
            "v_rndne_f16" => fr(format!("round({})", fh(0))),
            "v_cvt_f16_u16" => fr(format!("(float){a}")),
            "v_cvt_f16_i16" => fr(format!("(float){}", si(0))),
            "v_cvt_u16_f16" => format!("(cvt_u32({}) > 0xFFFFu ? 0xFFFFu : cvt_u32({}))", fh(0), fh(0)),
            "v_cvt_i16_f16" => format!("sat_i16(cvt_i32({}))", fh(0)),
            // f16 → unorm16 / snorm16: exact RNE on raw binary16 bits (avoids fp32 double-rounding & clamp(NaN))
            "v_cvt_norm_u16_f16" => format!("cvt_norm_u16_f16({})", hb(0)),
            "v_cvt_norm_i16_f16" => format!("cvt_norm_i16_f16({})", hb(0)),
            "v_add_nc_u16" | "v_add_u16" if m.clamp => format!("min({a} + {b}, 0xFFFFu)"),
            "v_sub_nc_u16" | "v_sub_u16" if m.clamp => format!("select({a} < {b}, 0u, {a} - {b})"),
            "v_subrev_nc_u16" | "v_subrev_u16" if m.clamp => format!("select({b} < {a}, 0u, {b} - {a})"),
            "v_add_nc_i16" if m.clamp => format!("sat_i16({} + {})", si(0), si(1)),
            "v_sub_nc_i16" if m.clamp => format!("sat_i16({} - {})", si(0), si(1)),
            "v_add_nc_u16" | "v_add_u16" => format!("(({a} + {b}) & 0xFFFFu)"),
            "v_sub_nc_u16" | "v_sub_u16" => format!("(({a} - {b}) & 0xFFFFu)"),
            "v_subrev_nc_u16" | "v_subrev_u16" => format!("(({b} - {a}) & 0xFFFFu)"),
            "v_add_nc_i16" => format!("((uint)({} + {}) & 0xFFFFu)", si(0), si(1)),
            "v_sub_nc_i16" => format!("((uint)({} - {}) & 0xFFFFu)", si(0), si(1)),
            "v_mul_lo_u16" if m.clamp => format!("min({a} * {b}, 0xFFFFu)"),
            "v_mul_lo_u16" => format!("(({a} * {b}) & 0xFFFFu)"),
            "v_lshlrev_b16" => format!("(({b} << ({a} & 15u)) & 0xFFFFu)"),
            "v_lshrrev_b16" => format!("({b} >> ({a} & 15u))"),
            "v_ashrrev_i16" => format!("((uint)({} >> ({a} & 15u)) & 0xFFFFu)", si(1)),
            "v_max_u16" => format!("max({a}, {b})"),
            "v_min_u16" => format!("min({a}, {b})"),
            "v_max_i16" => format!("((uint)max({}, {}) & 0xFFFFu)", si(0), si(1)),
            "v_min_i16" => format!("((uint)min({}, {}) & 0xFFFFu)", si(0), si(1)),
            "v_mad_u16" if m.clamp => format!("min({a} * {b} + {c}, 0xFFFFu)"),
            "v_mad_i16" if m.clamp => format!("sat_i16({} * {} + {})", si(0), si(1), si(2)),
            "v_mad_u16" => format!("(({a} * {b} + {c}) & 0xFFFFu)"),
            "v_mad_i16" => format!("((uint)({} * {} + {}) & 0xFFFFu)", si(0), si(1), si(2)),
            _ => return Err("VALU 16-bit"),
        };
        let t = self.t();
        self.line(&format!("uint {t} = {r};"));
        if d.variant == Variant::Sdwa {
            self.vwrite(d, &dst, &t);
        } else {
            let merged = if m.opsel >> 3 & 1 == 1 { format!("({cur} & 0xFFFFu) | ({t} << 16)") } else { format!("({cur} & 0xFFFF0000u) | {t}") };
            self.vwrite(d, &dst, &merged);
        }
        Ok(())
    }

    /// 64-bit VALU: integer compares / shifts / v_mad_u64_u32 and the basic f64 operations.
    fn valu64(&mut self, d: &Decoded, name: &str) -> Result<(), &'static str> {
        let (outs, ins) = Self::ops(d);
        let m = Self::mods(d);
        if d.variant != Variant::Plain {
            return Err("64-bit SDWA/DPP");
        }
        let src_f64 = name.ends_with("_f64");
        let mut lo_hi: Vec<(String, String)> = Vec::new();
        for o in &ins {
            if o.size == 64 {
                lo_hi.push(self.read64(d, o, src_f64).ok_or("op")?);
            } else {
                let v = self.read(d, o, false).ok_or("op")?;
                lo_hi.push((v, "0u".into()));
            }
        }
        let u64v = |i: usize| format!("(((uint64_t){} << 32) | (uint64_t){})", lo_hi[i].1, lo_hi[i].0);
        // abs / neg on the sign bit, as the hardware applies them: `-x` is `fsub -0.0, x` in
        // DXIL, which leaves the sign of a NaN to the driver
        let f64v = |i: usize| {
            let hi = Self::sign_mods(&m, i, &lo_hi[i].1, 0x8000_0000);
            format!("asdouble({}, {hi})", lo_hi[i].0)
        };
        let dst = outs.first().map(|o| Self::dst_of(d, o)).unwrap_or(Dst::Null);
        let t = self.t();
        if let Some(rest) = name.strip_prefix("v_cmpx_").or_else(|| name.strip_prefix("v_cmp_")) {
            let (op, ty) = rest.rsplit_once('_').ok_or("VOPC")?;
            if op == "class" && ty == "f64" {
                let cond = format!("((({}) >> fclass64({})) & 1u) != 0u", lo_hi[1].0, f64v(0));
                let dst = if name.starts_with("v_cmpx_") { Dst::S(126) } else { dst };
                self.write_mask(&dst, &cond);
                return Ok(());
            }
            let (a, b) = match ty {
                "u64" => (u64v(0), u64v(1)),
                "i64" => (format!("(int64_t){}", u64v(0)), format!("(int64_t){}", u64v(1))),
                "f64" => (f64v(0), f64v(1)),
                _ => return Err("VOPC 64"),
            };
            let cond = if ty == "f64" {
                float_compare(op, &a, &b, "isnan_d", self.opt.nan_guards).ok_or("VOPC 64")?
            } else {
                match op {
                    "f" => "false".to_string(),
                    "lt" => format!("{a} < {b}"),
                    "eq" => format!("{a} == {b}"),
                    "le" => format!("{a} <= {b}"),
                    "gt" => format!("{a} > {b}"),
                    "ne" | "lg" => format!("{a} != {b}"),
                    "ge" => format!("{a} >= {b}"),
                    "t" | "tru" => "true".to_string(),
                    _ => return Err("VOPC 64"),
                }
            };
            let dst = if name.starts_with("v_cmpx_") { Dst::S(126) } else { dst };
            self.write_mask(&dst, &cond);
            return Ok(());
        }
        let r64: String = match name {
            "v_lshlrev_b64" => format!("({} << ({} & 63u))", u64v(1), lo_hi[0].0),
            "v_lshrrev_b64" => format!("({} >> ({} & 63u))", u64v(1), lo_hi[0].0),
            "v_ashrrev_i64" => format!("(uint64_t)((int64_t){} >> ({} & 63u))", u64v(1), lo_hi[0].0),
            "v_mad_u64_u32" | "v_mad_i64_i32" => {
                let signed = name == "v_mad_i64_i32";
                let p = if signed {
                    format!("(uint64_t)((int64_t)(int){} * (int64_t)(int){})", lo_hi[0].0, lo_hi[1].0)
                } else {
                    format!("((uint64_t){} * (uint64_t){})", lo_hi[0].0, lo_hi[1].0)
                };
                self.line(&format!("uint64_t {t}_p = {p}; uint64_t {t}_c = {};", u64v(2)));
                self.line(&format!("uint64_t {t}_w = {t}_p + {t}_c; bool {t}_ov = {t}_w < {t}_c;"));
                let sdst = outs.get(1).map(|o| Self::dst_of(d, o)).unwrap_or(Dst::Null);
                if signed {
                    // RDNA2 ISA: { D1.i1, D0.i64 } = 65'I(S0.i32) * 65'I(S1.i32) + 65'I(S2.i64).
                    // Since p fits in signed 64 bits ([-2^62 + 2^31, 2^62]), bit 64 of the 65-bit
                    // signed sum is sign(p) ^ sign(c) ^ carry_out, and signed overflow occurs iff
                    // bit 64 differs from bit 63.
                    self.line(&format!("bool {t}_s64 = ((({t}_p ^ {t}_c) >> 63) ^ select({t}_ov, 1ull, 0ull)) != 0ull;"));
                    self.write_mask(&sdst, &format!("{t}_s64"));
                } else {
                    self.write_mask(&sdst, &format!("{t}_ov"));
                }
                if !m.clamp {
                    self.write64(&dst, &format!("(uint){t}_w"), &format!("(uint)({t}_w >> 32)"));
                } else if !signed {
                    self.write64(
                        &dst,
                        &format!("select({t}_ov, 0xFFFFFFFFu, (uint){t}_w)"),
                        &format!("select({t}_ov, 0xFFFFFFFFu, (uint)({t}_w >> 32))"),
                    );
                } else {
                    self.line(&format!("bool {t}_w63 = ({t}_w >> 63) != 0ull;"));
                    self.line(&format!("bool {t}_pos = and(!{t}_s64, {t}_w63); bool {t}_neg = and({t}_s64, !{t}_w63);"));
                    self.write64(
                        &dst,
                        &format!("select({t}_pos, 0xFFFFFFFFu, select({t}_neg, 0u, (uint){t}_w))"),
                        &format!("select({t}_pos, 0x7FFFFFFFu, select({t}_neg, 0x80000000u, (uint)({t}_w >> 32)))"),
                    );
                }
                return Ok(());
            }
            _ => {
                // f64 results
                let e = match name {
                    "v_add_f64" => format!("{} + {}", f64v(0), f64v(1)),
                    "v_mul_f64" => format!("{} * {}", f64v(0), f64v(1)),
                    "v_fma_f64" => format!("fma({}, {}, {})", f64v(0), f64v(1), f64v(2)),
                    "v_min_f64" => format!("min({}, {})", f64v(0), f64v(1)),
                    "v_max_f64" => format!("max({}, {})", f64v(0), f64v(1)),
                    "v_rcp_f64" => format!("rcp_d({})", f64v(0)),
                    "v_cvt_f64_f32" => format!("(double)asfloat({})", Self::sign_mods(&m, 0, &lo_hi[0].0, 0x8000_0000)),
                    "v_cvt_f64_i32" => format!("(double)(int){}", lo_hi[0].0),
                    "v_cvt_f64_u32" => format!("(double){}", lo_hi[0].0),
                    "v_floor_f64" => format!("floor_d({})", f64v(0)),
                    "v_ceil_f64" => format!("ceil_d({})", f64v(0)),
                    "v_fract_f64" => format!("fract_d({})", f64v(0)),
                    "v_rndne_f64" => format!("round_ne_d({})", f64v(0)),
                    "v_frexp_mant_f64" => format!("frexp_mant_d({})", f64v(0)),
                    "v_sqrt_f64" => format!("sqrt_d({})", f64v(0)),
                    "v_rsq_f64" => format!("rcp_d(sqrt_d({}))", f64v(0)),
                    "v_trunc_f64" => format!("trunc_d({})", f64v(0)),
                    "v_ldexp_f64" => format!("ldexp_d({}, (int){})", f64v(0), lo_hi[1].0),
                    "v_cvt_f32_f64" => {
                        self.line(&format!("uint {t} = {};", Self::fres(&m, &format!("(float){}", f64v(0)))));
                        self.write32(&dst, &t);
                        return Ok(());
                    }
                    "v_cvt_i32_f64" => {
                        // saturating, and NaN gives 0 where clamp would give −2^31
                        self.line(&format!("double {t}_x = {};", f64v(0)));
                        self.line(&format!("uint {t} = isnan_d({t}_x) ? 0u : (uint)(int)clamp({t}_x, -2147483648.0, 2147483647.0);"));
                        self.write32(&dst, &t);
                        return Ok(());
                    }
                    "v_cvt_u32_f64" => {
                        self.line(&format!("double {t}_x = {};", f64v(0)));
                        self.line(&format!("uint {t} = isnan_d({t}_x) ? 0u : (uint)clamp({t}_x, 0.0, 4294967295.0);"));
                        self.write32(&dst, &t);
                        return Ok(());
                    }
                    "v_frexp_exp_i32_f64" => {
                        self.line(&format!("uint {t} = (uint)frexp_exp_d({});", f64v(0)));
                        self.write32(&dst, &t);
                        return Ok(());
                    }
                    _ => return Err("VALU 64-bit"),
                };
                // omod, then clamp (DXIL has a double saturate)
                let mut e = match m.omod {
                    1 => format!("(({e}) * 2.0)"),
                    2 => format!("(({e}) * 4.0)"),
                    3 => format!("(({e}) * 0.5)"),
                    _ => e,
                };
                if m.clamp {
                    e = format!("saturate({e})");
                }
                self.line(&format!("double {t}_d = {e}; uint {t}_l, {t}_h; asuint({t}_d, {t}_l, {t}_h);"));
                self.write64(&dst, &format!("{t}_l"), &format!("{t}_h"));
                return Ok(());
            }
        };
        self.line(&format!("uint64_t {t}_w = {r64};"));
        self.write64(&dst, &format!("(uint){t}_w"), &format!("(uint)({t}_w >> 32)"));
        Ok(())
    }

    fn valu(&mut self, d: &Decoded, name: &str) -> Result<(), &'static str> {
        if matches!(name, "v_qsad_pk_u16_u8" | "v_mqsad_pk_u16_u8" | "v_mqsad_u32_u8") {
            return self.valu_qsad(d, name);
        }
        if name.starts_with("v_interp_") {
            return self.interp(d, name);
        }
        let (outs, ins) = Self::ops(d);
        // 32-bit operations whose names mention 16-bit halves
        const WIDE16: &[&str] = &[
            "v_cvt_pknorm_i16_f32", "v_cvt_pknorm_u16_f32", "v_cvt_pknorm_i16_f16", "v_cvt_pknorm_u16_f16", "v_cvt_pk_u16_u32",
            "v_cvt_pk_i16_i32", "v_mad_u32_u16", "v_mad_i32_i16", "v_sad_u16", "v_sat_pk_u8_i16",
        ];
        let f16 = (name.contains("f16") || name.contains("_i16") || name.contains("_u16") || name.contains("_b16")) && !WIDE16.contains(&name);
        let cmp = name.starts_with("v_cmp");
        // inline constants are f16 patterns only where the source itself is 16-bit
        let src_f16 = matches!(name, "v_cvt_f32_f16" | "v_pack_b32_f16" | "v_cvt_pknorm_i16_f16" | "v_cvt_pknorm_u16_f16")
            || (cmp && name.ends_with("_f16"));
        let mix = name.starts_with("v_fma_mix");
        if name.starts_with("v_pk_") || name.starts_with("v_dot") {
            return self.valu_pk(d, name);
        }
        if name.starts_with("v_movrel") {
            return self.movrel(d, name);
        }
        if name == "v_swaprel_b32" {
            return self.swaprel(d);
        }
        if name == "v_swap_b32" && d.variant == Variant::Plain {
            let f = |n: &str| rdna2::field_value(d.enc, &d.words, n).unwrap_or(0);
            let s0 = f("SRC0");
            if s0 < 256 {
                return Err("v_swap_b32: SRC0 is not a VGPR");
            }
            let (x, y) = (self.vreg(f("VDST")), self.vreg(s0 - 256));
            let (t, act) = (self.t(), self.act());
            self.line(&format!("uint {t} = {x}; {x} = select({act}, {y}, {x}); {y} = select({act}, {t}, {y});"));
            return Ok(());
        }
        if d.enc.name == "ENC_VOP3P" && !mix {
            return Err("VOP3P");
        }
        if d.variant != Variant::Plain && ext_encoding(d).is_none() {
            return Err("SDWA/DPP in this encoding");
        }
        self.dpp_enable = None;
        if name.contains("f64") || name.contains("_i64") || name.contains("_u64") || name.contains("_b64") {
            return self.valu64(d, name);
        }
        if f16 && !mix && !cmp && !matches!(name, "v_cvt_f32_f16" | "v_cvt_f16_f32" | "v_cvt_pkrtz_f16_f32" | "v_pack_b32_f16") {
            return self.valu16(d, name);
        }
        let m = Self::mods(d);
        let u = self.sources(d, &ins, src_f16)?;
        if let Some(rest) = name.strip_prefix("v_cmpx_").or_else(|| name.strip_prefix("v_cmp_")) {
            return self.vopc(d, rest, name.starts_with("v_cmpx_"), &outs, &u, &m);
        }
        let dst = outs.first().map(|o| Self::dst_of(d, o)).unwrap_or(Dst::Null);
        let cur = match &dst {
            Dst::V(n) => self.vreg(*n),
            _ => "0u".into(),
        };
        let a = u.first().cloned().unwrap_or_default();
        let b = u.get(1).cloned().unwrap_or_default();
        let c = u.get(2).cloned().unwrap_or_default();
        let fs = |i: usize| Self::fsrc(&m, i, u.get(i).map(String::as_str).unwrap_or("0u"));
        let fr = |e: String| Self::fres(&m, &e);
        let wmask = if self.opt.wave64 { 63 } else { 31 };
        let res: String = match name {
            "v_mov_b32" | "v_mov_fed_b32" => Self::sign_mods(&m, 0, &a, 0x8000_0000),
            "v_not_b32" => format!("~{a}"),
            "v_bfrev_b32" => format!("reversebits({a})"),
            "v_ffbh_u32" => format!("(({a}) == 0u ? 0xFFFFFFFFu : 31u - firstbithigh({a}))"),
            "v_ffbl_b32" => format!("(({a}) == 0u ? 0xFFFFFFFFu : firstbitlow({a}))"),
            "v_ffbh_i32" => format!("ffbh_i({a})"),
            "v_cvt_f32_i32" => fr(format!("(float)(int){a}")),
            "v_cvt_f32_u32" => fr(format!("(float){a}")),
            "v_cvt_u32_f32" => format!("cvt_u32({})", fs(0)),
            "v_cvt_i32_f32" => format!("(uint)cvt_i32({})", fs(0)),
            "v_cvt_rpi_i32_f32" => format!("(uint)cvt_i32(floor({} + 0.5f))", fs(0)),
            "v_cvt_flr_i32_f32" => format!("(uint)cvt_i32(floor({}))", fs(0)),
            "v_cvt_f32_ubyte0" => fr(format!("(float)({a} & 0xFFu)")),
            "v_cvt_f32_ubyte1" => fr(format!("(float)(({a} >> 8) & 0xFFu)")),
            "v_cvt_f32_ubyte2" => fr(format!("(float)(({a} >> 16) & 0xFFu)")),
            "v_cvt_f32_ubyte3" => fr(format!("(float)({a} >> 24)")),
            "v_cvt_off_f32_i4" => fr(format!("(float)(((int)({a} << 28)) >> 28) * 0.0625f")),
            "v_cvt_f32_f16" => {
                let h = if m.opsel & 1 == 1 { format!("({a} >> 16)") } else { format!("({a} & 0xFFFFu)") };
                fr(format!("f16tof32({})", Self::sign_mods(&m, 0, &h, 0x8000)))
            }
            "v_cvt_f16_f32" => {
                // the modifiers in f32 before the rounding: the same f16 (scaling by a power of
                // two is exact, and 0 and 1 are f16 values), except where the f16 is denormal
                let h = to_f16_expr(self.dynamic_f16_rm, &Self::out_mods(&m, &fs(0)));
                if m.opsel >> 3 & 1 == 1 {
                    format!("({cur} & 0xFFFFu) | ({h} << 16)")
                } else if d.variant == Variant::Sdwa {
                    h
                } else {
                    format!("({cur} & 0xFFFF0000u) | {h}")
                }
            }
            // OMOD and VOP3 CLAMP are not applied to the packed f16x2 result on RDNA2 (Mesa ACO b63aa2bb8e)
            "v_cvt_pkrtz_f16_f32" => format!("f16_rtz({}) | (f16_rtz({}) << 16)", fs(0), fs(1)),
            "v_pack_b32_f16" => {
                let lo = if m.opsel & 1 == 1 { format!("({a} >> 16)") } else { format!("({a} & 0xFFFFu)") };
                let hi = if m.opsel & 2 == 2 { format!("({b} >> 16)") } else { format!("({b} & 0xFFFFu)") };
                format!("{lo} | ({hi} << 16)")
            }
            "v_fma_mix_f32" | "v_fma_mixlo_f16" | "v_fma_mixhi_f16" => {
                let fv = |n: &str| rdna2::field_value(d.enc, &d.words, n).unwrap_or(0);
                let (sel, hi2) = (fv("OP_SEL"), fv("OP_SEL_HI") | fv("OP_SEL_HI_2") << 2);
                let (neg, abs) = (fv("NEG"), fv("NEG_HI"));
                let src = |i: usize| -> String {
                    let raw = &u[i];
                    let mut s = if hi2 >> i & 1 == 1 {
                        if sel >> i & 1 == 1 {
                            format!("f16tof32({raw} >> 16)")
                        } else {
                            format!("f16tof32({raw} & 0xFFFFu)")
                        }
                    } else {
                        format!("asfloat({raw})")
                    };
                    if abs >> i & 1 == 1 {
                        s = format!("abs({s})");
                    }
                    if neg >> i & 1 == 1 {
                        s = format!("(-{s})");
                    }
                    s
                };
                let mut e = format!("mad({}, {}, {})", src(0), src(1), src(2));
                if fv("CLAMP") == 1 {
                    e = format!("saturate({e})");
                }
                match name {
                    "v_fma_mix_f32" => format!("asuint({e})"),
                    "v_fma_mixlo_f16" => format!("({cur} & 0xFFFF0000u) | {}", to_f16_expr(self.dynamic_f16_rm, &e)),
                    _ => format!("({cur} & 0xFFFFu) | ({} << 16)", to_f16_expr(self.dynamic_f16_rm, &e)),
                }
            }
            "v_rcp_f32" | "v_rcp_iflag_f32" => fr(format!("rcp({})", fs(0))),
            "v_rsq_f32" => fr(format!("rsqrt({})", fs(0))),
            "v_sqrt_f32" => fr(format!("sqrt({})", fs(0))),
            "v_exp_f32" => fr(format!("exp2({})", fs(0))),
            "v_log_f32" => fr(format!("log2({})", fs(0))),
            "v_sin_f32" => fr(format!("trig_turns({}, false)", fs(0))),
            "v_cos_f32" => fr(format!("trig_turns({}, true)", fs(0))),
            "v_fract_f32" => fr(format!("fract_f({}, asfloat(0x3F7FFFFFu))", fs(0))),
            "v_trunc_f32" => fr(format!("trunc({})", fs(0))),
            "v_floor_f32" => fr(format!("floor({})", fs(0))),
            "v_ceil_f32" => fr(format!("ceil({})", fs(0))),
            "v_rndne_f32" => fr(format!("round({})", fs(0))),
            "v_frexp_mant_f32" => fr(format!("frexp_mant({})", fs(0))),
            "v_frexp_exp_i32_f32" => format!("(uint)frexp_exp({})", fs(0)),
            "v_ldexp_f32" => fr(format!("ldexp_f({}, (int){b})", fs(0))),
            "v_add_f32" => fr(format!("{} + {}", fs(0), fs(1))),
            "v_sub_f32" => fr(format!("{} - {}", fs(0), fs(1))),
            "v_subrev_f32" => fr(format!("{} - {}", fs(1), fs(0))),
            "v_mul_f32" => fr(format!("{} * {}", fs(0), fs(1))),
            "v_mul_legacy_f32" => fr(format!("mul_legacy({}, {})", fs(0), fs(1))),
            "v_min_f32" => fr(format!("xcl_fmin({}, {})", fs(0), fs(1))),
            "v_max_f32" => fr(format!("xcl_fmax({}, {})", fs(0), fs(1))),
            "v_fmac_f32" => fr(format!("mad({}, {}, asfloat({cur}))", fs(0), fs(1))),
            "v_mac_f32" => fr(format!("mad_nf({}, {}, asfloat({cur}))", fs(0), fs(1))),
            "v_fmac_legacy_f32" => fr(format!("fma_legacy({}, {}, asfloat({cur}))", fs(0), fs(1))),
            "v_fma_f32" => fr(format!("mad({}, {}, {})", fs(0), fs(1), fs(2))),
            "v_mad_f32" => fr(format!("mad_nf({}, {}, {})", fs(0), fs(1), fs(2))),
            "v_fma_legacy_f32" => fr(format!("fma_legacy({}, {}, {})", fs(0), fs(1), fs(2))),
            "v_fmamk_f32" => fr(format!("mad({}, asfloat({b}), {})", fs(0), fs(2))),
            "v_fmaak_f32" => fr(format!("mad({}, {}, asfloat({c}))", fs(0), fs(1))),
            "v_madmk_f32" => fr(format!("mad_nf({}, asfloat({b}), {})", fs(0), fs(2))),
            "v_madak_f32" => fr(format!("mad_nf({}, {}, asfloat({c}))", fs(0), fs(1))),
            "v_min3_f32" => fr(format!("xcl_fmin(xcl_fmin({}, {}), {})", fs(0), fs(1), fs(2))),
            "v_max3_f32" => fr(format!("xcl_fmax(xcl_fmax({}, {}), {})", fs(0), fs(1), fs(2))),
            "v_med3_f32" => fr(format!("med3f({}, {}, {})", fs(0), fs(1), fs(2))),
            "v_cubeid_f32" => fr(format!("cube_id({}, {}, {})", fs(0), fs(1), fs(2))),
            "v_cubesc_f32" => fr(format!("cube_sc({}, {}, {})", fs(0), fs(1), fs(2))),
            "v_cubetc_f32" => fr(format!("cube_tc({}, {}, {})", fs(0), fs(1), fs(2))),
            "v_cubema_f32" => fr(format!("cube_ma({}, {}, {})", fs(0), fs(1), fs(2))),
            // integer clamp saturates (VOP3 only)
            "v_add_nc_u32" if m.clamp => format!("sat_u32((uint64_t){a} + (uint64_t){b})"),
            "v_sub_nc_u32" if m.clamp => format!("select({a} < {b}, 0u, {a} - {b})"),
            "v_subrev_nc_u32" if m.clamp => format!("select({b} < {a}, 0u, {b} - {a})"),
            "v_add_nc_u32" => format!("{a} + {b}"),
            "v_sub_nc_u32" => format!("{a} - {b}"),
            "v_subrev_nc_u32" => format!("{b} - {a}"),
            "v_mul_lo_u32" => format!("{a} * {b}"),
            "v_mul_hi_u32" => format!("mul_hi_u32({a}, {b})"),
            "v_mul_hi_i32" => format!("(uint)(((int64_t)(int){a} * (int64_t)(int){b}) >> 32)"),
            "v_mul_u32_u24" if m.clamp => format!("sat_u32((uint64_t)({a} & 0xFFFFFFu) * (uint64_t)({b} & 0xFFFFFFu))"),
            "v_mul_i32_i24" if m.clamp => format!("sat_i32((int64_t)i24({a}) * (int64_t)i24({b}))"),
            "v_mad_u32_u24" if m.clamp => format!("sat_u32((uint64_t)({a} & 0xFFFFFFu) * (uint64_t)({b} & 0xFFFFFFu) + (uint64_t){c})"),
            "v_mad_i32_i24" if m.clamp => format!("sat_i32((int64_t)i24({a}) * (int64_t)i24({b}) + (int64_t)(int){c})"),
            "v_mul_u32_u24" => format!("({a} & 0xFFFFFFu) * ({b} & 0xFFFFFFu)"),
            "v_mul_hi_u32_u24" => format!("(uint)(((uint64_t)({a} & 0xFFFFFFu) * (uint64_t)({b} & 0xFFFFFFu)) >> 32)"),
            "v_mul_i32_i24" => format!("(uint)(i24({a}) * i24({b}))"),
            "v_mad_u32_u24" => format!("({a} & 0xFFFFFFu) * ({b} & 0xFFFFFFu) + {c}"),
            "v_mad_i32_i24" => format!("(uint)(i24({a}) * i24({b}) + (int){c})"),
            "v_and_b32" => format!("{a} & {b}"),
            "v_or_b32" => format!("{a} | {b}"),
            "v_xor_b32" => format!("{a} ^ {b}"),
            "v_xnor_b32" => format!("~({a} ^ {b})"),
            "v_lshlrev_b32" => format!("{b} << ({a} & 31u)"),
            "v_lshrrev_b32" => format!("{b} >> ({a} & 31u)"),
            "v_ashrrev_i32" => format!("(uint)((int){b} >> ({a} & 31u))"),
            "v_lshl_add_u32" => format!("({a} << ({b} & 31u)) + {c}"),
            "v_add_lshl_u32" => format!("({a} + {b}) << ({c} & 31u)"),
            "v_lshl_or_b32" => format!("({a} << ({b} & 31u)) | {c}"),
            "v_and_or_b32" => format!("({a} & {b}) | {c}"),
            "v_or3_b32" => format!("{a} | {b} | {c}"),
            "v_xor3_b32" => format!("{a} ^ {b} ^ {c}"),
            "v_add3_u32" if m.clamp => format!("sat_u32((uint64_t){a} + (uint64_t){b} + (uint64_t){c})"),
            "v_add3_u32" => format!("{a} + {b} + {c}"),
            "v_xad_u32" => format!("({a} ^ {b}) + {c}"),
            "v_bfe_u32" => format!("bfe_u({a}, {b}, {c})"),
            "v_bfe_i32" => format!("(uint)bfe_i({a}, {b}, {c})"),
            "v_bfi_b32" => format!("({a} & {b}) | (~{a} & {c})"),
            "v_bfm_b32" => format!("select(({a} & 31u) == 0u, 0u, 0xFFFFFFFFu >> (32u - ({a} & 31u))) << ({b} & 31u)"),
            "v_bcnt_u32_b32" => format!("countbits({a}) + {b}"),
            "v_perm_b32" => format!("perm_b32({a}, {b}, {c})"),
            "v_alignbit_b32" => format!("alignbit({a}, {b}, {c})"),
            "v_alignbyte_b32" => format!("alignbit({a}, {b}, ({c} & 3u) * 8u)"),
            "v_min_u32" => format!("min({a}, {b})"),
            "v_max_u32" => format!("max({a}, {b})"),
            "v_min_i32" => format!("(uint)min((int){a}, (int){b})"),
            "v_max_i32" => format!("(uint)max((int){a}, (int){b})"),
            "v_min3_u32" => format!("min(min({a}, {b}), {c})"),
            "v_max3_u32" => format!("max(max({a}, {b}), {c})"),
            "v_med3_u32" => format!("med3u({a}, {b}, {c})"),
            "v_min3_i32" => format!("(uint)min(min((int){a}, (int){b}), (int){c})"),
            "v_max3_i32" => format!("(uint)max(max((int){a}, (int){b}), (int){c})"),
            "v_med3_i32" => format!("(uint)med3i((int){a}, (int){b}, (int){c})"),
            "v_sad_u32" if m.clamp => format!("sat_u32((uint64_t)(max({a}, {b}) - min({a}, {b})) + (uint64_t){c})"),
            "v_sad_u8" if m.clamp => format!("sat_u32((uint64_t)sad_u8({a}, {b}) + (uint64_t){c})"),
            "v_sad_hi_u8" if m.clamp => format!("sat_u32((uint64_t)(sad_u8({a}, {b}) << 16) + (uint64_t){c})"),
            "v_sad_u16" if m.clamp => format!("sat_u32((uint64_t)(absd16({a}, {b}, 0u) + absd16({a}, {b}, 16u)) + (uint64_t){c})"),
            "v_msad_u8" if m.clamp => format!("sat_u32((uint64_t)msad_u8({a}, {b}) + (uint64_t){c})"),
            "v_sad_u32" => format!("(max({a}, {b}) - min({a}, {b})) + {c}"),
            "v_sad_u8" => format!("sad_u8({a}, {b}) + {c}"),
            "v_sad_hi_u8" => format!("(sad_u8({a}, {b}) << 16) + {c}"),
            "v_sad_u16" => format!("absd16({a}, {b}, 0u) + absd16({a}, {b}, 16u) + {c}"),
            "v_msad_u8" => format!("msad_u8({a}, {b}) + {c}"),
            "v_lerp_u8" => format!("lerp_u8({a}, {b}, {c})"),
            "v_add_nc_i32" if m.clamp => format!("sat_i32((int64_t)(int){a} + (int64_t)(int){b})"),
            "v_sub_nc_i32" if m.clamp => format!("sat_i32((int64_t)(int){a} - (int64_t)(int){b})"),
            "v_add_nc_i32" => format!("{a} + {b}"),
            "v_sub_nc_i32" => format!("{a} - {b}"),
            "v_mad_u32_u16" if m.clamp => format!(
                "sat_u32((uint64_t)((({a} >> {}u) & 0xFFFFu) * (({b} >> {}u) & 0xFFFFu)) + (uint64_t){c})",
                16 * (m.opsel & 1),
                8 * (m.opsel & 2)
            ),
            "v_mad_i32_i16" if m.clamp => format!(
                "sat_i32((int64_t)((((int)(({a} >> {}u) << 16)) >> 16) * (((int)(({b} >> {}u) << 16)) >> 16)) + (int64_t)(int){c})",
                16 * (m.opsel & 1),
                8 * (m.opsel & 2)
            ),
            "v_mad_u32_u16" => format!("(({a} >> {}u) & 0xFFFFu) * (({b} >> {}u) & 0xFFFFu) + {c}", 16 * (m.opsel & 1), 8 * (m.opsel & 2)),
            "v_mad_i32_i16" => format!(
                "(uint)((((int)(({a} >> {}u) << 16)) >> 16) * (((int)(({b} >> {}u) << 16)) >> 16) + (int){c})",
                16 * (m.opsel & 1),
                8 * (m.opsel & 2)
            ),
            "v_cvt_pk_u16_u32" => format!("min({a}, 0xFFFFu) | (min({b}, 0xFFFFu) << 16)"),
            "v_cvt_pk_i16_i32" => format!("sat_i16((int){a}) | (sat_i16((int){b}) << 16)"),
            "v_cvt_pknorm_i16_f32" | "v_cvt_pknorm_u16_f32" => {
                let (scale, signed) = if name == "v_cvt_pknorm_i16_f32" { (32767, true) } else { (65535, false) };
                format!("((cvt_norm_f32({}, {scale}u, {signed}) & 0xFFFFu) | (cvt_norm_f32({}, {scale}u, {signed}) << 16))", fs(0), fs(1))
            }
            // packed f16 sources: op_sel[0]/[1] pick each source's half; result fills all 32 bits
            "v_cvt_pknorm_i16_f16" | "v_cvt_pknorm_u16_f16" => {
                let hb = |i: usize| {
                    let s = u.get(i).map(String::as_str).unwrap_or("0u");
                    let mut s = if m.opsel >> i & 1 == 1 { format!("({s} >> 16)") } else { format!("({s} & 0xFFFFu)") };
                    if m.abs[i] {
                        s = format!("({s} & 0x7FFFu)");
                    }
                    if m.neg[i] {
                        s = format!("({s} ^ 0x8000u)");
                    }
                    s
                };
                if name == "v_cvt_pknorm_i16_f16" {
                    format!("(cvt_norm_i16_f16({}) | (cvt_norm_i16_f16({}) << 16))", hb(0), hb(1))
                } else {
                    format!("(cvt_norm_u16_f16({}) | (cvt_norm_u16_f16({}) << 16))", hb(0), hb(1))
                }
            }
            "v_mul_hi_i32_i24" => format!("(uint)(((int64_t)i24({a}) * (int64_t)i24({b})) >> 32)"),
            "v_sat_pk_u8_i16" => format!("(uint)clamp(((int)({a} << 16)) >> 16, 0, 255) | ((uint)clamp((int){a} >> 16, 0, 255) << 8)"),
            "v_div_fmas_f32" => fr(format!("mad({}, {}, {})", fs(0), fs(1), fs(2))),
            "v_div_fixup_f32" => fr(format!("div_fixup({}, {}, {})", fs(0), fs(1), fs(2))),
            "v_cvt_pk_u8_f32" => format!(
                "({c} & ~(0xFFu << (8u * ({b} & 3u)))) | (((uint)clamp(round({}), 0.0f, 255.0f)) << (8u * ({b} & 3u)))",
                fs(0)
            ),
            "v_mbcnt_lo_u32_b32" => format!("countbits({a} & lanemask_lt_lo()) + {b}"),
            "v_mbcnt_hi_u32_b32" => format!("countbits({a} & lanemask_lt_hi()) + {b}"),
            "v_cndmask_b32" => {
                let (l, h) = u.get(2).ok_or("mask")?.split_once('|').ok_or("mask")?;
                let bit = self.lane_of(l, h);
                let a = Self::sign_mods(&m, 0, &a, 0x8000_0000);
                let b = Self::sign_mods(&m, 1, &b, 0x8000_0000);
                format!("select({bit}, {b}, {a})")
            }
            "v_permlane16_b32" | "v_permlanex16_b32" => {
                // lane i of each row reads lane sel[i] of the same / the other row (32-lane halves)
                let (fi, bound) = (m.opsel & 1 == 1, m.opsel & 2 == 2);
                let t = self.t();
                let other = if name == "v_permlanex16_b32" { "^ 16u" } else { "" };
                self.line(&format!(
                    "uint {t}_n = (select((lane_id & 15u) < 8u, {b}, {c}) >> (4u * (lane_id & 7u))) & 15u;"
                ));
                self.line(&format!("uint {t}_l = (lane_id & ~31u) | (((lane_id & 16u) {other}) & 16u) | {t}_n;"));
                let (el, eh) = (self.sreg(126), self.sreg(127));
                let eh = if self.opt.wave64 { eh } else { "0u".into() };
                self.line(&format!("bool {t}_ok = or({fi}, lanebit_at({el}, {eh}, {t}_l));"));
                let rla = self.rla_half_fn();
                self.line(&format!("uint {t} = {rla}({a}, {t}_l);"));
                if bound {
                    format!("select({t}_ok, {t}, 0u)")
                } else {
                    format!("select({t}_ok, {t}, {cur})")
                }
            }
            // every lane holds the value (`lane_independent`'s proof), so the thread does
            "v_readfirstlane_b32" if self.lane_independent() => {
                let t = self.t();
                self.line(&format!("uint {t} = {a};"));
                self.write32(&dst, &t);
                return Ok(());
            }
            "v_readfirstlane_b32" => {
                let (el, eh) = (self.sreg(126), self.sreg(127));
                let eh = if self.opt.wave64 { eh } else { "0u".into() };
                let t = self.t();
                let rla = self.rla_uniform_fn();
                let first = if self.packed_compute() {
                    format!("first_lane({el} & xcl_valid_lo, {eh} & xcl_valid_hi)")
                } else if self.x64() && self.x64_spin() {
                    format!("first_lane({el} & xcl_x_klo, {eh} & xcl_x_khi)")
                } else {
                    format!("first_lane({el}, {eh})")
                };
                if self.packed_wave() {
                    self.line(&format!("uint {t} = xcl_pack_read({a}, {}, {first});", super::wave_pack::lane_code(&a, true)));
                } else {
                    self.line(&format!("uint {t} = {rla}({a}, {first});"));
                }
                self.write32(&dst, &t);
                return Ok(());
            }
            "v_readlane_b32" => {
                // `XCL_UPPER_LANES_REDUCTION`: lane 0 of a recognised whole-wave reduction is
                // the reduction over the lanes the wave runs (`upper_reduce`)
                if let Some(&i) = self.upper_reduce.sites.get(&d.pc) {
                    let value = self.upper_reduce.reds[i].op.expr(&self.upper_reduce.name(i));
                    self.write32(&dst, &value);
                    return Ok(());
                }
                let t = self.t();
                let rla = self.rla_uniform_fn();
                if self.packed_wave() {
                    self.line(&format!("uint {t} = xcl_pack_read({a}, {}, {b} & {wmask}u);", super::wave_pack::lane_code(&a, true)));
                    self.write32(&dst, &t);
                    return Ok(());
                }
                let read = format!("{rla}({a}, {b} & {wmask}u)");
                // wave64 VS / PS (`upper_lanes`): in a 32-lane wave, lanes 32..63 without a lane
                // read; a spill slot < 32 from its shadow whatever the wave size (its lane may
                // not have been launched)
                let slot = super::upper_lanes::slot(d);
                match (self.upper.as_ref().and_then(|u| u.reads.get(&d.pc)).copied(), slot) {
                    (Some(Read::Const(c)), Some(_)) => self.line(&format!("uint {t} = {c:#010x}u; if (!xcl_hw32) {t} = {read};")),
                    (Some(Read::Const(c)), None) => {
                        self.line(&format!("uint {t} = {read};"));
                        self.line(&format!("{t} = select(and(xcl_hw32, ({b} & 63u) >= 32u), {c:#010x}u, {t});"));
                    }
                    (Some(Read::Shadow), Some((v, l))) if l < 32 => self.line(&format!("uint {t} = xcl_sh{v}_{l};")),
                    (Some(Read::Shadow), Some((v, l))) => self.line(&format!("uint {t} = xcl_sh{v}_{l}; if (!xcl_hw32) {t} = {read};")),
                    _ => self.line(&format!("uint {t} = {read};")),
                }
                self.write32(&dst, &t);
                return Ok(());
            }
            "v_writelane_b32" => {
                // ignores EXEC
                if let Dst::V(n) = &dst {
                    let v = self.vreg(*n);
                    self.line(&format!("if (lane_id == ({b} & {wmask}u)) {v} = {a};"));
                    // a spill slot some read takes from its shadow (`upper_lanes`)
                    let slot = super::upper_lanes::slot(d).filter(|s| self.upper.as_ref().is_some_and(|u| u.shadows.contains(s)));
                    if let Some((v, l)) = slot {
                        self.line(&format!("xcl_sh{v}_{l} = {a};"));
                    }
                }
                return Ok(());
            }
            "v_div_scale_f32" => {
                // no pre-scaling (the quotient sequence still gives a/b; only extreme ranges lose
                // precision): src0 unchanged, VCC 0 = no post-scale in v_div_fmas
                let sdst = outs.get(1).map(|o| Self::dst_of(d, o)).unwrap_or(Dst::S(106));
                self.write_mask(&sdst, "false");
                let r = format!("asuint({})", fs(0));
                self.vwrite(d, &dst, &r);
                return Ok(());
            }
            "v_add_co_u32" | "v_sub_co_u32" | "v_subrev_co_u32" => {
                let (x, y) = if name == "v_subrev_co_u32" { (b.clone(), a.clone()) } else { (a.clone(), b.clone()) };
                let t = self.t();
                let is_add = name == "v_add_co_u32";
                if is_add {
                    self.line(&format!("uint {t} = {x} + {y}; bool {t}_c = {t} < {x};"));
                } else {
                    self.line(&format!("uint {t} = {x} - {y}; bool {t}_c = {y} > {x};"));
                }
                let sdst = outs.get(1).map(|o| Self::dst_of(d, o)).unwrap_or(Dst::S(106));
                self.write_mask(&sdst, &format!("{t}_c"));
                let out = if m.clamp {
                    let sat = if is_add { "0xFFFFFFFFu" } else { "0u" };
                    format!("select({t}_c, {sat}, {t})")
                } else {
                    t
                };
                self.vwrite(d, &dst, &out);
                return Ok(());
            }
            "v_add_co_ci_u32" | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32" => {
                let (l, h) = u.get(2).ok_or("mask")?.split_once('|').ok_or("mask")?;
                let cin = format!("(uint)({})", self.lane_of(l, h));
                let (x, y) = if name == "v_subrev_co_ci_u32" { (b.clone(), a.clone()) } else { (a.clone(), b.clone()) };
                let t = self.t();
                let is_add = name == "v_add_co_ci_u32";
                if is_add {
                    self.line(&format!("uint64_t {t}w = (uint64_t){x} + (uint64_t){y} + (uint64_t){cin};"));
                } else {
                    self.line(&format!("uint64_t {t}w = (uint64_t){x} - (uint64_t){y} - (uint64_t){cin};"));
                }
                self.line(&format!("uint {t} = (uint){t}w; bool {t}_c = ({t}w >> 32) != 0ull;"));
                let sdst = outs.get(1).map(|o| Self::dst_of(d, o)).unwrap_or(Dst::S(106));
                self.write_mask(&sdst, &format!("{t}_c"));
                let out = if m.clamp {
                    let sat = if is_add { "0xFFFFFFFFu" } else { "0u" };
                    format!("select({t}_c, {sat}, {t})")
                } else {
                    t
                };
                self.vwrite(d, &dst, &out);
                return Ok(());
            }
            _ => return Err("VALU"),
        };
        // the value straight into the write (a named temporary is one more local per
        // instruction – tens of thousands on big programs at -O0)
        self.vwrite(d, &dst, &format!("({res})"));
        Ok(())
    }

    fn vopc(&mut self, d: &Decoded, rest: &str, cmpx: bool, outs: &[&Operand], u: &[String], m: &Mods) -> Result<(), &'static str> {
        let (op, ty) = rest.rsplit_once('_').ok_or("VOPC")?;
        if u.len() < 2 {
            return Err("VOPC");
        }
        let (mut ua, mut ub) = (u[0].clone(), u[1].clone());
        let half = |i: u64, s: &str| if m.opsel >> i & 1 == 1 { format!("(({s}) >> 16)") } else { format!("(({s}) & 0xFFFFu)") };
        let ty = match ty {
            "f16" => {
                // compare in f32: exact for every f16 value (class keeps the f16 view)
                if op == "class" {
                    let (mut h, c) = (half(0, &ua), ub.clone());
                    if m.abs[0] {
                        h = format!("({h} & 0x7FFFu)");
                    }
                    if m.neg[0] {
                        h = format!("({h} ^ 0x8000u)");
                    }
                    let cond = format!("((({c}) >> fclass16({h})) & 1u) != 0u");
                    return self.vopc_write(d, cmpx, outs, &cond);
                }
                ua = format!("asuint(f16tof32({}))", half(0, &ua));
                ub = format!("asuint(f16tof32({}))", half(1, &ub));
                "f32"
            }
            "u16" => {
                ua = half(0, &ua);
                ub = half(1, &ub);
                "u32"
            }
            "i16" => {
                ua = format!("(uint)(((int)({} << 16)) >> 16)", half(0, &ua));
                ub = format!("(uint)(((int)({} << 16)) >> 16)", half(1, &ub));
                "i32"
            }
            t => t,
        };
        let cond = match ty {
            "f32" => {
                let (a, b) = (Self::fsrc(m, 0, &ua), Self::fsrc(m, 1, &ub));
                match op {
                    "class" => format!("((({ub}) >> fclass({a})) & 1u) != 0u"),
                    _ => float_compare(op, &a, &b, "isnan", self.opt.nan_guards).ok_or("VOPC f32")?,
                }
            }
            "i32" | "u32" => {
                let (a, b) = if ty == "i32" { (format!("(int){ua}"), format!("(int){ub}")) } else { (ua.clone(), ub.clone()) };
                match op {
                    "f" => "false".to_string(),
                    "lt" => format!("{a} < {b}"),
                    "eq" => format!("{a} == {b}"),
                    "le" => format!("{a} <= {b}"),
                    "gt" => format!("{a} > {b}"),
                    "ne" | "lg" => format!("{a} != {b}"),
                    "ge" => format!("{a} >= {b}"),
                    "t" | "tru" => "true".to_string(),
                    _ => return Err("VOPC int"),
                }
            }
            _ => return Err("VOPC type"),
        };
        self.vopc_write(d, cmpx, outs, &cond)
    }

    /// Destination of a compare: VCC / SDST (SDWA SD) / EXEC (cmpx).
    fn vopc_write(&mut self, d: &Decoded, cmpx: bool, outs: &[&Operand], cond: &str) -> Result<(), &'static str> {
        let mut dst = outs.first().map(|o| Self::dst_of(d, o)).unwrap_or(Dst::S(106));
        if d.variant == Variant::Sdwa {
            // SDWA compares write VCC unless SD selects SDST
            if let Some(e) = ext_encoding(d) {
                if rdna2::field_value(e, &d.words, "SD") == Some(1) {
                    let sd = rdna2::field_value(e, &d.words, "SDST").unwrap_or(106);
                    dst = if sd == 125 { Dst::Null } else { Dst::S(sd) };
                }
            }
        }
        if cmpx {
            dst = Dst::S(126);
        }
        self.write_mask(&dst, cond);
        Ok(())
    }

    // ---------------------------------------------------------------- cross-lane (DS)

    /// buffer_atomic_*: interlocked operations on the flat memory (GLC returns the old value).
    fn buffer_atomic(&mut self, d: &Decoded, name: &str) -> Result<(), &'static str> {
        let f = |n: &str| rdna2::field_value(d.enc, &d.words, n).unwrap_or(0);
        let op = name.trim_start_matches("buffer_atomic_");
        let (vdata, vaddr, srsrc) = (f("VDATA"), f("VADDR"), Self::field(d, "SRSRC"));
        let soff = self.code32(f("SOFFSET"), None, false).ok_or("op")?;
        let (offen, idxen) = (f("OFFEN") != 0, f("IDXEN") != 0);
        let (d0, d1, d2) = (self.sreg(srsrc), self.sreg(srsrc + 1), self.sreg(srsrc + 2));
        let index = if idxen { self.vreg(vaddr) } else { "0u".into() };
        let voff = if offen { self.vreg(vaddr + idxen as u64) } else { "0u".into() };
        let t = self.t();
        let x2 = op.ends_with("_x2");
        let op = op.trim_end_matches("_x2");
        let bytes = if x2 { 8 } else { 4 };
        self.line(&format!("uint {t}_stride = ({d1} >> 16) & 0x3FFFu;"));
        if self.opt.mem_windows > 1 {
            self.line(&format!("uint64_t {t}_off = (uint64_t){voff} + (uint64_t){}u;", f("OFFSET")));
            self.window_write(&format!("({d1} & 0xFFFFu)"));
            self.effective_address(&format!("({d1} & 0xFFFFu)"), &format!("((((uint64_t)({d1} & 0xFFFFu)) << 32) | (uint64_t){d0}) + (uint64_t){soff} + {t}_off + (uint64_t){t}_stride * (uint64_t){index}"));
            self.line(&format!("uint {t}_a = ({d0} + {soff} + (uint){t}_off + {t}_stride * {index}) & ~{}u;", bytes - 1));
            self.line(&format!("xcl_origin = select(((uint)xcl_ea & {}u) != 0u, 0xffffffffu, xcl_origin);", bytes - 1));
            self.line(&format!("bool {t}_ok = select({t}_stride == 0u, {t}_off + (uint64_t){bytes}u <= (uint64_t){d2}, {index} < {d2});"));
        } else {
            self.line(&format!("uint {t}_off = {voff} + {}u;", f("OFFSET")));
            self.line(&format!("uint {t}_a = ({d0} + {soff} + {t}_off + {t}_stride * {index}) & ~{}u;", bytes - 1));
            self.line(&format!("bool {t}_ok = select({t}_stride == 0u, {t}_off + {bytes}u <= {d2}, {index} < {d2});"));
        }
        let act = self.act();
        if x2 {
            return self.atomic64(op, &format!("{t}_a"), vdata, vdata + 2, f("GLC") == 1, vdata, &format!("and({act}, {t}_ok)"));
        }
        let (v, cmp) = (self.vreg(vdata), self.vreg(vdata + 1));
        let body = rmw32(op, &At::Mem(format!("{t}_a")), &v, &cmp, &format!("{t}_old"), &t).ok_or("buffer_atomic")?;
        self.line(&format!("uint {t}_old = 0u;"));
        self.line(&format!("if (and({act}, {t}_ok)) {{ {body} }}"));
        if f("GLC") == 1 {
            self.line(&format!("{v} = select({act}, select({t}_ok, {t}_old, 0u), {v});"));
        }
        Ok(())
    }

    /// A 64-bit atomic (`_x2`) at byte address `a` of the flat memory; data in VGPRs
    /// `data`, `data + 1` (compare value of cmpswap at `cmp`); the old value to `dst` (GLC).
    #[allow(clippy::too_many_arguments)]
    fn atomic64(&mut self, op: &str, a: &str, data: u64, cmp: u64, glc: bool, dst: u64, active: &str) -> Result<(), &'static str> {
        let t = self.t();
        let (lo, hi) = (self.vreg(data), self.vreg(data + 1));
        let (clo, chi) = (self.vreg(cmp), self.vreg(cmp + 1));
        self.line(&format!("uint64_t {t}_v = (uint64_t){lo} | ((uint64_t){hi} << 32); uint64_t {t}_cmp = (uint64_t){clo} | ((uint64_t){chi} << 32); uint64_t {t}_old = 0;"));
        let body = rmw64(op, a, &format!("{t}_v"), &format!("{t}_cmp"), &format!("{t}_old"), &t).ok_or("atomic 64")?;
        self.line(&format!("if ({active}) {{ {body} }}"));
        if glc {
            let (r0, r1) = (self.vreg(dst), self.vreg(dst + 1));
            self.line(&format!("if ({active}) {{ {r0} = (uint){t}_old; {r1} = (uint)({t}_old >> 32); }}"));
        }
        Ok(())
    }

    /// buffer_* d16 sub-dword loads / stores (half of the VGPR, the other half kept).
    fn mubuf_d16(&mut self, d: &Decoded, n: u32, signed: bool, store: bool, half: u32) -> Result<(), &'static str> {
        let f = |n: &str| rdna2::field_value(d.enc, &d.words, n).unwrap_or(0);
        let (vdata, vaddr, srsrc) = (f("VDATA"), f("VADDR"), Self::field(d, "SRSRC"));
        let soff = self.code32(f("SOFFSET"), None, false).ok_or("op")?;
        let (offen, idxen) = (f("OFFEN") != 0, f("IDXEN") != 0);
        let (d0, d1, d2) = (self.sreg(srsrc), self.sreg(srsrc + 1), self.sreg(srsrc + 2));
        let index = if idxen { self.vreg(vaddr) } else { "0u".into() };
        let voff = if offen { self.vreg(vaddr + idxen as u64) } else { "0u".into() };
        let t = self.t();
        self.line(&format!("uint {t}_stride = ({d1} >> 16) & 0x3FFFu;"));
        if self.opt.mem_windows > 1 {
            self.line(&format!("uint64_t {t}_off = (uint64_t){voff} + (uint64_t){}u;", f("OFFSET")));
            if store {
                self.window_write(&format!("({d1} & 0xFFFFu)"));
            } else {
                self.window_read(&format!("({d1} & 0xFFFFu)"));
            }
            self.effective_address(&format!("({d1} & 0xFFFFu)"), &format!("((((uint64_t)({d1} & 0xFFFFu)) << 32) | (uint64_t){d0}) + (uint64_t){soff} + {t}_off + (uint64_t){t}_stride * (uint64_t){index}"));
            self.line(&format!("uint {t}_a = {d0} + {soff} + (uint){t}_off + {t}_stride * {index};"));
        } else {
            self.line(&format!("uint {t}_off = {voff} + {}u;", f("OFFSET")));
            self.line(&format!("uint {t}_a = {d0} + {soff} + {t}_off + {t}_stride * {index};"));
        }
        let ok = if self.opt.mem_windows > 1 {
            format!("select({t}_stride == 0u, {t}_off + (uint64_t){n}u <= (uint64_t){d2}, {index} < {d2})")
        } else {
            format!("select({t}_stride == 0u, {t}_off + {n}u <= {d2}, {index} < {d2})")
        };
        let act = self.act();
        let v = self.vreg(vdata);
        if store {
            self.line(&format!("if (and({act}, {ok})) st_bytes({t}_a, uint4({}, 0u, 0u, 0u), {n}u);", d16_data(&v, half)));
        } else {
            let raw = format!("select({ok}, ld_raw({t}_a).x, 0u)");
            self.line(&format!("if ({act}) {v} = {};", d16_merge(&v, &raw, n, signed, half)));
        }
        Ok(())
    }

    /// FLAT / global: the flat memory model (address = low 32 bits).
    fn flat(&mut self, d: &Decoded, name: &str) -> Result<(), &'static str> {
        let f = |n: &str| rdna2::field_value(d.enc, &d.words, n).unwrap_or(0);
        let op = name.trim_start_matches("global_").trim_start_matches("flat_").trim_start_matches("scratch_");
        let scratch = d.enc.name == "ENC_FLAT_SCRATCH";
        if let Some(a) = op.strip_prefix("atomic_") {
            return self.flat_atomic(d, a);
        }
        if scratch {
            return self.scratch(d, op);
        }
        if let Some((n, signed, store, half)) = flat_small(op) {
            let global = d.enc.name == "ENC_FLAT_GLBL";
            let saddr = f("SADDR");
            let raw = f("OFFSET") as u32;
            let off = if global { (((raw << 20) as i32) >> 20) as u32 } else { raw };
            let t = self.t();
            self.emit_flat_addr(global, false, saddr, f("ADDR"), off, 0, store, &t);
            let act = self.act();
            if store {
                let v = self.vreg(f("DATA"));
                self.line(&format!("if ({act}) st_bytes({t}_a, uint4({}, 0u, 0u, 0u), {n}u);", d16_data(&v, half)));
            } else {
                let v = self.vreg(f("VDST"));
                let mem = format!("ld_raw({t}_a).x");
                let raw = if self.code_loads { format!("({t}_pc ? xcl_code_unaligned({t}_a) : {mem})") } else { mem };
                self.line(&format!("if ({act}) {v} = {};", d16_merge(&v, &raw, n, signed, half)));
            }
            return Ok(());
        }
        let (store, count) = match op {
            "load_dword" => (false, 1),
            "load_dwordx2" => (false, 2),
            "load_dwordx3" => (false, 3),
            "load_dwordx4" => (false, 4),
            "store_dword" => (true, 1),
            "store_dwordx2" => (true, 2),
            "store_dwordx3" => (true, 3),
            "store_dwordx4" => (true, 4),
            // the *_addtid forms have no ADDR operand in the spec: scalar base only
            "load_dword_addtid" => (false, 1),
            "store_dword_addtid" => (true, 1),
            _ => return Err("FLAT"),
        };
        let global = d.enc.name == "ENC_FLAT_GLBL";
        let saddr = f("SADDR");
        let raw = f("OFFSET") as u32;
        let off = if global { (((raw << 20) as i32) >> 20) as u32 } else { raw };
        let t = self.t();
        let addtid = op.ends_with("_addtid");
        self.emit_flat_addr(global, addtid, saddr, f("ADDR"), off, 0, store, &t);
        let group = if store || addtid {
            None
        } else {
            let has_saddr = global && saddr != 0x7D && saddr != 0x7F;
            let (sgprs, vgprs) = if has_saddr { (3u128 << saddr, vec![f("ADDR")]) } else { (0, vec![f("ADDR"), f("ADDR") + 1]) };
            let imm = if global { off as i32 as i64 } else { off as i64 };
            let key = format!("flat|{global}|{has_saddr}|{saddr}|{}", f("ADDR"));
            self.page_group(key, sgprs, vgprs, imm, 4 * count as i64, format!("{t}_a & ~3u"), count as usize)
        };
        let act = self.act();
        let mut st = Vec::new();
        for i in 0..count {
            if store {
                let v = self.vreg(f("DATA") + i);
                st.push(format!("mem.Store(({t}_a + {}u) & ~3u, {v});", 4 * i));
            } else {
                let v = self.vreg(f("VDST") + i);
                let a = format!("({t}_a + {}u) & ~3u", 4 * i);
                let mem = self.group_call(group, "Load", &a, &format!("{}u", 4 * i));
                let word = if self.code_loads { format!("{t}_pc ? xcl_code({a}) : {mem}") } else { mem };
                st.push(format!("{v} = {word};"));
            }
        }
        self.line(&format!("if ({act}) {{ {} }}", st.join(" ")));
        Ok(())
    }

    /// scratch_*: per-lane private memory (`xcl_scratch`); address = SADDR or VADDR + offset.
    fn scratch(&mut self, d: &Decoded, op: &str) -> Result<(), &'static str> {
        let f = |n: &str| rdna2::field_value(d.enc, &d.words, n).unwrap_or(0);
        self.uses_scratch = true;
        let saddr = f("SADDR");
        let base = if saddr != 0x7D && saddr != 0x7F { self.sreg(saddr) } else { self.vreg(f("ADDR")) };
        let raw = f("OFFSET") as u32;
        let off = (((raw << 20) as i32) >> 20) as u32;
        let t = self.t();
        self.line(&format!("uint {t}_a = {base} + {};", hex(off)));
        let act = self.act();
        if let Some((n, signed, store, half)) = flat_small(op) {
            if store {
                let v = self.vreg(f("DATA"));
                self.line(&format!("if ({act}) scr_st({t}_a, {}, {n}u);", d16_data(&v, half)));
            } else {
                let v = self.vreg(f("VDST"));
                self.line(&format!("if ({act}) {v} = {};", d16_merge(&v, &format!("scr_ld({t}_a)"), n, signed, half)));
            }
            return Ok(());
        }
        let (store, count) = match op {
            "load_dword" => (false, 1),
            "load_dwordx2" => (false, 2),
            "load_dwordx3" => (false, 3),
            "load_dwordx4" => (false, 4),
            "store_dword" => (true, 1),
            "store_dwordx2" => (true, 2),
            "store_dwordx3" => (true, 3),
            "store_dwordx4" => (true, 4),
            _ => return Err("SCRATCH"),
        };
        let mut st = Vec::new();
        for i in 0..count {
            let slot = format!("xcl_scratch[(({t}_a + {}u) >> 2) & 1023u]", 4 * i);
            if store {
                st.push(format!("{slot} = {};", self.vreg(f("DATA") + i)));
            } else {
                st.push(format!("{} = {slot};", self.vreg(f("VDST") + i)));
            }
        }
        self.line(&format!("if ({act}) {{ {} }}", st.join(" ")));
        Ok(())
    }

    /// FLAT / global atomics on the flat memory (dword ops; float min / max by a CAS loop).
    fn flat_atomic(&mut self, d: &Decoded, op: &str) -> Result<(), &'static str> {
        let f = |n: &str| rdna2::field_value(d.enc, &d.words, n).unwrap_or(0);
        let global = d.enc.name == "ENC_FLAT_GLBL";
        let saddr = f("SADDR");
        let raw = f("OFFSET") as u32;
        let off = if global { (((raw << 20) as i32) >> 20) as u32 } else { raw };
        let t = self.t();
        let x2 = op.ends_with("_x2");
        let op = op.trim_end_matches("_x2");
        self.emit_flat_addr(global, false, saddr, f("ADDR"), off, if x2 { 7 } else { 3 }, true, &t);
        if self.opt.mem_windows > 1 {
            self.line(&format!("xcl_origin = select(((uint)xcl_ea & {}u) != 0u, 0xffffffffu, xcl_origin);", if x2 { 7 } else { 3 }));
        }
        let act = self.act();
        if x2 {
            let data = f("DATA");
            return self.atomic64(op, &format!("{t}_a"), data, data + 2, f("GLC") == 1, f("VDST"), &act);
        }
        let v = self.vreg(f("DATA"));
        self.line(&format!("uint {t}_old = 0u;"));
        let cmpv = self.vreg(f("DATA") + 1);
        let body = match op {
            "inc" | "dec" | "csub" | "fcmpswap" | "fmin" | "fmax" => rmw32(op, &At::Mem(format!("{t}_a")), &v, &cmpv, &format!("{t}_old"), &t).ok_or("FLAT atomic")?,
            "add" => format!("mem.InterlockedAdd({t}_a, {v}, {t}_old);"),
            "sub" => format!("mem.InterlockedAdd({t}_a, 0u - {v}, {t}_old);"),
            "and" => format!("mem.InterlockedAnd({t}_a, {v}, {t}_old);"),
            "or" => format!("mem.InterlockedOr({t}_a, {v}, {t}_old);"),
            "xor" => format!("mem.InterlockedXor({t}_a, {v}, {t}_old);"),
            "swap" => format!("mem.InterlockedExchange({t}_a, {v}, {t}_old);"),
            "umin" => format!("mem.InterlockedMin({t}_a, {v}, {t}_old);"),
            "umax" => format!("mem.InterlockedMax({t}_a, {v}, {t}_old);"),
            "smin" => format!("int {t}_s; mem.InterlockedMin({t}_a, (int){v}, {t}_s); {t}_old = (uint){t}_s;"),
            "smax" => format!("int {t}_s; mem.InterlockedMax({t}_a, (int){v}, {t}_s); {t}_old = (uint){t}_s;"),
            "cmpswap" => {
                let cmp = self.vreg(f("DATA") + 1);
                format!("mem.InterlockedCompareExchange({t}_a, {cmp}, {v}, {t}_old);")
            }
            _ => return Err("FLAT atomic"),
        };
        self.line(&format!("if ({act}) {{ {body} }}"));
        if f("GLC") == 1 {
            let dst = self.vreg(f("VDST"));
            self.line(&format!("if ({act}) {dst} = {t}_old;"));
        }
        Ok(())
    }

    /// LDS (`groupshared`) and the DS cross-lane permutes.
    fn ds(&mut self, d: &Decoded, name: &str) -> Result<(), &'static str> {
        let f = |n: &str| rdna2::field_value(d.enc, &d.words, n).unwrap_or(0);
        let act = self.act();
        let t = self.t();
        let (o0, o1) = (f("OFFSET0"), f("OFFSET1"));
        let off16 = o0 | o1 << 8;
        match name {
            "ds_swizzle_b32" => {
                let a = self.vreg(f("ADDR"));
                let (decl, src) = swizzle_source(off16, &format!("{t}_lanes"));
                if let Some(decl) = decl {
                    self.line(&decl);
                }
                let (el, eh) = (self.sreg(126), self.sreg(127));
                let eh = if self.opt.wave64 { eh } else { "0u".into() };
                self.line(&format!("uint {t}_l = {src};"));
                let read = match self.quad_read(&a, quad_pattern(32, |i| Some(swizzle_lane(off16, i)))) {
                    Some(q) => q,
                    None => format!("{}({a}, {t}_l)", self.rla_half_fn()),
                };
                self.line(&format!("uint {t} = {read};"));
                self.line(&format!("{t} = select(lanebit_at({el}, {eh}, {t}_l), {t}, 0u);"));
                let dst = Dst::V(f("VDST"));
                self.write32(&dst, &t);
                return Ok(());
            }
            "ds_bpermute_b32" => {
                let (a, v) = (self.vreg(f("ADDR")), self.vreg(f("DATA0")));
                let m = if self.opt.wave64 { 63 } else { 31 };
                let (el, eh) = (self.sreg(126), self.sreg(127));
                let eh = if self.opt.wave64 { eh } else { "0u".into() };
                self.line(&format!("uint {t}_l = (({a} + {off16}u) >> 2) & {m}u;"));
                let rla = if self.x64() {
                    self.x64_words = self.x64_words.max(32);
                    "xcl_x_rla_any"
                } else {
                    "rla"
                };
                if self.packed_wave() {
                    self.line(&format!("uint {t} = xcl_pack_read(xcl_lower_{v}, hi_{v}, {t}_l);"));
                } else {
                    self.line(&format!("uint {t} = {rla}({v}, {t}_l);"));
                }
                // a 32-lane wave of a wave64 VS / PS: lanes 32..63 hold a constant (`upper_lanes`)
                if let Some(Read::Const(c)) = self.upper.as_ref().and_then(|u| u.reads.get(&d.pc)).copied() {
                    self.line(&format!("{t} = select(and(xcl_hw32, {t}_l >= 32u), {c:#010x}u, {t});"));
                }
                self.line(&format!("{t} = select(lanebit_at({el}, {eh}, {t}_l), {t}, 0u);"));
                let dst = Dst::V(f("VDST"));
                if self.packed_wave() {
                    self.packed_cross_lane_write = Some(self.out.len());
                }
                self.write32(&dst, &t);
                return Ok(());
            }
            "ds_permute_b32" => {
                if self.opt.wave64 && self.opt.split_wave64 && matches!(self.opt.mode, Mode::Vertex(_) | Mode::Pixel(_)) {
                    return Err("ds_permute_b32 in a wave64 VS / PS that may run in 32-lane waves");
                }
                let (a, v) = (self.vreg(f("ADDR")), self.vreg(f("DATA0")));
                let (el, eh) = (self.sreg(126), self.sreg(127));
                let eh = if self.opt.wave64 { eh } else { "0u".into() };
                if self.packed_wave() {
                    self.line(&format!("uint {t} = xcl_pack_scatter(xcl_lower_{a}, hi_{a}, xcl_lower_{v}, hi_{v}, {el}, {eh}, {off16}u, lane_id);"));
                    self.packed_cross_lane_write = Some(self.out.len());
                    self.write32(&Dst::V(f("VDST")), &t);
                    return Ok(());
                }
                let (n, m) = if self.opt.wave64 { (64, 63) } else { (32, 31) };
                self.line(&format!("uint {t}_a = {a} + {off16}u;"));
                self.line(&format!("uint {t} = 0u;"));
                if self.x64() {
                    self.x64_words = self.x64_words.max(64);
                    self.line(&format!("xcl_x_put(WaveGetLaneIndex(), {t}_a); xcl_x_put(32u + WaveGetLaneIndex(), {v});"));
                    self.line(&format!("bool {t}_ok = xcl_x_meet(); uint {t}_lanes = WaveActiveBallot(true).x;"));
                    self.line(&format!("[loop] for (uint {t}_k = 0u; {t}_k < 64u; {t}_k++) {{"));
                    self.line(&format!("    uint {t}_kl = {t}_k & 31u; bool {t}_own = ({t}_k >> 5) == xcl_half;"));
                    self.line(&format!("    bool {t}_seen = {t}_own ? (({t}_lanes >> {t}_kl) & 1u) != 0u : ({t}_ok && {t}_kl < xcl_xn);"));
                    self.line(&format!("    if (!{t}_seen || !lanebit_at({el}, {eh}, {t}_k)) continue;"));
                    self.line(&format!("    uint {t}_sa, {t}_sd;"));
                    self.line(&format!("    if ({t}_own) {{ {t}_sa = WaveReadLaneAt({t}_a, {t}_kl); {t}_sd = WaveReadLaneAt({v}, {t}_kl); }}"));
                    self.line(&format!("    else {{ {t}_sa = xcl_x_get({t}_kl); {t}_sd = xcl_x_get(32u + {t}_kl); }}"));
                    self.line(&format!("    if ((({t}_sa >> 2) & 63u) == lane_id) {t} = {t}_sd;"));
                    self.line("}");
                } else {
                    if !matches!(self.opt.mode, Mode::Pixel(_)) {
                        self.line(&format!("uint2 {t}_lanes = ballot(true);"));
                    }
                    self.line(&format!("[loop] for (uint {t}_k = 0u; {t}_k < min({n}u, WaveGetLaneCount()); {t}_k++) {{"));
                    self.line(&format!("    if (!lanebit_at({el}, {eh}, {t}_k)) continue;"));
                    if !matches!(self.opt.mode, Mode::Pixel(_)) {
                        self.line(&format!("    if (!lanebit_at({t}_lanes.x, {t}_lanes.y, {t}_k)) continue;"));
                    }
                    self.line(&format!("    uint {t}_sa = rla({t}_a, {t}_k), {t}_sd = rla({v}, {t}_k);"));
                    self.line(&format!("    if ((({t}_sa >> 2) & {m}u) == lane_id) {t} = {t}_sd;"));
                    self.line("}");
                }
                let dst = Dst::V(f("VDST"));
                self.write32(&dst, &t);
                return Ok(());
            }
            _ => {}
        }
        // a pixel / vertex program has no group of its own on the host (`groupshared` and a
        // group barrier are refused there): its LDS is this thread's own array when the plan
        // proves every access lane-private (`XCL_PS_VS_LDS`), and untranslatable otherwise
        if matches!(self.opt.mode, Mode::Vertex(_) | Mode::Pixel(_)) {
            return self.ds_private(d, name);
        }
        let native = self.opt.mesh_native.is_some();
        if native && f("GDS") != 0 {
            return Err("native mesh GDS");
        }
        // geometry mode: where each GS lane puts its output vertices (lowest LDS address written)
        let gs_phase = match &self.opt.mode {
            Mode::Geometry(g) => g.gs_start.is_some_and(|s| d.pc >= s),
            _ => false,
        };
        // xsemu: from xcl-dev/xcl nvidia-dev 9b455a1a,67a08dbe crates/xcl/src/gpu/recomp/emit.rs
        // split wave64: the console runs a wave's LDS accesses in order for all 64 lanes, the
        // halves do not – an access first meets the other half when that half may have made an
        // access since they last met that this one must follow (`xcl_x_lw`, the same in both:
        // they run the same instructions; every meet clears it)
        if self.x64() && self.writes_lds {
            let (wait, set) = x64_lds_order(name);
            if wait != 0 {
                self.line(&format!("if ((xcl_x_lw & {wait}u) != 0u) xcl_x_meet();"));
            }
            if set != 0 {
                self.line(&format!("xcl_x_lw |= {set}u;"));
            }
        }
        // ADDTID forms have no ADDR VGPR: byte address = M0[15:0] + offset16 + 4 * lane_id.
        if matches!(name, "ds_write_addtid_b32" | "ds_read_addtid_b32") {
            if f("GDS") != 0 {
                return Err("GDS");
            }
            self.uses_lds = true;
            let m0 = self.sreg(124);
            let at = format!("(({m0} & 0xFFFFu) + {off16}u + 4u * lane_id)");
            if native {
                if name == "ds_write_addtid_b32" {
                    let src = self.vreg(f("DATA0"));
                    self.line(&format!("if ({act}) xcl_mesh_lds_store({at}, {src});"));
                } else {
                    let dst = self.vreg(f("VDST"));
                    self.line(&format!("if ({act}) {dst} = xcl_mesh_lds_load({at});"));
                }
                return Ok(());
            }
            let slot = if self.x64() {
                format!("xcl_lds[min((({at}) >> 2) & 8191u, XCL_X_LDS_TOP)]")
            } else if self.safe_barrier {
                format!("xcl_lds[min((({at}) >> 2) & 8191u, XCL_LDS_TOP)]")
            } else {
                format!("xcl_lds[(({at}) >> 2) & 8191u]")
            };
            if name == "ds_write_addtid_b32" {
                let src = self.vreg(f("DATA0"));
                self.line(&format!("if ({act}) {{ {slot} = {src}; }}"));
                if gs_phase {
                    self.line(&format!("if ({act}) xcl_gs_base = min(xcl_gs_base, {at});"));
                }
            } else {
                let dst = self.vreg(f("VDST"));
                self.line(&format!("if ({act}) {{ {dst} = {slot}; }}"));
            }
            return Ok(());
        }
        self.uses_lds = true;
        // the address is read before any result is written (ds_read2_b32 v[0:1], v0 …)
        let addr = self.vreg(f("ADDR"));
        let a = format!("{t}_ad");
        self.line(&format!("uint {a} = {addr};"));
        // split wave64 / safe_barrier: runtime state lives in the top of the LDS block
        let x64 = self.x64();
        let safe_bar = self.safe_barrier;
        let lds = |at: String| {
            if x64 {
                format!("xcl_lds[min((({at}) >> 2) & 8191u, XCL_X_LDS_TOP)]")
            } else if safe_bar {
                format!("xcl_lds[min((({at}) >> 2) & 8191u, XCL_LDS_TOP)]")
            } else {
                format!("xcl_lds[(({at}) >> 2) & 8191u]")
            }
        };
        let mut st = Vec::new();
        let rw = |n: &str| -> Option<(bool, u64, u64, bool)> {
            // (write?, dwords per element, stride of offsets (bytes), two elements?)
            Some(match n {
                "ds_read_b32" => (false, 1, 1, false),
                "ds_read_b64" => (false, 2, 1, false),
                "ds_read_b96" => (false, 3, 1, false),
                "ds_read_b128" => (false, 4, 1, false),
                "ds_write_b32" => (true, 1, 1, false),
                "ds_write_b64" => (true, 2, 1, false),
                "ds_write_b96" => (true, 3, 1, false),
                "ds_write_b128" => (true, 4, 1, false),
                "ds_read2_b32" => (false, 1, 4, true),
                "ds_read2_b64" => (false, 2, 8, true),
                "ds_read2st64_b32" => (false, 1, 256, true),
                "ds_read2st64_b64" => (false, 2, 512, true),
                "ds_write2_b32" => (true, 1, 4, true),
                "ds_write2_b64" => (true, 2, 8, true),
                "ds_write2st64_b32" => (true, 1, 256, true),
                "ds_write2st64_b64" => (true, 2, 512, true),
                _ => return None,
            })
        };
        // d16 8 / 16-bit LDS accesses (half of the VGPR)
        if let Some((bits, signed, write, half)) = ds_d16(name) {
            if native {
                return Err("native mesh sub-dword LDS");
            }
            let at = format!("{a} + {off16}u");
            let slot = lds(at.clone());
            let sh = format!("((({at}) & 3u) * 8u)");
            let mask = (1u64 << bits) - 1;
            if write {
                let v = d16_data(&self.vreg(f("DATA0")), half);
                self.line(&format!("if ({act}) {{ InterlockedAnd({slot}, ~({mask}u << {sh})); InterlockedOr({slot}, ({v} & {mask}u) << {sh}); }}"));
            } else {
                let v = self.vreg(f("VDST"));
                let raw = format!("({slot} >> {sh})");
                self.line(&format!("if ({act}) {v} = {};", d16_merge(&v, &raw, bits / 8, signed, half)));
            }
            return Ok(());
        }
        // 8 / 16-bit LDS accesses: atomic and / or keep the rest of the dword intact
        let small = match name {
            "ds_write_b8" => Some((8u32, false, true)),
            "ds_write_b16" => Some((16, false, true)),
            "ds_read_u8" => Some((8, false, false)),
            "ds_read_i8" => Some((8, true, false)),
            "ds_read_u16" => Some((16, false, false)),
            "ds_read_i16" => Some((16, true, false)),
            _ => None,
        };
        if let Some((bits, signed, write)) = small {
            if native {
                return Err("native mesh sub-dword LDS");
            }
            let at = format!("{a} + {off16}u");
            let slot = lds(at.clone());
            let sh = format!("((({at}) & 3u) * 8u)");
            let mask = (1u64 << bits) - 1;
            if write {
                let v = self.vreg(f("DATA0"));
                self.line(&format!(
                    "if ({act}) {{ InterlockedAnd({slot}, ~({mask}u << {sh})); InterlockedOr({slot}, ({v} & {mask}u) << {sh}); }}"
                ));
            } else {
                let v = self.vreg(f("VDST"));
                let val = if signed {
                    format!("(uint)(((int)((({slot} >> {sh}) & {mask}u) << {}u)) >> {}u)", 32 - bits, 32 - bits)
                } else {
                    format!("(({slot} >> {sh}) & {mask}u)")
                };
                self.line(&format!("if ({act}) {v} = {val};"));
            }
            return Ok(());
        }
        if let Some((write, n, stride, two)) = rw(name) {
            let addrs: Vec<String> = if two {
                vec![format!("{a} + {}u", o0 * stride), format!("{a} + {}u", o1 * stride)]
            } else {
                vec![format!("{a} + {off16}u")]
            };
            let (vd, d0, d1) = (f("VDST"), f("DATA0"), f("DATA1"));
            for (e, at) in addrs.iter().enumerate() {
                for k in 0..n {
                    let word = format!("{at} + {}u", 4 * k);
                    if write {
                        let src = self.vreg(if e == 0 { d0 } else { d1 } + k);
                        if native {
                            st.push(format!("xcl_mesh_lds_store({word}, {src});"));
                        } else {
                            st.push(format!("{} = {src};", lds(word)));
                        }
                    } else {
                        let v = self.vreg(vd + e as u64 * n + k);
                        if native {
                            st.push(format!("{v} = xcl_mesh_lds_load({word});"));
                        } else {
                            st.push(format!("{v} = {};", lds(word)));
                        }
                    }
                }
            }
            self.line(&format!("if ({act}) {{ {} }}", st.join(" ")));
            if write && gs_phase {
                let lowest = addrs.iter().map(|x| format!("({x})")).reduce(|p, q| format!("min({p}, {q})")).unwrap_or_default();
                self.line(&format!("if ({act}) xcl_gs_base = min(xcl_gs_base, {lowest});"));
            }
            return Ok(());
        }
        if native {
            return Err("native mesh LDS atomic");
        }
        let (op, rtn) = match name.strip_prefix("ds_") {
            Some(r) if r.contains("_rtn_") => (r.replacen("_rtn", "", 1), true),
            Some(r) => (r.to_string(), false),
            None => return Err("DS"),
        };
        // two exchanges (ds_wrxchg2(st64)_rtn_b32): old values to VDST, VDST + 1
        if op == "wrxchg2_b32" || op == "wrxchg2st64_b32" {
            let stride = if op == "wrxchg2_b32" { 4 } else { 256 };
            let (s0, s1) = (lds(format!("{a} + {}u", o0 * stride)), lds(format!("{a} + {}u", o1 * stride)));
            let (v0, v1) = (self.vreg(f("DATA0")), self.vreg(f("DATA1")));
            self.line(&format!("uint {t}_o0 = 0u, {t}_o1 = 0u; if ({act}) {{ InterlockedExchange({s0}, {v0}, {t}_o0); InterlockedExchange({s1}, {v1}, {t}_o1); }}"));
            if rtn {
                let (r0, r1) = (self.vreg(f("VDST")), self.vreg(f("VDST") + 1));
                self.line(&format!("if ({act}) {{ {r0} = {t}_o0; {r1} = {t}_o1; }}"));
            }
            return Ok(());
        }
        // operands: cmpst = (compare DATA0, new DATA1), mskor = (mask DATA0, or DATA1)
        let (d0, d1) = (self.vreg(f("DATA0")), self.vreg(f("DATA1")));
        let (v, v2) = if op.starts_with("cmpst_") { (d1, d0) } else { (d0, d1) };
        let slot = lds(format!("{a} + {off16}u"));
        let body = rmw32(&op, &At::Ref(slot), &v, &v2, &format!("{t}_o"), &t).ok_or("DS")?;
        self.line(&format!("uint {t}_o = 0u; if ({act}) {{ {body} }}"));
        if rtn {
            let r = self.vreg(f("VDST"));
            self.line(&format!("if ({act}) {r} = {t}_o;"));
        }
        Ok(())
    }

    /// `XCL_PS_VS_LDS`: an LDS access of a pixel / vertex program, whose stage the host gives
    /// no group, as this thread's own array of the words the plan proved lane-private. Off, or
    /// a program the plan refuses, keeps the stage's refusal, exactly as before.
    fn ds_private(&mut self, d: &Decoded, name: &str) -> Result<(), &'static str> {
        let words: Vec<u32> = match &self.psvs {
            None => return Err("LDS outside compute"),
            Some(Err(why)) => return Err(why),
            // a plan holds every LDS access of the program it accepts
            Some(Ok(plan)) => match plan.at(d.pc) {
                Some(words) => words.to_vec(),
                None => return Err("LDS outside compute"),
            },
        };
        let f = |n: &str| rdna2::field_value(d.enc, &d.words, n).unwrap_or(0);
        let (dwords, two) = match name {
            "ds_read_addtid_b32" | "ds_write_addtid_b32" => (1u32, false),
            _ => {
                let (dwords, _, two) = super::psvs_lds::rw_form(name).ok_or("LDS outside compute: an LDS form this plan does not lower")?;
                (dwords, two)
            }
        };
        let write = name.starts_with("ds_write");
        let mut st = Vec::new();
        for e in 0..if two { 2u64 } else { 1 } {
            for k in 0..dwords as u64 {
                let word = words[(e * dwords as u64 + k) as usize];
                if write {
                    let src = self.vreg(f(if e == 0 { "DATA0" } else { "DATA1" }) + k);
                    st.push(format!("xcl_pl[{word}] = {src};"));
                } else {
                    let v = self.vreg(f("VDST") + e * dwords as u64 + k);
                    st.push(format!("{v} = xcl_pl[{word}];"));
                }
            }
        }
        let act = self.act();
        self.line(&format!("if ({act}) {{ {} }}", st.join(" ")));
        Ok(())
    }

    /// `XCL_PS_VS_LDS`: the array of LDS words this thread owns, when every access of the
    /// program is lane-private (a local array: DXC keeps it in registers).
    fn psvs_decl(&self) -> String {
        match &self.psvs {
            Some(Ok(plan)) => format!("    uint xcl_pl[{}]; // XCL_PS_VS_LDS: the LDS words this thread owns\n", plan.words),
            _ => String::new(),
        }
    }

    // ---------------------------------------------------------------- whole shader

    /// Split wave64: threads of the console's thread group.
    fn x64_threads(&self) -> u32 {
        match &self.opt.mode {
            Mode::Compute(cs) => cs.threads.iter().product(),
            Mode::Mesh(ms) => ms.threads,
            _ => 64,
        }
    }

    /// Split wave64: how the halves meet. A group barrier (`XCL_X_SPIN 0`) only where every meet
    /// is reached by both halves together: a group of one console wave64 (its two halves are
    /// the whole group) whose meets all sit in the console's scalar control flow. Every branch
    /// condition there is SGPR / SCC / VCC / EXEC state, which the split form keeps identical in
    /// both halves (masks and lane reads exchanged, coherent loads taken from the lower half,
    /// constant clocks and hardware registers), and the meets are statements of that flow, never
    /// inside a per-lane block. Elsewhere the bounded arrival counters (`XCL_X_SPIN 1`): groups
    /// of several console waves (a barrier would wait for the others, whose control flow may
    /// differ) and geometry mode, whose GS phase runs in the lower half alone (`if (gi < 32u)`).
    /// Host mesh shaders do not use the counters: some hosts serialize their waves. If the
    /// group cannot reach every exchange together, `mesh_native_blocker` chooses compute.
    /// `XCL_WAVE64_SPIN=1` forces counters outside the host mesh stage.
    fn x64_spin(&self) -> bool {
        self.opt.mesh_native.is_none()
            && (self.x64_threads() > 64 || matches!(self.opt.mode, Mode::Geometry(_)) || self.force_spin)
    }

    /// Split wave64: both halves always have lanes (`XCL_X_PAIR`), so the barrier meet needs no
    /// test for a missing half.
    fn x64_pair(&self) -> bool {
        self.x64_threads() > 32
    }

    /// The highest dword of `xcl_lds` the split form leaves to the program: above it sit the
    /// exchange slots, their counters, the tick word and the optional barrier / wait words
    /// (`x64_prelude`).
    fn x64_lds_top(&self) -> usize {
        let threads = self.x64_threads();
        let waves = threads.div_ceil(64).max(1) as usize;
        let (slots, counters) = (waves * 4 * self.x64_words, waves * 2);
        let bar_words = if self.safe_barrier { 2 } else { 0 };
        let prog_words = self.waits() as usize;
        8192usize.saturating_sub(slots + counters + 1 + bar_words + prog_words + 1)
    }

    /// The highest dword of `xcl_lds` the program itself may address in this form; a word the
    /// translation keeps for itself is never the program's.
    pub(super) fn lds_top(&self) -> u32 {
        if let (Mode::Mesh(_), Some(native)) = (&self.opt.mode, &self.opt.mesh_native) {
            return native.lds_bytes.div_ceil(4).saturating_sub(1);
        }
        if self.x64_lds() {
            return self.x64_lds_top() as u32;
        }
        // 8187: the top four words hold the split/safe-barrier state, or the thread counter of
        // a reordered group (`XCL_WT`)
        8187
    }

    /// `XCL_LDS_START`: the group's LDS dwords the program sets up (`lds_start`), stored by
    /// every lane before the program's code, then a group barrier, so a group whose
    /// setting-up lane is not live does not work with what the host's memory held. Empty when
    /// the program has no such store or the store's dwords are not the program's own.
    pub(super) fn lds_start_body(&self) -> String {
        let top = self.lds_top();
        let inits: Vec<(u32, u32)> = self.lds_start.iter().copied().filter(|&(dword, _)| dword <= top).collect();
        if inits.len() != self.lds_start.len() || inits.is_empty() {
            return String::new();
        }
        let mut h = String::new();
        let mesh = matches!(self.opt.mode, Mode::Mesh(_)) && self.opt.mesh_native.is_some();
        for (dword, value) in inits {
            let _ = if mesh {
                writeln!(h, "    xcl_mesh_lds_store({}u, {value:#010x}u);", 4 * dword)
            } else {
                writeln!(h, "    xcl_lds[{dword}u] = {value:#010x}u;")
            };
        }
        h.push_str("    GroupMemoryBarrierWithGroupSync(); // XCL_LDS_START: the program's own set-up of its LDS\n");
        h
    }

    /// The console LDS block (`xcl_lds`) is declared before the split-wave64 prelude, which
    /// keeps its exchange in the top of it.
    fn x64_lds(&self) -> bool {
        // geometry mode always has the LDS (the ES ring and the GS output)
        self.x64() && (self.uses_lds || matches!(self.opt.mode, Mode::Geometry(_)))
    }

    /// Why the translated mesh program cannot be a host mesh shader (`Options::mesh_native`),
    /// known once its code is emitted; None: it can (or the form was not asked for).
    pub(super) fn mesh_native_blocker(&self) -> Option<&'static str> {
        let (Mode::Mesh(ms), Some(native)) = (&self.opt.mode, &self.opt.mesh_native) else { return None };
        if ms.max_vertices > ms.threads || ms.max_primitives > ms.threads {
            return Some("its vertices and primitives need more lanes than the guest mesh group has");
        }
        if self.uses_lds && (native.lds_bytes == 0 || native.lds_bytes.div_ceil(4) * 4 + if self.mesh_multi() { 12 } else { 0 } > 28 * 1024) {
            return Some("its LDS allocation is missing or exceeds the native mesh limit (28 KB)");
        }
        if self.mesh_divergent_lds {
            return Some("its LDS accesses or barriers are in divergent control flow");
        }
        if self.mesh_memory_barrier {
            return Some("it needs a guest barrier for memory accesses");
        }
        if self.mesh_packed() && self.uses_scratch {
            return Some("its private scratch layout is not supported by the packed mesh entry");
        }
        if passthrough_batches(ms, passthrough_elements(ms, native.ps_inputs.as_deref())).is_some() {
            return Some("its vertices are over D3D12's 32 KB mesh output limit");
        }
        None
    }

    /// Storage and functions of the split wave64 form (`PRELUDE_X64`).
    fn x64_prelude(&self, h: &mut String) {
        let threads = self.x64_threads();
        let waves = threads.div_ceil(64).max(1) as usize;
        let slot = self.x64_words;
        // slots (console wave, half, parity), the arrival counters (console wave, half), the
        // wave counter of `xcl_x_thread`
        let (slots, counters) = (waves * 4 * slot, waves * 2);
        let _ = writeln!(h, "#define XCL_X_THREADS {threads}u\n#define XCL_X_WAVES {waves}u\n#define XCL_X_SLOT {slot}u\n#define XCL_X_SPIN {}\n#define XCL_X_PAIR {}", self.x64_spin() as u32, self.x64_pair() as u32);
        if self.x64_lds() {
            // the D3D12 limit (32 KB) is the whole block already: the exchange (and optional
            // safe-barrier words at 8189..8190) takes its top, the program's LDS accesses stop
            // below it (`XCL_X_LDS_TOP`)
            let base = self.x64_lds_top() + 1;
            let bar_words = if self.safe_barrier { 2 } else { 0 };
            h.push_str("groupshared uint xcl_lds[8192]; // D3D12 limit: 32 KB (the console allows 64 KB); the top holds the wave64 exchange\n");
            let _ = writeln!(h, "#define XCL_X_LDS_TOP {}u", base - 1);
            let _ = writeln!(h, "#define XCL_XS(i) xcl_lds[{base}u + (i)]\n#define XCL_XC(i) xcl_lds[{}u + (i)]\n#define XCL_XW xcl_lds[8191u]", base + slots);
            if self.waits() {
                let _ = writeln!(h, "#define XCL_PROG xcl_lds[{}u]", 8190 - bar_words);
            }
        } else {
            let _ = writeln!(h, "groupshared uint xcl_xs[{slots}];\ngroupshared uint xcl_xc[{counters}];\ngroupshared uint xcl_xw;");
            h.push_str("#define XCL_XS(i) xcl_xs[(i)]\n#define XCL_XC(i) xcl_xc[(i)]\n#define XCL_XW xcl_xw\n");
            if self.waits() {
                h.push_str("groupshared uint xcl_xg;\n#define XCL_PROG xcl_xg\n");
            }
        }
        if self.waits() {
            h.push_str(PRELUDE_TICK);
        }
        h.push_str(PRELUDE_X64);
        // the pair form's text is what it was (its programs' cached DXIL and driver blobs stay
        // valid); programs with counted meets get the meet that gives up by the group's progress
        let meet = if self.x64_spin() { PRELUDE_X64_MEET_COUNTED } else { PRELUDE_X64_MEET };
        // xsemu: from xcl-dev/xcl nvidia-dev 9b455a1a,67a08dbe crates/xcl/src/gpu/recomp/emit.rs
        // the LDS order's flag and its clear in every meet (`x64_lds_order`); upstream puts both
        // in every split program's prelude, here only programs that keep the order get them, so
        // every other program's text (and `XCL_X_LDS_ORDER=0`'s) is what it was
        if self.writes_lds {
            note_lds_order();
            h.push_str(PRELUDE_X64_LDS_ORDER);
            h.push_str(&meet.replacen(X64_MEET_STEP, &format!("{X64_MEET_STEP}    xcl_x_lw = 0u;\n"), 1));
        } else {
            h.push_str(meet);
        }
        h.push_str(PRELUDE_X64_LANES);
    }

    /// Storage and functions for early-exit-safe, bounded `s_barrier` (`PRELUDE_SAFE_BARRIER`).
    fn safe_barrier_prelude(&self, h: &mut String) {
        if !self.safe_barrier {
            return;
        }
        if self.x64_lds() {
            h.push_str("#define XCL_BAR_ALIVE xcl_lds[8189u]\n#define XCL_BAR_STATE xcl_lds[8190u]\n");
        } else if !self.x64() && self.uses_lds {
            h.push_str("#define XCL_LDS_TOP 8187u\n#define XCL_PROG xcl_lds[8188u]\n#define XCL_BAR_ALIVE xcl_lds[8189u]\n#define XCL_BAR_STATE xcl_lds[8190u]\n");
        } else {
            h.push_str("groupshared uint xcl_bar_alive_g;\ngroupshared uint xcl_bar_state_g;\n#define XCL_BAR_ALIVE xcl_bar_alive_g\n#define XCL_BAR_STATE xcl_bar_state_g\n");
            if !self.x64() {
                h.push_str("groupshared uint xcl_prog_g;\n#define XCL_PROG xcl_prog_g\n");
            }
        }
        if !self.x64() {
            // (the split form has it with its exchange: `x64_prelude`)
            h.push_str(PRELUDE_TICK);
        }
        h.push_str(PRELUDE_SAFE_BARRIER);
    }

    /// Split wave64, at the start of `main`: the console thread this thread stands for
    /// (`xcl_tid`, `xcl_x_thread`), its lane, half and wave, and the size of the other half.
    fn x64_entry(&self, h: &mut String) {
        if self.waits() {
            h.push_str("    if (gi == 0u) XCL_PROG = 0u;\n");
        }
        h.push_str("    uint xcl_tid = xcl_x_thread(gi);\n    lane_id = xcl_tid & 63u;\n    uint xcl_wave_base = WaveReadLaneFirst(xcl_tid) & ~31u;\n");
        h.push_str("    xcl_half = (xcl_wave_base >> 5) & 1u;\n    xcl_cw = xcl_wave_base >> 6;\n");
        h.push_str("    uint xcl_peer_base = xcl_wave_base ^ 32u;\n    xcl_xn = XCL_X_THREADS > xcl_peer_base ? min(32u, XCL_X_THREADS - xcl_peer_base) : 0u;\n");
    }

    pub fn finish(&self, body: &str) -> String {
        let mut h = String::new();
        let decoded: String = self.fmt_regs.iter().flat_map(|&q| fmt_decode(q, true)).map(|l| format!("    {l}\n")).collect();
        let body = &if self.packed_wave() {
            format!("    bool xcl_on = {};\n    bool hi_xcl_on = {};\n{decoded}{body}", super::wave_pack::EXEC_LO, super::wave_pack::EXEC_HI)
        } else {
            format!("    bool xcl_on = {};\n{decoded}{body}", self.exec_test())
        };
        h.push_str("// generated by XCL (RDNA2 -> HLSL), do not edit\n");
        if matches!(self.opt.mode, Mode::Pixel(_)) {
            // lane reads within a quad see helper lanes (`rla`)
            h.push_str("#define XCL_PIXEL 1\n");
        }
        h.push_str("RWByteAddressBuffer io : register(u0);\nRWByteAddressBuffer res : register(u1);\n");
        let windows = self.opt.mem_windows.clamp(1, 4);
        h.push_str("static uint xcl_mem_views = 0u;\n");
        if windows > 1 {
            h.push_str("static uint xcl_w = 0u;\nstatic uint xcl_wv = 0u;\nstatic uint xcl_uma_base = 0u;\n");
        }
        for n in 0..self.kept.keys.len() {
            let _ = writeln!(h, "static uint64_t xcl_k{n}_g = 0; static uint xcl_k{n}_s = 0u, xcl_k{n}_z = 0u; static uint4 xcl_k{n}_r = uint4(0u, 0u, 0u, 0u);");
        }
        h.push_str(MEM_ACCESSORS_HERE);
        if let Some(data) = self.opt.code_data.as_ref().filter(|_| self.code_loads) {
            let n = data.words.len();
            let words: Vec<String> = data.words.iter().map(|&w| hex(w)).collect();
            let _ = writeln!(h, "static const uint xcl_code_d[{n}] = {{ {} }};", words.join(", "));
            let _ = writeln!(h, "uint xcl_code(uint a) {{ uint i = (a - {}) >> 2; return i < {n}u ? xcl_code_d[i] : 0u; }}", hex(data.at));
            h.push_str("uint xcl_code_unaligned(uint a) { uint b = a & ~3u; uint s = (a & 3u) * 8u; uint lo = xcl_code(b); return s == 0u ? lo : ((lo >> s) | (xcl_code(b + 4u) << ((32u - s) & 31u))); }\n");
        }
        if self.carry_check {
            let _ = writeln!(
                h,
                "void xcl_carried() {{ uint at = io.Load({}u); if (at != 0u) {{ RWByteAddressBuffer xcl_db = ResourceDescriptorHeap[xcl_mem_views]; xcl_db.InterlockedOr(at, 1u); }} }}",
                super::IO_CARRY_AT * 4
            );
        }
        for (i, (_, cmp)) in self.static_used.iter().enumerate() {
            let k = self.opt.static_sampler_base as usize + i;
            let ty = if *cmp { "SamplerComparisonState" } else { "SamplerState" };
            let _ = writeln!(h, "{ty} xcl_ss{k} : register(s{k}, space1);");
        }
        h.push_str(&self.loop_budget.defines());
        h.push_str(if matches!(self.loop_budget, super::LoopBudget::Regions { .. }) { PRELUDE_START_REGIONS } else { PRELUDE_START });
        if self.packed_compute() {
            h.push_str("static uint xcl_valid_lanes;\n");
        }
        if !self.opt.guard_trip_counters {
            h.push_str("void xcl_trip(uint k) {}\n");
        } else if self.packed_compute() {
            h.push_str(&PRELUDE_TRIP_COUNTERS
                .replace("if (((xcl_tripped >> k) & 1u) != 0u) return;", "uint bit = k + select(and(k == 3u, lane_id >= 32u), 16u, 0u);\n    if (((xcl_tripped >> bit) & 1u) != 0u) return;")
                .replace("xcl_tripped | (1u << k)", "xcl_tripped | (1u << bit)")
                .replace("at + 4u * k, 1u, o", "at + 4u * k, select(k == 3u, 1u, (uint)(WaveGetLaneIndex() < xcl_valid_lanes) + (uint)(WaveGetLaneIndex() + 32u < xcl_valid_lanes)), o"));
        } else {
            h.push_str(PRELUDE_TRIP_COUNTERS);
        }
        if self.lane_independent() {
            // the thread's vote for every lane, and no lane read
            let (ballot, after) = (PRELUDE.find("uint2 ballot(bool b) {").unwrap(), PRELUDE.find("bool lanebit_at(").unwrap());
            h.push_str(&PRELUDE[..ballot]);
            h.push_str("uint2 ballot(bool b) { uint m = select(b, 0xFFFFFFFFu, 0u); return uint2(m, m); }\n");
            h.push_str(&PRELUDE[after..]);
        } else {
            h.push_str(PRELUDE);
        }
        if self.x64() {
            self.x64_prelude(&mut h);
        }
        if self.opt.loop_profile && matches!(self.opt.mode, Mode::Compute(_)) && body.contains("xcl_lp_done(") {
            super::loop_profile::prelude(&mut h, self.packed_compute());
        }
        if self.packed_wave() {
            if !self.packed_compute() {
                h.push_str("static uint xcl_valid_lanes;\n");
            }
            h.push_str(super::wave_pack::PRELUDE);
        }
        if let Some(u) = &self.upper {
            // wave64 VS / PS on a GPU with 32-lane waves only (`upper_lanes`)
            h.push_str("// the wave has 32 lanes: it is a console wave whose lanes 32..63 are not populated\nstatic bool xcl_hw32 = false;\n");
            for (v, l) in &u.shadows {
                let _ = writeln!(h, "static uint xcl_sh{v}_{l} = 0u; // v_writelane slot: v{v} lane {l}");
            }
        }
        let infos: Vec<String> = (0..BUF_FORMATS.len()).map(|i| format!("0x{:08X}u", buf_format_info(i))).collect();
        let _ = writeln!(h, "static const uint FMT_INFO[78] = {{ {} }};", infos.join(", "));
        let comps: Vec<String> = (0..BUF_FORMATS.len())
            .flat_map(|i| (0..4).map(move |c| buf_format_comp(buf_format_info(i), c)))
            .map(|e| format!("uint4(0x{:08X}u, 0x{:08X}u, 0x{:08X}u, 0x{:08X}u)", e[0], e[1], e[2], e[3]))
            .collect();
        let _ = writeln!(h, "static const uint4 FMT_COMP[{}] = {{ {} }};", comps.len(), comps.join(", "));
        h.push_str(PRELUDE_MEM);
        if d16_half_bits() {
            h.push_str(PRELUDE_D16_BITS);
        }
        let fixed_mem_access;
        let shaped_mem_access;
        let mem_access = if self.opt.bvh_node_fix {
            let (_, helpers) = PRELUDE_MEM_ACCESS.split_once("
uint4 ld_raw(").unwrap();
            fixed_mem_access = format!("{PRELUDE_BVH_NODE_FIX}uint4 ld_raw({helpers}");
            if self.opt.rt_miss_shape {
                miss_shape_engaged("the traversal's triangle miss");
                shaped_mem_access = fixed_mem_access.replacen(BVH_MISS_TODAY, BVH_MISS_SHAPE, 1);
                shaped_mem_access.as_str()
            } else {
                fixed_mem_access.as_str()
            }
        } else {
            PRELUDE_MEM_ACCESS
        };
        let grouped_ld_raw;
        let mem_access = if windows > 1 && self.page_groups && !self.packed_wave() && !self.code_loads && body.contains("ld_raw") && accessor_shrink() {
            grouped_ld_raw = mem_access.replacen(LD_RAW_LOADS, if group_fold() && !self.outline { LD_RAW_FOLDED } else { LD_RAW_GROUPED }, 1);
            grouped_ld_raw.as_str()
        } else {
            mem_access
        };
        if self.outline {
            let helper = |n: &str| matches!(n, "ld_raw" | "st_bytes" | "ld_raw_v" | "st_bytes_v");
            h.push_str(&outlined(mem_access, &helper));
            h.push_str(&outlined(&lane_helpers(mem_access), &helper));
        } else {
            h.push_str(mem_access);
            if windows > 1 {
                h.push_str(&lane_helpers(mem_access));
            }
        }
        if self.uses_scratch {
            h.push_str(PRELUDE_SCRATCH);
            if self.packed_compute() {
                h.push_str(&super::wave_pack::lane_code(PRELUDE_SCRATCH, true));
            }
        }
        if self.dynamic_f16_rm {
            h.push_str("static uint xcl_fp16_rm = 0u;\n");
        }
        let mut sg: BTreeSet<u64> = self.sgprs.clone();
        sg.extend([106, 107, 124, 126, 127]);
        sg.extend(&self.fmt_regs);
        let load_sgprs = |h: &mut String| {
            let ngg = matches!(self.opt.mode, Mode::Mesh(_));
            if ngg {
                let delta = super::NGG_USER_DISPLACEMENT;
                let _ = writeln!(h, "    uint xcl_ngg_displacement = select(io.Load({}u) == {delta}u, {delta}u, 0u);", super::IO_NGG_USER_DISPLACEMENT * 4);
            }
            let _ = writeln!(h, "    xcl_mem_views = io.Load({}u);", super::IO_MEM_VIEWS * 4);
            if windows > 1 {
                let _ = writeln!(h, "    xcl_w = 0u;\n    xcl_uma_base = io.Load({}u);\n    xcl_page_table = xcl_topology_for_recording(io.Load({}u));", super::IO_UMA_BASE_HI * 4, super::IO_PHYSICAL_TABLE * 4);
            }
            for &c in &sg {
                if ngg && (8..32).contains(&c) {
                    let _ = writeln!(h, "    uint {} = io.Load(xcl_ngg_displacement + {}u);", sname(c).unwrap(), c * 4);
                } else {
                    let _ = writeln!(h, "    uint {} = io.Load({}u);", sname(c).unwrap(), c * 4);
                }
            }
        };
        match &self.opt.mode {
            Mode::Kernel => {
                // hw_wave 64 with a wave32 program: the wave-size independent form (two halves)
                let split = self.opt.hw_wave == 64 && !self.opt.wave64;
                let lanes = if self.opt.wave64 || split { 64 } else { 32 };
                if self.uses_lds && !self.x64_lds() {
                    h.push_str("groupshared uint xcl_lds[8192]; // D3D12 limit: 32 KB (the console allows 64 KB)\n");
                }
                // split wave64: 64 threads (the console wave) in two hardware wave32s
                let hw_lanes = if self.x64() { 32 } else { lanes };
                let _ = writeln!(h, "[WaveSize({hw_lanes})]\n[numthreads({lanes}, 1, 1)]\nvoid main(uint gi : SV_GroupIndex)\n{{");
                if split {
                    h.push_str("    uint xcl_hw_lane = WaveGetLaneIndex();\n    xcl_w32 = WaveGetLaneCount() > 32u;\n    xcl_half = xcl_w32 ? xcl_hw_lane >> 5 : 0u;\n    lane_id = xcl_hw_lane & 31u;\n");
                } else if self.x64() {
                    self.x64_entry(&mut h);
                    // the console lane: its registers in io / res
                    h.push_str("    uint xcl_hw_lane = xcl_tid;\n");
                } else {
                    h.push_str("    uint xcl_hw_lane = WaveGetLaneIndex();\n    lane_id = xcl_hw_lane;\n");
                }
                load_sgprs(&mut h);
                let _ = writeln!(h, "    uint scc = io.Load({}u);", KERNEL_SCC_SLOT * 4);
                for &v in &self.vgprs {
                    let _ = writeln!(h, "    uint v{v} = io.Load(({}u + xcl_hw_lane * {}u + {v}u) * 4u);", KERNEL_SGPRS, KERNEL_VGPRS);
                }
                h.push_str(body);
                h.push_str("    if (xcl_hw_lane == 0u) {\n");
                for &c in &sg {
                    let _ = writeln!(h, "        res.Store({}u, {});", c * 4, sname(c).unwrap());
                }
                let _ = writeln!(h, "        res.Store({}u, scc);", KERNEL_SCC_SLOT * 4);
                h.push_str("    }\n");
                if self.x64() {
                    // the upper half's scalar state too: the runner checks both halves agree
                    h.push_str("    if (xcl_tid == 32u) {\n");
                    for &c in &sg {
                        let _ = writeln!(h, "        res.Store({}u, {});", (KERNEL_SPLIT_SGPRS + c as usize) * 4, sname(c).unwrap());
                    }
                    let _ = writeln!(h, "        res.Store({}u, scc);", (KERNEL_SPLIT_SGPRS + KERNEL_SCC_SLOT) * 4);
                    let _ = writeln!(h, "        res.Store({}u, {KERNEL_SPLIT_MAGIC}u);", (KERNEL_SPLIT_SGPRS + KERNEL_SGPRS) * 4);
                    h.push_str("    }\n");
                }
                for &v in &self.vgprs {
                    let _ = writeln!(h, "    res.Store(({}u + xcl_hw_lane * {}u + {v}u) * 4u, v{v});", KERNEL_SGPRS, KERNEL_VGPRS);
                }
                h.push_str("}\n");
            }
            Mode::Vertex(vs) => {
                h.push_str("struct XclIn {\n");
                let inputs: Vec<&SigElement> = vs.inputs.iter().filter(|e| e.system_value == 0 && !e.name.starts_with("SV_")).collect();
                let mut attributes = BTreeMap::new();
                for (index, e) in inputs.iter().enumerate() {
                    let register = e.register;
                    let packed = inputs.iter().filter(|other| other.register == register).take(2).count() == 2;
                    let mask = if packed { e.mask & 0xF } else { 0xF };
                    let width = mask.count_ones();
                    if width == 0 {
                        continue;
                    }
                    let name = if packed { format!("a{register}_{index}") } else { format!("a{register}") };
                    let _ = writeln!(h, "    {}{width} {name} : {};", hlsl_type(e), e.semantic());
                    if let Some(base) = vs.input_vgpr(register) {
                        let lanes = (0u64..4).filter(|&lane| mask & (1 << lane) != 0);
                        for (component, lane) in lanes.enumerate() {
                            attributes.entry(base + lane).or_insert_with(|| format!("asuint(xi.{name}[{component}])"));
                        }
                    }
                }
                h.push_str("    uint xcl_vid : SV_VertexID;\n    uint xcl_iid : SV_InstanceID;\n};\n");
                out_struct(&mut h, "XclOut", &vs.outputs);
                h.push_str("XclOut main(XclIn xi)\n{\n    XclOut xo = (XclOut)0;\n");
                h.push_str(&self.psvs_decl());
                h.push_str(if self.opt.wave64 { "    lane_id = WaveGetLaneIndex();\n" } else { "    uint xcl_hw_lane = WaveGetLaneIndex();\n    xcl_w32 = WaveGetLaneCount() > 32u;\n    xcl_half = xcl_w32 ? xcl_hw_lane >> 5 : 0u;\n    lane_id = xcl_hw_lane & 31u;\n" });
                if self.upper.is_some() {
                    h.push_str("    xcl_hw32 = WaveGetLaneCount() < 64u;\n");
                }
                load_sgprs(&mut h);
                h.push_str("    uint scc = 0u;\n    { uint2 e0 = ballot(true); exec_lo = e0.x; exec_hi = e0.y; }\n");
                for &v in &self.vgprs {
                    // SV_VertexID / SV_InstanceID listed in ISG1 come through the fetch shader like an
                    // attribute (retail VInstanced* read the instance id in v8 = r1)
                    let sv_at = vs.inputs.iter().find(|e| matches!(e.system_value, 6 | 8) && vs.input_vgpr(e.register) == Some(v));
                    let init = if v == 0 {
                        "xi.xcl_vid".to_string()
                    } else if v == 3 {
                        "xi.xcl_iid".to_string()
                    } else if let Some(e) = sv_at {
                        if e.system_value == 6 { "xi.xcl_vid" } else { "xi.xcl_iid" }.to_string()
                    } else {
                        attributes.remove(&v).unwrap_or_else(|| "0u".into())
                    };
                    let _ = writeln!(h, "    uint v{v} = {init};");
                }
                h.push_str(body);
                h.push_str("    return xo;\n}\n");
            }
            Mode::Compute(cs) => {
                let lanes = if self.opt.wave64 { 64 } else { 32 };
                let packed = self.packed_compute();
                if self.uses_lds && !self.x64_lds() {
                    h.push_str("groupshared uint xcl_lds[8192]; // D3D12 limit: 32 KB (the console allows 64 KB)\n");
                }
                let [x, y, z] = cs.threads;
                // split wave64: the same group in hardware wave32s (a console wave = two of them)
                let hw_lanes = if self.x64() || packed { 32 } else { lanes };
                let host = if packed { [(x * y * z).div_ceil(64) * 32, 1, 1] } else { cs.threads };
                // 2-D / 3-D groups: the PC driver need not form its waves from consecutive
                // thread indices (AMD RDNA4 lays them out in 2 x 2 quads: lanes 0, 1, 4, 5, 8 …
                // of an 8 x 8 group; NVIDIA differs too), the console does – a hardware wave
                // takes the next `lanes` console threads as it arrives, lane l the l-th of them
                // (the lane-independent form reads no wave: a thread is the console thread
                // D3D12 says it is)
                let lone = self.lane_independent();
                let reorder = !packed && !self.x64() && !lone && y * z > 1;
                if reorder {
                    // console threads handed to waves so far: the program's top LDS word while
                    // the waves take their threads (the console's LDS starts undefined; D3D12's
                    // 32 KB has no room for another word next to a full `xcl_lds`)
                    if self.uses_lds && !self.x64_lds() {
                        h.push_str("#define XCL_WT xcl_lds[8191u]\n");
                    } else {
                        h.push_str("groupshared uint xcl_wt;\n#define XCL_WT xcl_wt\n");
                    }
                }
                self.safe_barrier_prelude(&mut h);
                let [hx, hy, hz] = host;
                let _ = writeln!(
                    h,
                    "{}[numthreads({hx}, {hy}, {hz})]\nvoid main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint gi : SV_GroupIndex)\n{{",
                    if lone { String::new() } else { format!("[WaveSize({hw_lanes})]\n") }
                );
                if self.group_spread() {
                    let _ = writeln!(
                        h,
                        "    {{\n        uint2 xcl_sp = io.Load2({}u);\n        if (xcl_sp.x != 0u) {{\n            uint xcl_g = gid.x + {}u * gid.y;\n            if (xcl_g >= xcl_sp.x * xcl_sp.y) return;\n            gid = uint3(xcl_g % xcl_sp.x, xcl_g / xcl_sp.x, gid.z);\n        }}\n    }}",
                        super::IO_GROUP_SPREAD[0] * 4,
                        super::GROUP_SPREAD_WIDTH
                    );
                }
                if self.material_gate.is_some() { h.push_str(super::pso::material_gate::ENTRY); }
                if self.safe_barrier {
                    h.push_str("    xcl_s_barrier_init(gi);\n");
                }
                if packed {
                    let total = x * y * z;
                    let wave = if total <= 64 { "0u" } else { "WaveReadLaneFirst(gi) / 32u" };
                    let _ = writeln!(h, "    uint xcl_wave = {wave};\n    uint xcl_slot = WaveGetLaneIndex();\n    uint hi_xcl_slot = xcl_slot + 32u;\n    lane_id = xcl_slot;");
                    if total % 64 == 0 {
                        h.push_str("    xcl_valid_lanes = 64u;\n    uint xcl_valid_lo = 0xFFFFFFFFu;\n    uint xcl_valid_hi = 0xFFFFFFFFu;\n");
                    } else {
                        let _ = writeln!(h, "    xcl_valid_lanes = min(64u, {total}u - 64u * xcl_wave);");
                        h.push_str("    uint xcl_valid_lo = WaveActiveBallot(xcl_slot < xcl_valid_lanes).x;\n    uint xcl_valid_hi = WaveActiveBallot(hi_xcl_slot < xcl_valid_lanes).x;\n");
                    }
                    h.push_str("    uint xcl_tid = 64u * xcl_wave + xcl_slot;\n    uint hi_xcl_tid = xcl_tid + 32u;\n");
                    let _ = writeln!(h, "    gtid = uint3(xcl_tid % {x}u, (xcl_tid / {x}u) % {y}u, xcl_tid / {}u);\n    uint3 hi_gtid = uint3(hi_xcl_tid % {x}u, (hi_xcl_tid / {x}u) % {y}u, hi_xcl_tid / {}u);", x * y, x * y);
                } else if self.x64() {
                    // the console thread's ids (`xcl_x_thread`), not this hardware thread's
                    self.x64_entry(&mut h);
                    let _ = writeln!(h, "    gtid = uint3(xcl_tid % {x}u, (xcl_tid / {x}u) % {y}u, xcl_tid / {}u);\n    gi = xcl_tid;", x * y);
                } else if reorder {
                    let t = x * y * z;
                    let _ = writeln!(
                        h,
                        "    if (gi == 0u) XCL_WT = 0u;\n    GroupMemoryBarrierWithGroupSync();\n    lane_id = WaveGetLaneIndex();\n    {{\n        bool full = WaveActiveCountBits(true) == {lanes}u;\n        uint base = {}u;\n        if (WaveIsFirstLane() && full) InterlockedAdd(XCL_WT, {lanes}u, base);\n        uint xcl_tid = WaveReadLaneFirst(base) + lane_id;\n        gtid = uint3(xcl_tid % {x}u, (xcl_tid / {x}u) % {y}u, xcl_tid / {}u);\n        gi = xcl_tid;\n    }}\n    GroupMemoryBarrierWithGroupSync(); // all waves have their threads before the program writes LDS",
                        t & !(lanes - 1),
                        x * y
                    );
                } else if lone {
                    // the thread's lane of its console wave: a wave takes the next 64 threads
                    // of the group (what ADDTID addresses by; TG_SIZE below has the wave)
                    let _ = writeln!(h, "    lane_id = gi % {lanes}u;");
                } else {
                    h.push_str("    lane_id = WaveGetLaneIndex();\n");
                }
                load_sgprs(&mut h);
                // system SGPRs after the user data: enabled group ids, then TG_SIZE
                let mut next = cs.user_sgprs as u64;
                for (k, c) in ["x", "y", "z"].iter().enumerate() {
                    if cs.tgid[k] {
                        if sg.contains(&next) {
                            let _ = writeln!(h, "    {} = gid.{c};", sname(next).unwrap());
                        }
                        next += 1;
                    }
                }
                if cs.tg_size && sg.contains(&next) {
                    // waves in the group: a last, partial wave counts (96 threads: 2 of 64)
                    let wave = if packed { "xcl_wave".into() } else if self.x64() { "xcl_cw".into() } else { format!("(gi / {lanes}u)") };
                    let _ = writeln!(h, "    {} = {}u | ({wave} << 6);", sname(next).unwrap(), (x * y * z).div_ceil(lanes));
                }
                if self.thread_limited() {
                    // a dispatch with thread dimensions (io[`IO_THREAD_LIMIT`]): a lane whose console
                    // thread (its group times the group size plus its thread in the group) is at or
                    // past an axis's count is not in EXEC, as the console never starts it. A count
                    // of 0 (no limit) less 1 passes every thread: one load and a compare an axis,
                    // no branch, the same EXEC as before for every other dispatch
                    let at = super::IO_THREAD_LIMIT[0] * 4;
                    let live = |gtid: &str| format!("all(gid * uint3({x}u, {y}u, {z}u) + {gtid} <= xcl_tl)");
                    if packed {
                        let _ = writeln!(
                            h,
                            "    uint scc = 0u;\n    {{\n        uint3 xcl_tl = io.Load3({at}u) - 1u;\n        exec_lo = xcl_valid_lo & WaveActiveBallot({}).x;\n        exec_hi = xcl_valid_hi & WaveActiveBallot({}).x;\n    }}",
                            live("gtid"),
                            live("hi_gtid")
                        );
                    } else {
                        let _ = writeln!(
                            h,
                            "    uint scc = 0u;\n    {{\n        uint3 xcl_tl = io.Load3({at}u) - 1u;\n        uint2 e0 = {}({});\n        exec_lo = e0.x; exec_hi = e0.y;\n    }}",
                            self.ballot_fn(),
                            live("gtid")
                        );
                    }
                    // a wave with no thread left (one wholly past the count in a group of several)
                    // is one the console does not start: it leaves (from the early-exit-safe
                    // barrier too), but not where a plain group barrier would wait for it
                    if !body.contains("GroupMemoryBarrierWithGroupSync") {
                        let leave = if self.safe_barrier { "xcl_s_barrier_exit(); " } else { "" };
                        let _ = writeln!(h, "    if ((exec_lo | exec_hi) == 0u) {{ {leave}return; }}");
                    }
                } else if packed {
                    h.push_str("    uint scc = 0u;\n    exec_lo = xcl_valid_lo;\n    exec_hi = xcl_valid_hi;\n");
                } else {
                    let _ = writeln!(h, "    uint scc = 0u;\n    {{ uint2 e0 = {}(true); exec_lo = e0.x; exec_hi = e0.y; }}", self.ballot_fn());
                }
                for &v in &self.vgprs {
                    let init = match v {
                        0 => "gtid.x",
                        1 if cs.tid_components >= 2 => "gtid.y",
                        2 if cs.tid_components >= 3 => "gtid.z",
                        _ => "0u",
                    };
                    let _ = writeln!(h, "    uint v{v} = {init};");
                    if packed {
                        let sep = if init.starts_with("gtid.") { "hi_" } else { "" };
                        let _ = writeln!(h, "    uint hi_v{v} = {sep}{init};");
                    }
                }
                h.push_str(body);
                if self.safe_barrier {
                    h.push_str("    xcl_s_barrier_exit();\n");
                }
                h.push_str("}\n");
            }
            Mode::Mesh(ms) if self.opt.mesh_native.is_some() => {
                let native = self.opt.mesh_native.as_ref().unwrap();
                let packed = self.mesh_packed();
                let multi = self.mesh_multi();
                let (decl, fill) = native_mesh_vertex(ms, native.ps_inputs.as_deref());
                h.push_str(&decl);
                if self.uses_lds {
                    let words = native.lds_bytes.div_ceil(4);
                    let _ = writeln!(h, "#define XCL_LDS_WORDS {words}u\ngroupshared uint xcl_lds[{words}];");
                    h.push_str(super::wave_pack::LDS);
                }
                if multi {
                    // the host wave ids, taken in arrival order (`xcl_wave`), and the group's
                    // output counts, summed over the waves: the console's allocation request is
                    // the group's, and every wave's export bound needs it
                    h.push_str("groupshared uint xcl_ms_ticket;\ngroupshared uint xcl_ms_counts[2];\n");
                }
                let (t, mv, mp) = (ms.threads, ms.max_vertices, ms.max_primitives);
                // console lanes of one console wave, and with more than one console wave in the
                // group the host's 32-lane waves, one per console wave
                let lanes = if self.opt.wave64 { 64u32 } else { 32u32 };
                let threads = if multi { t / lanes * 32 } else { t.min(32) };
                let valid = if multi { lanes } else { t };
                let _ = writeln!(
                    h,
                    "[outputtopology(\"triangle\")]\n[numthreads({threads}, 1, 1)]\nvoid main(uint gi : SV_GroupIndex, uint3 gid : SV_GroupID, out vertices XclVert verts[{mv}], out indices uint3 tris[{mp}])\n{{"
                );
                h.push_str("    lane_id = WaveGetLaneIndex();\n    uint xcl_slot = lane_id;\n    uint xcl_ms_nv = 0u;\n    uint xcl_ms_np = 0u;\n");
                if multi {
                    // A host need not give a host wave a wave-aligned run of flat thread ids
                    // (NVIDIA fills 2-D groups from 16 x 2 tiles), so `gi / 32` is not this
                    // wave's index: each wave takes the next id from an LDS counter. Ported
                    // idea: VIctory-NVIDIA 854f57ff7a856aba3fc55540968289c2da7c4c86 (port of
                    // Vice-Tay c125c0c05f62f8eefb9049048a936d7edacf505f, fxceless #1243),
                    // GPL-3.0-or-later as this tree.
                    h.push_str("    if (gi == 0u) { xcl_ms_ticket = 0u; xcl_ms_counts[0] = 0u; xcl_ms_counts[1] = 0u; }\n");
                    h.push_str("    GroupMemoryBarrierWithGroupSync();\n");
                    h.push_str("    uint xcl_ticket = 0u;\n    InterlockedAdd(xcl_ms_ticket, (xcl_slot == 0u) ? 1u : 0u, xcl_ticket);\n");
                    let _ = writeln!(h, "    uint xcl_wave = WaveReadLaneFirst(xcl_ticket);\n    uint xcl_thread = xcl_wave * {lanes}u + xcl_slot;");
                }
                if packed {
                    let _ = writeln!(h, "    xcl_valid_lanes = {valid}u;\n    uint hi_xcl_slot = xcl_slot + 32u;");
                    if multi {
                        h.push_str("    uint hi_xcl_thread = xcl_thread + 32u;\n");
                    }
                }
                for prefix in if packed { &["", "hi_"][..] } else { &[""][..] } {
                    for k in 0..ms.vert_dwords() / 4 {
                        let _ = writeln!(h, "    uint4 {prefix}xcl_ov{k} = uint4(0u, 0u, 0u, 0u);");
                    }
                    let _ = writeln!(h, "    uint {prefix}xcl_op = 0x80000000u;");
                }
                load_sgprs(&mut h);
                if sg.contains(&3) {
                    if multi {
                        // the console wave this thread is in (bits 24..27 of the group info SGPR)
                        h.push_str("    s3 = (s3 & 0xF0FFFFFFu) | (xcl_wave << 24u);\n");
                    } else {
                        h.push_str("    s3 &= 0xF0FFFFFFu;\n");
                    }
                }
                h.push_str("    uint scc = 0u;\n    exec_lo = WaveActiveBallot(true).x;\n");
                if packed {
                    let _ = writeln!(h, "    exec_hi = WaveActiveBallot(hi_xcl_slot < {valid}u).x;");
                } else {
                    h.push_str("    exec_hi = 0u;\n");
                }
                for &v in &self.vgprs {
                    let init = if v != 5 {
                        "0u".into()
                    } else if multi {
                        format!("gid.x * {t}u + xcl_thread")
                    } else {
                        format!("gid.x * {t}u + xcl_slot")
                    };
                    let _ = writeln!(h, "    uint v{v} = {init};");
                    if packed {
                        let _ = writeln!(h, "    uint hi_v{v} = {};", super::wave_pack::lane_code(&init, true));
                    }
                }
                h.push_str(body);
                if multi {
                    // Each wave's counts are its own (0 for a wave the console gives no request);
                    // the group's counts are their sum, and every wave needs them for its export
                    // bound. D3D12 takes SetMeshOutputCounts from the group's first active thread
                    // and requires the call to dominate every output write.
                    h.push_str("    if (xcl_slot == 0u) { InterlockedAdd(xcl_ms_counts[0], xcl_ms_nv); InterlockedAdd(xcl_ms_counts[1], xcl_ms_np); }\n");
                    h.push_str("    GroupMemoryBarrierWithGroupSync();\n");
                    let _ = writeln!(h, "    uint xcl_nv = min(xcl_ms_counts[0], {mv}u);\n    uint xcl_np = min(xcl_ms_counts[1], {mp}u);");
                } else {
                    let _ = writeln!(h, "    uint xcl_nv = min(WaveReadLaneFirst(xcl_ms_nv), {mv}u);\n    uint xcl_np = min(WaveReadLaneFirst(xcl_ms_np), {mp}u);");
                }
                h.push_str("    SetMeshOutputCounts(xcl_nv, xcl_np);\n");
                if multi {
                    h.push_str("    GroupMemoryBarrierWithGroupSync();\n");
                }
                // the console thread this invocation exports vertex and primitive for
                let slot = if multi { "xcl_thread" } else { "xcl_slot" };
                let outputs = format!(
                    "    if ({slot} < xcl_nv) {{\n{fill}        verts[{slot}] = o;\n    }}\n    if ({slot} < xcl_np) {{\n        uint3 x = {};\n        bool bad = or((xcl_op >> 31) != 0u, any(x >= xcl_nv));\n        tris[{slot}] = select(bad, uint3(0u, 0u, 0u), x);\n    }}\n",
                    prim_indices("xcl_op")
                );
                h.push_str(&outputs);
                if packed {
                    h.push_str(&super::wave_pack::lane_code(&outputs, true));
                }
                h.push_str("}\n");
            }
            Mode::Mesh(ms) => {
                // split wave64: each console wave in two hardware wave32s (`PRELUDE_X64`)
                let native_lanes = if !self.opt.wave64 || self.x64() { 32 } else { 64 };
                let lanes = if self.opt.wave64 { 64 } else { 32 };
                if self.uses_lds && !self.x64_lds() {
                    h.push_str("groupshared uint xcl_lds[8192]; // D3D12 limit: 32 KB (the console allows 64 KB)\n");
                }
                self.safe_barrier_prelude(&mut h);
                let t = ms.threads;
                let _ = writeln!(h, "[WaveSize({native_lanes})]\n[numthreads({t}, 1, 1)]\nvoid main(uint gi : SV_GroupIndex, uint3 gid : SV_GroupID)\n{{");
                if self.safe_barrier {
                    h.push_str("    xcl_s_barrier_init(gi);\n");
                }
                if self.x64() {
                    // the console thread's index (`xcl_x_thread`), not this hardware thread's
                    self.x64_entry(&mut h);
                    h.push_str("    gi = xcl_tid;\n");
                } else {
                    h.push_str("    lane_id = WaveGetLaneIndex();\n");
                }
                // thread index in the group as the console numbers it: wave · lanes + lane
                let wave = if self.x64() { "xcl_cw".into() } else { format!("gi / {lanes}u") };
                let _ = writeln!(h, "    uint xcl_wave = {wave};\n    uint xcl_slot = xcl_wave * {lanes}u + lane_id;");
                let _ = writeln!(h, "    uint xcl_rec = gid.x * {}u;", ms.record_dwords());
                let _ = writeln!(h, "    uint xcl_vtx = xcl_rec + {MESH_HEADER}u + xcl_slot * {}u;", ms.vert_dwords());
                let _ = writeln!(h, "    uint xcl_prm = xcl_rec + {}u + xcl_slot;", MESH_HEADER + ms.max_vertices as usize * ms.vert_dwords());
                // record memory is used again and again (`bind::two_pass_scratch`): nothing of an
                // earlier dispatch stays where the second pass reads – this thread's primitive is
                // null and the group's counts 0 until the program exports them
                let _ = writeln!(h, "    if (xcl_slot < {}u) res.Store(xcl_prm * 4u, 0x80000000u);\n    if (gi == 0u) res.Store2(xcl_rec * 4u, uint2(0u, 0u));", ms.max_primitives);
                load_sgprs(&mut h);
                if sg.contains(&3) {
                    h.push_str("    s3 = (s3 & 0xF0FFFFFFu) | (xcl_wave << 24);\n");
                }
                let _ = writeln!(h, "    uint scc = 0u;\n    {{ uint2 e0 = {}(true); exec_lo = e0.x; exec_hi = e0.y; }}", self.ballot_fn());
                for &v in &self.vgprs {
                    let init = if v == 5 { format!("gid.x * {t}u + xcl_slot") } else { "0u".into() };
                    let _ = writeln!(h, "    uint v{v} = {init};");
                }
                h.push_str(body);
                if self.safe_barrier {
                    h.push_str("    xcl_s_barrier_exit();\n");
                }
                h.push_str("}\n");
            }
            Mode::Geometry(g) => {
                if !self.x64() {
                    let pg = super::GS_PRIMS_PER_GROUP;
                    let rec = g.record();
                    let (vd, vb) = (rec.vert_dwords(), g.vertex_bytes());
                    let (maxv, maxp) = (rec.max_vertices, rec.max_primitives);
                    let maxt = g.max_vertex_count.saturating_sub(2).max(1);
                    let nreg = g.input_registers();
                    let fetched = super::fetched_registers(&g.es_inputs);
                    h.push_str("groupshared uint xcl_lds[8192]; // D3D12 limit: 32 KB (the console allows 64 KB)\n");
                    h.push_str("[WaveSize(64)]\n[numthreads(64, 1, 1)]\nvoid main(uint gi : SV_GroupIndex, uint3 gid : SV_GroupID)\n{\n");
                    h.push_str("    lane_id = WaveGetLaneIndex();\n");
                    let _ = writeln!(h, "    uint xcl_total = io.Load({}u);\n    uint xcl_vin = io.Load({}u);", super::IO_GS_PRIMS * 4, super::IO_GS_VERTICES * 4);
                    let _ = writeln!(h, "    uint xcl_p0 = gid.x * {pg}u;\n    uint xcl_np = xcl_total > xcl_p0 ? min({pg}u, xcl_total - xcl_p0) : 0u;\n    uint xcl_nv = 3u * xcl_np;");
                    let _ = writeln!(h, "    uint xcl_rec = gid.x * {}u;", rec.record_dwords());
                    let _ = writeln!(h, "    uint xcl_emitted = 0u, xcl_strip = 0u, xcl_ntri = 0u, xcl_gs_base = 0xFFFFFFFFu;\n    uint xcl_tri[{maxt}];");
                    load_sgprs(&mut h);
                    if sg.contains(&2) {
                        let _ = writeln!(h, "    s2 = {}u; // GS output area in LDS (after the ES items)", g.es_ring_bytes());
                    }
                    let item = g.es_item_bytes() / 4;
                    if sg.contains(&3) {
                        h.push_str("    s3 = xcl_nv | (xcl_np << 8); // merged wave info: ES vertices, GS primitives, wave 0\n");
                    }
                    h.push_str("    uint scc = 0u;\n    { uint2 e0 = ballot(true); exec_lo = e0.x; exec_hi = e0.y; }\n");
                    for &v in &self.vgprs {
                        let init = match v {
                            0 => format!("(lane_id < xcl_np) ? ((lane_id * 3u * {item}u) | ((lane_id * 3u + 1u) * {item}u << 16)) : 0u"),
                            1 => format!("(lane_id < xcl_np) ? ((lane_id * 3u + 2u) * {item}u) : 0u"),
                            2 => "xcl_p0 + lane_id".to_string(),
                            5 => "xcl_p0 * 3u + lane_id".to_string(),
                            // the fetch shader's VGPRs: four per register the ES reads (`fetched_registers`);
                            // the pre-fetched vertices hold one float4 per register
                            v if v >= 9 && ((v - 9) / 4) < fetched.len() as u64 && fetched[((v - 9) / 4) as usize] < nreg => {
                                let (r, c) = (fetched[((v - 9) / 4) as usize], (v - 9) % 4);
                                format!("(lane_id < xcl_nv) ? mem.Load(xcl_vin + ((xcl_p0 * 3u + lane_id) * {nreg}u + {r}u) * 16u + {}u) : 0u", c * 4)
                            }
                            _ => "0u".to_string(),
                        };
                        let _ = writeln!(h, "    uint v{v} = {init};");
                    }
                    h.push_str(body);
                    let pos_reg = g.outputs.iter().find(|e| e.system_value == 1).map(|e| e.register).unwrap_or(0);
                    let regs: Vec<u32> = std::iter::once(pos_reg).chain(ranked(&g.outputs, true).iter().map(|e| e.register)).collect();
                    h.push_str("    uint xcl_vb = WavePrefixSum(xcl_emitted);\n    uint xcl_tb = WavePrefixSum(xcl_ntri);\n");
                    h.push_str("    uint xcl_tv = WaveActiveSum(xcl_emitted);\n    uint xcl_tt = WaveActiveSum(xcl_ntri);\n");
                    let _ = writeln!(h, "    if (lane_id == 0u) {{ res.Store(xcl_rec * 4u, min(xcl_tv, {maxv}u)); res.Store(xcl_rec * 4u + 4u, min(xcl_tt, {maxp}u)); }}");
                    let _ = writeln!(h, "    for (uint k = 0u; k < xcl_emitted && xcl_gs_base != 0xFFFFFFFFu; k++) {{\n        uint vi = xcl_vb + k;\n        if (vi >= {maxv}u) break;");
                    let _ = writeln!(h, "        uint src = xcl_gs_base + k * {vb}u;\n        uint dst = xcl_rec + {MESH_HEADER}u + vi * {vd}u;");
                    for (slot, r) in regs.iter().enumerate() {
                        for c in 0..4 {
                            let _ = writeln!(h, "        res.Store((dst + {}u) * 4u, xcl_lds[((src + {}u) >> 2) & 8191u]);", 4 * slot + c, 16 * r + 4 * c as u32);
                        }
                    }
                    h.push_str("    }\n");
                    let _ = writeln!(h, "    for (uint j = 0u; j < xcl_ntri; j++) {{\n        uint t = xcl_tri[j];\n        if (xcl_tb + j >= {maxp}u) break;");
                    let _ = writeln!(
                        h,
                        "        res.Store((xcl_rec + {}u + xcl_tb + j) * 4u, {});\n    }}",
                        MESH_HEADER + maxv as usize * vd,
                        gs_record_prim(maxv)
                    );
                    h.push_str("}\n");
                } else {
                let pg = super::GS_PRIMS_PER_GROUP;
                let rec = g.record();
                let (vd, vb) = (rec.vert_dwords(), g.vertex_bytes());
                let (maxv, maxp) = (rec.max_vertices, rec.max_primitives);
                let maxt = g.max_vertex_count.saturating_sub(2).max(1);
                let nreg = g.input_registers();
                let fetched = super::fetched_registers(&g.es_inputs);
                // split wave64 (the native form is above): the ES in both hardware wave32s, the GS
                // (at most 21 primitives) in the lower one alone; `xcl_lds` comes with `PRELUDE_X64`
                h.push_str("[WaveSize(32)]\n[numthreads(64, 1, 1)]\nvoid main(uint gi : SV_GroupIndex, uint3 gid : SV_GroupID)\n{\n");
                h.push_str("    uint xcl_tid = xcl_x_thread(gi);\n    gi = xcl_tid;\n");
                let _ = writeln!(h, "    uint xcl_total = io.Load({}u);\n    uint xcl_vin = io.Load({}u);", super::IO_GS_PRIMS * 4, super::IO_GS_VERTICES * 4);
                let _ = writeln!(h, "    uint xcl_p0 = gid.x * {pg}u;\n    uint xcl_np = xcl_total > xcl_p0 ? min({pg}u, xcl_total - xcl_p0) : 0u;\n    uint xcl_nv = 3u * xcl_np;");
                let _ = writeln!(h, "    uint xcl_rec = gid.x * {}u;", rec.record_dwords());
                let item = g.es_item_bytes() / 4; // dwords per ES vertex
                let gs_start = g.gs_start.unwrap_or(0);
                let phase = |h: &mut String, es: bool| {
                    h.push_str("    {\n");
                    let _ = writeln!(h, "        bool xcl_es_phase = {};", if es { "true" } else { "false" });
                    let _ = writeln!(h, "        uint xcl_entry_pc = {}u;", if es { 0 } else { gs_start });
                    // the GS phase has no other half to exchange with
                    let _ = writeln!(h, "        lane_id = gi; xcl_half = WaveReadLaneFirst(gi) >> 5; xcl_xn = {}u;", if es { 32 } else { 0 });
                    let _ = writeln!(h, "        uint xcl_emitted = 0u, xcl_strip = 0u, xcl_ntri = 0u, xcl_gs_base = 0xFFFFFFFFu;\n        uint xcl_tri[{maxt}];");
                    load_sgprs(h);
                    if sg.contains(&2) {
                        let _ = writeln!(h, "        s2 = {}u; // GS output area in LDS (after the ES items)", g.es_ring_bytes());
                    }
                    if sg.contains(&3) {
                        h.push_str("        s3 = xcl_nv | (xcl_np << 8); // merged wave info: ES vertices, GS primitives, wave 0\n");
                    }
                    h.push_str("        uint scc = 0u;\n        { uint2 e0 = xcl_x_ballot(true); exec_lo = e0.x; exec_hi = e0.y; }\n");
                    for &v in &self.vgprs {
                        let init = match v {
                            // LDS dword offsets of the triangle's vertices (ES vertex i at i · item)
                            0 => format!("(lane_id < xcl_np) ? ((lane_id * 3u * {item}u) | ((lane_id * 3u + 1u) * {item}u << 16)) : 0u"),
                            1 => format!("(lane_id < xcl_np) ? ((lane_id * 3u + 2u) * {item}u) : 0u"),
                            2 => "xcl_p0 + lane_id".to_string(),
                            5 => "xcl_p0 * 3u + lane_id".to_string(),
                            // the fetch shader's VGPRs: four per register the ES reads (`fetched_registers`);
                            // the pre-fetched vertices hold one float4 per register
                            v if v >= 9 && ((v - 9) / 4) < fetched.len() as u64 && fetched[((v - 9) / 4) as usize] < nreg => {
                                let (r, c) = (fetched[((v - 9) / 4) as usize], (v - 9) % 4);
                                format!("(lane_id < xcl_nv) ? mem.Load(xcl_vin + ((xcl_p0 * 3u + lane_id) * {nreg}u + {r}u) * 16u + {}u) : 0u", c * 4)
                            }
                            _ => "0u".to_string(),
                        };
                        let _ = writeln!(h, "        uint v{v} = {init};");
                    }
                    h.push_str(body);
                    if es {
                        h.push_str("    }\n");
                    }
                };
                phase(&mut h, true);
                h.push_str("    GroupMemoryBarrierWithGroupSync();\n    if (gi < 32u)\n");
                phase(&mut h, false);
                // emitted vertices (LDS, register r at +16·r) and strip triangles → the record
                let pos_reg = g.outputs.iter().find(|e| e.system_value == 1).map(|e| e.register).unwrap_or(0);
                let regs: Vec<u32> = std::iter::once(pos_reg).chain(ranked(&g.outputs, true).iter().map(|e| e.register)).collect();
                h.push_str("    uint xcl_vb = WavePrefixSum(xcl_emitted);\n    uint xcl_tb = WavePrefixSum(xcl_ntri);\n");
                // wave sums with every lane active (not inside the lane-0 branch)
                h.push_str("    uint xcl_tv = WaveActiveSum(xcl_emitted);\n    uint xcl_tt = WaveActiveSum(xcl_ntri);\n");
                let _ = writeln!(h, "    if (lane_id == 0u) {{ res.Store(xcl_rec * 4u, min(xcl_tv, {maxv}u)); res.Store(xcl_rec * 4u + 4u, min(xcl_tt, {maxp}u)); }}");
                let _ = writeln!(h, "    for (uint k = 0u; k < xcl_emitted && xcl_gs_base != 0xFFFFFFFFu; k++) {{\n        uint vi = xcl_vb + k;\n        if (vi >= {maxv}u) break;");
                let _ = writeln!(h, "        uint src = xcl_gs_base + k * {vb}u;\n        uint dst = xcl_rec + {MESH_HEADER}u + vi * {vd}u;");
                for (slot, r) in regs.iter().enumerate() {
                    for c in 0..4 {
                        let _ = writeln!(h, "        res.Store((dst + {}u) * 4u, xcl_lds[((src + {}u) >> 2) & 8191u]);", 4 * slot + c, 16 * r + 4 * c as u32);
                    }
                }
                h.push_str("    }\n");
                let _ = writeln!(h, "    for (uint j = 0u; j < xcl_ntri; j++) {{\n        uint t = xcl_tri[j];\n        if (xcl_tb + j >= {maxp}u) break;");
                let _ = writeln!(
                    h,
                    "        res.Store((xcl_rec + {}u + xcl_tb + j) * 4u, {});\n    }}",
                    MESH_HEADER + maxv as usize * vd,
                    gs_record_prim(maxv)
                );
                h.push_str("    }\n}\n");
                }
            }
            Mode::Pixel(ps) => {
                // conservative depth output (SV_DepthGreater/LessEqual): DXIL wants the position
                // input non-perspective centroid (or sample)
                let conservative = ps.outputs.iter().any(|e| matches!(e.system_value, 67 | 68));
                let pos_mode = if conservative { "noperspective centroid " } else { "" };
                let _ = writeln!(h, "struct XclIn {{\n    {pos_mode}float4 xcl_pos : SV_Position;");
                for (k, e) in ranked(&ps.inputs, false).iter().enumerate() {
                    // the mode of the attribute this input is read through (none: never read)
                    let attr = ps_slot_attribute(ps, k);
                    let mut m = attr.and_then(|a| self.ps_modes.get(&(a as u32))).cloned().unwrap_or_default();
                    if e.component_type != 3 {
                        m = "nointerpolation".into();
                    }
                    let _ = writeln!(h, "    {m} {}4 a{k} : {};", hlsl_type(e), e.semantic());
                }
                if ps.input_ena >> 12 & 1 == 1 {
                    h.push_str("    bool xcl_ff : SV_IsFrontFace;\n");
                }
                if ps.input_ena >> 14 & 1 == 1 {
                    h.push_str("    uint xcl_cov : SV_Coverage;\n");
                }
                h.push_str("};\nstruct XclOut {\n");
                for e in &ps.outputs {
                    match e.system_value {
                        64 => {
                            let _ = writeln!(h, "    {}4 t{} : SV_Target{};", hlsl_type(e), e.index, e.index);
                        }
                        65 => h.push_str("    float xcl_depth : SV_Depth;\n"),
                        67 => h.push_str("    float xcl_depth : SV_DepthGreaterEqual;\n"),
                        68 => h.push_str("    float xcl_depth : SV_DepthLessEqual;\n"),
                        _ => {}
                    }
                }
                if !ps.outputs.iter().any(|e| matches!(e.system_value, 64 | 65 | 67 | 68)) {
                    h.push_str("    float4 xcl_unused : SV_Target7;\n");
                }
                h.push_str("};\nXclOut main(XclIn xi)\n{\n    XclOut xo = (XclOut)0;\n    bool xcl_live = false;\n");
                h.push_str(&self.psvs_decl());
                h.push_str(if self.opt.wave64 { "    lane_id = WaveGetLaneIndex();\n" } else { "    uint xcl_hw_lane = WaveGetLaneIndex();\n    xcl_w32 = WaveGetLaneCount() > 32u;\n    xcl_half = xcl_w32 ? xcl_hw_lane >> 5 : 0u;\n    lane_id = xcl_hw_lane & 31u;\n" });
                if self.upper.is_some() {
                    h.push_str("    xcl_hw32 = WaveGetLaneCount() < 64u;\n");
                }
                load_sgprs(&mut h);
                h.push_str("    uint scc = 0u;\n    { uint2 e0 = ballot(true); exec_lo = e0.x; exec_hi = e0.y; }\n");
                let sys = |bit: u32| ps_input_vgpr(ps.input_ena, bit);
                for &v in &self.vgprs {
                    let init = if Some(v) == sys(8) {
                        "asuint(xi.xcl_pos.x)"
                    } else if Some(v) == sys(9) {
                        "asuint(xi.xcl_pos.y)"
                    } else if Some(v) == sys(10) {
                        "asuint(xi.xcl_pos.z)"
                    } else if Some(v) == sys(11) {
                        "asuint(xi.xcl_pos.w)"
                    } else if Some(v) == sys(12) {
                        "asuint(xi.xcl_ff ? 1.0f : 0.0f)"
                    } else if Some(v) == sys(14) {
                        "xi.xcl_cov"
                    } else {
                        "0u"
                    };
                    let _ = writeln!(h, "    uint v{v} = {init};");
                }
                h.push_str(body);
                if self.ps_done {
                    h.push_str("    if (!xcl_live) discard;\n");
                }
                h.push_str("    return xo;\n}\n");
            }
        }
        windowed(&h, windows, self.mem_coherence, self.outline)
    }
}

/// Vertex output struct shared by the VS mode and the mesh pass-through: SV_Position, then
/// the params in `exp param` order (non-system OSG1 elements, then clip/cull distances).
fn out_struct(h: &mut String, name: &str, outputs: &[SigElement]) {
    let _ = writeln!(h, "struct {name} {{\n    float4 pos : SV_Position;");
    for (k, e) in ranked(outputs, true).iter().enumerate() {
        let n = out_comps(e);
        let ty = if n == 1 { hlsl_type(e).to_string() } else { format!("{}{n}", hlsl_type(e)) };
        let _ = writeln!(h, "    {ty} p{k} : {};", e.semantic());
    }
    h.push_str("};\n");
}

#[cfg(test)]
thread_local! {
    /// tests: the earlier rect list corner rule (`XCL_RECOMP_NO_RECT_LONGEST`) on this thread
    pub(super) static NO_RECT_LONGEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `rect_list_gs` takes the right angle opposite the longest side (off:
/// `XCL_RECOMP_NO_RECT_LONGEST`).
fn rect_longest() -> bool {
    #[cfg(test)]
    if NO_RECT_LONGEST.get() {
        return false;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("XCL_RECOMP_NO_RECT_LONGEST").is_none())
}

/// The right angle of a rect's three corners (`rect_list_gs`) from their clip-space x and y:
/// the corner opposite the longest side by squared distance – v0 if d12 is strictly the
/// longest, v2 if d01 is, else v1 (ties) – and 3 (no corner, the one triangle) for a NaN.
pub(super) const RECT_CORNER: &str = r#"uint xcl_rect_corner(float2 q0, float2 q1, float2 q2)
{
    float2 e12 = q1 - q2, e20 = q2 - q0, e01 = q0 - q1;
    float d12 = e12.x * e12.x + e12.y * e12.y, d20 = e20.x * e20.x + e20.y * e20.y, d01 = e01.x * e01.x + e01.y * e01.y;
    if (any(isnan(float3(d12, d20, d01))))
        return 3u;
    return select(and(d12 > d20, d12 > d01), 0u, select(and(d01 > d12, d01 > d20), 2u, 1u));
}
"#;

/// Geometry shader for the console's rect lists (IASetPrimitiveTopology 17, AMD's
/// DI_PT_RECTLIST; PSO topology type 19) behind a translated VS with these outputs: the PC has
/// no such topology, the draw arrives as a triangle list and each rect's three vertices come
/// here. They are three corners of a screen-aligned rectangle (AMD PAL, `palCmdBuffer.h`:
/// "Each rect is three 2D axis-aligned rectangle vertices"), and the corner between the other
/// two is not always the same vertex: Mesa's radeonsi blits send (x1,y1), (x1,y2), (x2,y1) – v0
/// – and xf86-video-ati's r600 EXA (x1,y1), (x1,y2), (x2,y2) – v1. The corner is the right
/// angle, opposite the longest side (`RECT_CORNER`); the fourth vertex is the opposite corner,
/// a + b - corner, with every float output taken the same way (both drivers' texture
/// coordinates rely on the implied corner continuing them linearly). Every rect is completed,
/// as the console does (Marvisak/VIctory 8ff7913, `emit/rect.rs`: the same rule, behaviour
/// only): a corner off by an ulp, or three w that differ, no longer leave half the rect
/// undrawn. The sum is taken in clip space, where a rectangle of the scene stays a
/// parallelogram whatever its w; with one w it is the screen's rectangle too and every
/// interpolation mode agrees, with w that differ the perspective-correct outputs agree and
/// `noperspective` ones are continued in clip space, not on the screen. Only a NaN in the
/// corners' x and y keeps the one triangle. `XCL_RECOMP_NO_RECT_LONGEST`: the earlier rule – a
/// corner sharing x with one vertex and y with the other by exact equality, one positive w,
/// else the one triangle.
///
/// Flat values are the rect's first vertex's: both triangles start with v[0], which is where
/// the PC takes a flat input from (an integer input, or what the translation declares
/// `nointerpolation` for `v_interp_mov_f32`), and the fourth vertex's integer outputs are
/// v[0]'s. On the console the first vertex is the provoking one of every primitive under
/// D3D's setting – AMD's register references (R6xx, SI, CIK), PA_SU_SC_MODE_CNTL
/// .PROVOKING_VTX_LAST: "Defines which vertex of a primitive is used for attribute components
/// when flat shading is enabled", "0 = First Vtx (D3D)"; the Evergreen / Cayman programming
/// guide, 5.2: a flat attribute is the provoking vertex's value with gradients of 0. Neither
/// says so of a rect in particular, and it is not measured on one.
pub fn rect_list_gs(outputs: &[SigElement]) -> String {
    let mut h = String::new();
    h.push_str("// generated by XCL: a console rect list's rectangles (three corners, the fourth implied)\n");
    out_struct(&mut h, "XclOut", outputs);
    if rect_longest() {
        h.push_str(RECT_CORNER);
        h.push_str("[maxvertexcount(6)]\nvoid main(triangle XclOut v[3], inout TriangleStream<XclOut> s)\n{\n");
        h.push_str("    uint c = xcl_rect_corner(v[0].pos.xy, v[1].pos.xy, v[2].pos.xy);\n");
    } else {
        h.push_str("[maxvertexcount(6)]\nvoid main(triangle XclOut v[3], inout TriangleStream<XclOut> s)\n{\n");
        // the corner c: x shared with a and y with b, or the other way round (a = c + 1, b = c + 2);
        // one w: clip-space x and y compare as the screen's do
        h.push_str("    uint c = 3u;\n");
        h.push_str("    if (v[0].pos.w > 0.0 && v[1].pos.w == v[0].pos.w && v[2].pos.w == v[0].pos.w) {\n");
        h.push_str("        float2 q[3] = { v[0].pos.xy, v[1].pos.xy, v[2].pos.xy };\n");
        h.push_str("        [unroll] for (uint i = 0u; i < 3u; i++) {\n");
        h.push_str("            float2 p = q[i], a = q[(i + 1u) % 3u], b = q[(i + 2u) % 3u];\n");
        h.push_str("            bool corner = (p.x == a.x && p.y == b.y) || (p.x == b.x && p.y == a.y);\n");
        h.push_str("            bool degenerate = all(p == a) || all(p == b) || all(a == b);\n");
        h.push_str("            if (c == 3u && corner && !degenerate)\n                c = i;\n        }\n    }\n");
    }
    h.push_str("    if (c == 3u) {\n        s.Append(v[0]);\n        s.Append(v[1]);\n        s.Append(v[2]);\n        return;\n    }\n");
    h.push_str("    XclOut k = v[c], a = v[(c + 1u) % 3u], b = v[(c + 2u) % 3u];\n    XclOut d = v[0];\n");
    h.push_str("    d.pos = a.pos + b.pos - k.pos;\n");
    for (k, e) in ranked(outputs, true).iter().enumerate() {
        if hlsl_type(e) == "float" {
            let _ = writeln!(h, "    d.p{k} = a.p{k} + b.p{k} - k.p{k};");
        }
    }
    // (corner, a, b) is v0 v1 v2 in its order or rotated; (corner, a, d), (corner, d, b) and
    // (a, d, b) wind as it does. Of those, the two halves that both hold v0, v0 first:
    // v0 v1 d, v0 d v2 (corner v0) – v0 v1 v2, v0 v2 d (v1) – v0 v1 v2, v0 d v1 (v2)
    h.push_str("    s.Append(v[0]);\n    s.Append(v[1]);\n");
    h.push_str("    if (c == 0u)\n        s.Append(d);\n    else\n        s.Append(v[2]);\n");
    h.push_str("    s.RestartStrip();\n    s.Append(v[0]);\n");
    h.push_str("    if (c == 1u) {\n        s.Append(v[2]);\n        s.Append(d);\n    } else {\n        s.Append(d);\n");
    h.push_str("        if (c == 0u)\n            s.Append(v[2]);\n        else\n            s.Append(v[1]);\n    }\n}\n");
    h
}

/// A mesh program's export of dword `at` of its thread's vertex (pos0, then the params): into
/// the group's record (first pass) or the thread's own vertex (`Options::mesh_native`).
fn mesh_vertex_store(native: bool, at: usize, v: &str) -> String {
    if native {
        format!("xcl_ov{}[{}] = {v};", at / 4, at % 4)
    } else {
        format!("res.Store((xcl_vtx + {at}u) * 4u, {v});")
    }
}

/// The vertex of a host mesh shader made from a console mesh program (`Options::mesh_native`):
/// the declaration of `XclVert` – the same struct `mesh_passthrough_for` declares for these
/// pixel shader inputs, so the pipeline links the same way – and the statements that fill
/// `XclVert o` from the thread's exports (`xcl_ov0` = pos0, `xcl_ov<slot + 1>` = the params).
fn native_mesh_vertex(ms: &MsInterface, ps_inputs: Option<&[SigElement]>) -> (String, String) {
    let slots = ranked(&ms.outputs, true);
    let elems: Vec<(String, &SigElement, Option<usize>)> = match ps_inputs {
        None => slots.iter().enumerate().map(|(k, e)| (e.semantic(), *e, Some(k))).collect(),
        Some(ins) => {
            let mut v: Vec<(String, &SigElement, Option<usize>)> = ranked(ins, false)
                .into_iter()
                .map(|e| {
                    let k = slots.iter().position(|o| o.system_value == 0 && o.name.eq_ignore_ascii_case(&e.name) && o.index == e.index);
                    (e.semantic(), e, k)
                })
                .collect();
            v.extend(slots.iter().enumerate().filter(|(_, o)| matches!(o.system_value, 2 | 3)).map(|(k, o)| (o.semantic(), *o, Some(k))));
            v
        }
    };
    let mut decl = String::from("struct XclVert {\n    float4 pos : SV_Position;\n");
    let mut fill = String::from("        XclVert o;\n        o.pos = asfloat(xcl_ov0);\n");
    for (k, (sem, e, slot)) in elems.iter().enumerate() {
        let n = if ps_inputs.is_some() && !matches!(e.system_value, 2 | 3) { 4 } else { out_comps(e) };
        let ty = if n == 1 { hlsl_type(e).to_string() } else { format!("{}{n}", hlsl_type(e)) };
        let _ = writeln!(decl, "    {ty} p{k} : {sem};");
        let sw = ["x", "y", "z", "w"][..n].concat();
        let raw = match slot {
            Some(s) => format!("xcl_ov{}.{sw}", s + 1),
            None => format!("uint4(0u, 0u, 0u, 0u).{sw}"),
        };
        let v = match e.component_type {
            1 => raw,
            2 => format!("asint({raw})"),
            _ => format!("asfloat({raw})"),
        };
        let _ = writeln!(fill, "        o.p{k} = {v};");
    }
    decl.push_str("};\n");
    (decl, fill)
}

/// Second pass of the mesh mode: a mesh shader that turns the records written by the
/// translated program (one per group, see `MsInterface::record_dwords`) into vertices and
/// triangles. Null primitives (bit 31) and out-of-range indices are culled.
pub fn mesh_passthrough(ms: &MsInterface) -> String {
    mesh_passthrough_for(ms, None)
}

/// `mesh_passthrough` whose vertices carry exactly what a pixel shader with `ps_inputs`
/// (its input signature) reads, declared as the translated PS declares them – same
/// elements, order and types, so both signatures pack alike and link. Each comes from the
/// record slot of the program's output with that semantic; outputs the PS does not read are
/// dropped (the 32 KB mesh output limit) and inputs the program does not write read 0 (on
/// the console the driver links attributes by index and tolerates both). Clip / cull
/// distances stay.
pub fn mesh_passthrough_for(ms: &MsInterface, ps_inputs: Option<&[SigElement]>) -> String {
    let mut h = String::new();
    h.push_str("// generated by XCL: mesh pass-through for a translated NGG program\n");
    h.push_str("RWByteAddressBuffer io : register(u0);\nRWByteAddressBuffer res : register(u1);\n");
    let slots = ranked(&ms.outputs, true);
    // (declaration, record slot or None = 0)
    let elems: Vec<(String, &SigElement, Option<usize>)> = match ps_inputs {
        None => slots.iter().enumerate().map(|(k, e)| (e.semantic(), *e, Some(k))).collect(),
        Some(ins) => {
            let mut v: Vec<(String, &SigElement, Option<usize>)> = ranked(ins, false)
                .into_iter()
                .map(|e| {
                    let k = slots.iter().position(|o| o.system_value == 0 && o.name.eq_ignore_ascii_case(&e.name) && o.index == e.index);
                    (e.semantic(), e, k)
                })
                .collect();
            v.extend(slots.iter().enumerate().filter(|(_, o)| matches!(o.system_value, 2 | 3)).map(|(k, o)| (o.semantic(), *o, Some(k))));
            v
        }
    };
    let _ = writeln!(h, "struct XclVert {{\n    float4 pos : SV_Position;");
    for (k, (sem, e, _)) in elems.iter().enumerate() {
        let n = if ps_inputs.is_some() && !matches!(e.system_value, 2 | 3) { 4 } else { out_comps(e) };
        let ty = if n == 1 { hlsl_type(e).to_string() } else { format!("{}{n}", hlsl_type(e)) };
        let _ = writeln!(h, "    {ty} p{k} : {sem};");
    }
    h.push_str("};\n");
    let (mv, mp, vd, rec) = (ms.max_vertices, ms.max_primitives, ms.vert_dwords(), ms.record_dwords());
    let t = ms.threads.clamp(1, 128);
    // one vertex from record dword address `b` into `o`
    let mut fill = String::from("        XclVert o;\n        o.pos = asfloat(res.Load4(b));\n");
    for (k, (_, e, slot)) in elems.iter().enumerate() {
        let n = if ps_inputs.is_some() && !matches!(e.system_value, 2 | 3) { 4 } else { out_comps(e) };
        let sw = ["x", "y", "z", "w"][..n].concat();
        let raw = match slot {
            Some(s) => format!("res.Load4(b + {}u).{sw}", 16 * (s + 1)),
            None => format!("uint4(0u, 0u, 0u, 0u).{sw}"),
        };
        let v = match e.component_type {
            1 => raw,
            2 => format!("asint({raw})"),
            _ => format!("asfloat({raw})"),
        };
        let _ = writeln!(fill, "        o.p{k} = {v};");
    }
    let tri_base = MESH_HEADER + mv as usize * vd;
    let Some((split, ppg)) = passthrough_batches(ms, elems.len()) else {
        let _ = writeln!(
            h,
            "[outputtopology(\"triangle\")]\n[numthreads({t}, 1, 1)]\nvoid main(uint gi : SV_GroupIndex, uint3 gid : SV_GroupID, out vertices XclVert verts[{mv}], out indices uint3 tris[{mp}])\n{{"
        );
        let _ = writeln!(h, "    uint rec = gid.x * {rec}u;");
        let _ = writeln!(h, "    uint nv = min(res.Load(rec * 4u), {mv}u);\n    uint np = min(res.Load(rec * 4u + 4u), {mp}u);");
        h.push_str("    SetMeshOutputCounts(nv, np);\n");
        let _ = writeln!(h, "    for (uint i = gi; i < nv; i += {t}u) {{");
        let _ = writeln!(h, "        uint b = (rec + {MESH_HEADER}u + i * {vd}u) * 4u;");
        h.push_str(&fill);
        h.push_str("        verts[i] = o;\n    }\n");
        let _ = writeln!(h, "    for (uint j = gi; j < np; j += {t}u) {{");
        let _ = writeln!(h, "        uint p = res.Load((rec + {tri_base}u + j) * 4u);");
        let _ = writeln!(h, "        uint3 x = {};", prim_indices("p"));
        h.push_str("        bool bad = or((p >> 31) != 0u, any(x >= nv));\n");
        h.push_str("        tris[j] = select(bad, uint3(0u, 0u, 0u), x);\n    }\n}\n");
        return h;
    };
    // over the mesh output limit: `split` mesh groups per record, each a run of its
    // triangles with their own copies of the three vertices
    let _ = writeln!(
        h,
        "[outputtopology(\"triangle\")]\n[numthreads({t}, 1, 1)]\nvoid main(uint gi : SV_GroupIndex, uint3 gid : SV_GroupID, out vertices XclVert verts[{}], out indices uint3 tris[{ppg}])\n{{",
        3 * ppg
    );
    let _ = writeln!(h, "    uint rec = (gid.x / {split}u) * {rec}u;\n    uint first = (gid.x % {split}u) * {ppg}u;");
    let _ = writeln!(h, "    uint nv = min(res.Load(rec * 4u), {mv}u);\n    uint np = min(res.Load(rec * 4u + 4u), {mp}u);");
    let _ = writeln!(h, "    uint n = select(np > first, min(np - first, {ppg}u), 0u);");
    h.push_str("    SetMeshOutputCounts(3u * n, n);\n");
    let _ = writeln!(h, "    for (uint j = gi; j < n; j += {t}u) {{");
    let _ = writeln!(h, "        uint p = res.Load((rec + {tri_base}u + first + j) * 4u);");
    let _ = writeln!(h, "        uint3 x = {};", prim_indices("p"));
    h.push_str("        bool bad = or((p >> 31) != 0u, any(x >= nv));\n");
    h.push_str("        [unroll] for (uint c = 0u; c < 3u; c++) {\n");
    let _ = writeln!(h, "        uint b = (rec + {MESH_HEADER}u + select(bad, 0u, x[c]) * {vd}u) * 4u;");
    h.push_str(&fill);
    h.push_str("        verts[3u * j + c] = o;\n        }\n");
    h.push_str("        tris[j] = select(bad, uint3(0u, 0u, 0u), uint3(3u * j, 3u * j + 1u, 3u * j + 2u));\n    }\n}\n");
    h
}

/// D3D12's limit on what one mesh shader group outputs (vertex + primitive attributes).
const MESH_OUTPUT_BYTES: u32 = 32768;

/// Mesh groups the pass-through spends on one record: 1 when the record's vertices fit the
/// mesh output limit as they are, else the triangles are split into runs whose own vertex
/// copies (3 per triangle) fit. `elements`: output elements besides SV_Position.
pub fn passthrough_split(ms: &MsInterface, elements: usize) -> u32 {
    passthrough_batches(ms, elements).map_or(1, |(groups, _)| groups)
}

fn passthrough_batches(ms: &MsInterface, elements: usize) -> Option<(u32, u32)> {
    let vbytes = 16 * (1 + elements as u32);
    let vertex_cap = (MESH_OUTPUT_BYTES / vbytes).min(256) / 32 * 32;
    if ms.max_vertices <= vertex_cap {
        return None;
    }
    let primitives = ms.max_primitives.max(1);
    let groups = primitives.div_ceil((vertex_cap / 3).max(1));
    Some((groups, primitives.div_ceil(groups)))
}

/// Output elements (besides SV_Position) of `mesh_passthrough_for` for these inputs.
pub fn passthrough_elements(ms: &MsInterface, ps_inputs: Option<&[SigElement]>) -> usize {
    let slots = ranked(&ms.outputs, true);
    match ps_inputs {
        None => slots.len(),
        Some(ins) => ranked(ins, false).len() + slots.iter().filter(|o| matches!(o.system_value, 2 | 3)).count(),
    }
}

fn hlsl_type(e: &SigElement) -> &'static str {
    match e.component_type {
        1 => "uint",
        2 => "int",
        _ => "float",
    }
}

/// Components of an output element: clip/cull distances by their mask, the rest as 4-vectors.
fn out_comps(e: &SigElement) -> usize {
    if matches!(e.system_value, 2 | 3) {
        (8 - e.mask.leading_zeros()) as usize
    } else {
        4
    }
}

/// Interpolation modifier of every PS attribute from the I/J pair its v_interp uses.
pub fn ps_attr_modes(insts: &[Decoded], ena: u32) -> BTreeMap<u32, String> {
    let mut out = BTreeMap::new();
    for d in insts {
        let name = d.inst.name.to_ascii_lowercase();
        if !name.starts_with("v_interp_") {
            continue;
        }
        let (_, ij, attr, _) = Em::interp_fields(d);
        let mode = if name == "v_interp_mov_f32" {
            "nointerpolation"
        } else {
            let pair = [(0u32, "sample"), (1, ""), (2, "centroid"), (4, "noperspective sample"), (5, "noperspective"), (6, "noperspective centroid")]
                .into_iter()
                .find(|&(bit, _)| ps_input_vgpr(ena, bit).is_some_and(|b| ij == b || ij == b + 1));
            match pair {
                Some((_, m)) => m,
                None => continue,
            }
        };
        out.entry(attr as u32).or_insert_with(|| mode.to_string());
    }
    out
}

/// `lt` → ("<", signed) for s_cmp_* / s_cmpk_* suffixes like "eq_i32".
fn cmp_op(rest: &str) -> Option<(&'static str, bool)> {
    let (op, ty) = rest.rsplit_once('_')?;
    let signed = ty == "i32";
    Some((
        match op {
            "eq" => "==",
            "lg" => "!=",
            "gt" => ">",
            "ge" => ">=",
            "lt" => "<",
            "le" => "<=",
            _ => return None,
        },
        signed,
    ))
}

/// Where a 32-bit atomic works: a byte address in `mem`, or an lvalue (LDS slot, texel).
enum At {
    Mem(String),
    Ref(String),
    FloatRef(String),
}

fn atomic_retry(ty: &str, load: &str, cx: &str, new: &str, old: &str, t: &str) -> String {
    format!(
        "{ty} {t}_c = {load}; [allow_uav_condition] for (uint {t}_i = 0u; {t}_i < 1024u; {t}_i++) {{ {ty} {t}_n = {new}; {ty} {t}_p = 0; {cx} if ({t}_p == {t}_c) break; {t}_c = {t}_p; if ({t}_i == 1023u) xcl_trip(3u); }} {old} = {t}_c;"
    )
}

/// A 32-bit atomic read-modify-write: HLSL statements leaving the old value in `old` (a
/// declared uint). `v` = data, `v2` = second operand (cmpswap: the compare value; DS mskor:
/// the or value). Operations without an HLSL intrinsic run as a bounded compare-exchange
/// loop. Operation names as in buffer / flat / image (`umin`) and DS (`min_u32`).
fn rmw32(op: &str, at: &At, v: &str, v2: &str, old: &str, t: &str) -> Option<String> {
    let direct = |f: &str, val: &str| match at {
        At::Mem(a) => format!("mem.{f}({a}, {val}, {old});"),
        At::Ref(r) => format!("{f}({r}, {val}, {old});"),
        At::FloatRef(_) => unreachable!("integer atomic on a float view"),
    };
    let cas = |new: String| {
        let (load, cx) = match at {
            At::Mem(a) => (format!("mem.Load({a})"), format!("mem.InterlockedCompareExchange({a}, {t}_c, {t}_n, {t}_p);")),
            At::Ref(r) => (r.clone(), format!("InterlockedCompareExchange({r}, {t}_c, {t}_n, {t}_p);")),
            At::FloatRef(r) => (format!("asuint({r})"), format!("float {t}_fp; InterlockedCompareExchangeFloatBitwise({r}, asfloat({t}_c), asfloat({t}_n), {t}_fp); {t}_p = asuint({t}_fp);")),
        };
        atomic_retry("uint", &load, &cx, &new, old, t)
    };
    let c = format!("{t}_c");
    let signed = |f: &str, pick: &str| match at {
        At::Mem(a) => format!("int {t}_s = 0; mem.{f}({a}, (int){v}, {t}_s); {old} = (uint){t}_s;"),
        At::Ref(_) => cas(format!("(uint){pick}((int){c}, (int){v})")),
        At::FloatRef(_) => unreachable!("signed atomic on a float view"),
    };
    Some(match op {
        "add" | "add_u32" => direct("InterlockedAdd", v),
        "sub" | "sub_u32" => direct("InterlockedAdd", &format!("(0u - {v})")),
        "and" | "and_b32" => direct("InterlockedAnd", v),
        "or" | "or_b32" => direct("InterlockedOr", v),
        "xor" | "xor_b32" => direct("InterlockedXor", v),
        "swap" | "wrxchg_b32" => direct("InterlockedExchange", v),
        "umin" | "min_u32" => direct("InterlockedMin", v),
        "umax" | "max_u32" => direct("InterlockedMax", v),
        "cmpswap" | "cmpst_b32" => match at {
            At::Mem(a) => format!("mem.InterlockedCompareExchange({a}, {v2}, {v}, {old});"),
            At::Ref(r) => format!("InterlockedCompareExchange({r}, {v2}, {v}, {old});"),
            At::FloatRef(_) => unreachable!("integer compare-swap on a float view"),
        },
        "fcmpswap" | "cmpst_f32" => cas(format!("(xcl_atomic_order({c}, {v2}) == 0 ? {v} : {c})")),
        "smin" | "min_i32" => signed("InterlockedMin", "min"),
        "smax" | "max_i32" => signed("InterlockedMax", "max"),
        "fmin" | "fmax" | "min_f32" | "max_f32" => {
            let order = if op == "fmin" || op == "min_f32" { -1 } else { 1 };
            cas(format!("(xcl_atomic_order({v}, {c}) == {order} ? {v} : {c})"))
        }
        "rsub" | "rsub_u32" => cas(format!("{v} - {c}")),
        "inc" | "inc_u32" => cas(format!("select({c} >= {v}, 0u, {c} + 1u)")),
        "dec" | "dec_u32" => cas(format!("select(or({c} == 0u, {c} > {v}), {v}, {c} - 1u)")),
        "csub" => cas(format!("select({c} >= {v}, {c} - {v}, 0u)")),
        "add_f32" => cas(format!("asuint(asfloat({c}) + asfloat({v}))")),
        "mskor_b32" => cas(format!("({c} & ~{v}) | {v2}")),
        _ => return None,
    })
}

/// A 64-bit atomic at byte address `a` of the flat memory (SM 6.6 InterlockedXxx64);
/// `v`, `cmp`, `old` are uint64_t variables.
fn rmw64(op: &str, a: &str, v: &str, cmp: &str, old: &str, t: &str) -> Option<String> {
    if matches!(op, "inc" | "dec" | "fmin" | "fmax" | "fcmpswap") {
        let c = format!("{t}_c");
        let new = match op {
            "inc" => format!("({c} >= {v}) ? (uint64_t)0 : {c} + (uint64_t)1"),
            "dec" => format!("({c} == (uint64_t)0 || {c} > {v}) ? {v} : {c} - (uint64_t)1"),
            "fmin" => format!("xcl_atomic_order({v}, {c}) == -1 ? {v} : {c}"),
            "fmax" => format!("xcl_atomic_order({v}, {c}) == 1 ? {v} : {c}"),
            _ => format!("xcl_atomic_order({c}, {cmp}) == 0 ? {v} : {c}"),
        };
        let load = format!("(uint64_t){t}_l.x | ((uint64_t){t}_l.y << 32)");
        let cx = format!("mem.InterlockedCompareExchange64({a}, {t}_c, {t}_n, {t}_p);");
        return Some(format!("uint2 {t}_l = mem.Load2({a}); {}", atomic_retry("uint64_t", &load, &cx, &new, old, t)));
    }
    let f = match op {
        "add" | "sub" => "InterlockedAdd64",
        "and" => "InterlockedAnd64",
        "or" => "InterlockedOr64",
        "xor" => "InterlockedXor64",
        "swap" => "InterlockedExchange64",
        "umin" => "InterlockedMin64",
        "umax" => "InterlockedMax64",
        "smin" | "smax" => {
            let f = if op == "smin" { "InterlockedMin64" } else { "InterlockedMax64" };
            return Some(format!("int64_t {t}_s = 0; mem.{f}({a}, (int64_t){v}, {t}_s); {old} = (uint64_t){t}_s;"));
        }
        "cmpswap" => return Some(format!("mem.InterlockedCompareExchange64({a}, {cmp}, {v}, {old});")),
        _ => return None,
    };
    let val = if op == "sub" { format!("((uint64_t)0 - {v})") } else { v.to_string() };
    Some(format!("mem.{f}({a}, {val}, {old});"))
}

/// Placeholder where the memory window accessors go (after the `xcl_mem_views` declaration).
const MEM_ACCESSORS_HERE: &str = "//XCL_MEM_ACCESSORS\n";

/// Every `mem.Method(` of the program (and of the preludes) becomes an accessor
/// `xcl_mMethod(` on the memory window `xcl_w` selects, and every `memv.Method(` one
/// `xcl_vMethod(` on the per-lane window `xcl_wv`; their definitions replace the placeholder.
fn windowed(h: &str, windows: u32, coherence: MemCoherence, outline: bool) -> String {
    let mut out = String::with_capacity(h.len() + 8192);
    let mut rest = h;
    while let Some(i) = rest.find("mem") {
        let before_ok = rest[..i].chars().next_back().is_none_or(|c| !(c.is_ascii_alphanumeric() || c == '_'));
        let (prefix, skip) = match &rest[i..] {
            r if r.starts_with("memv.") => ("xcl_v", 5),
            r if r.starts_with("memc.") => ("xcl_m_cached", 5),
            r if r.starts_with("mem.") => ("xcl_m", 4),
            _ => ("", 3),
        };
        let tail = &rest[i + skip..];
        let name_len = tail.find(|c: char| !c.is_ascii_alphanumeric()).unwrap_or(tail.len());
        if before_ok && !prefix.is_empty() && tail[name_len..].starts_with('(') {
            out.push_str(&rest[..i]);
            out.push_str(prefix);
            out.push_str(&tail[..name_len]);
            rest = &tail[name_len..];
        } else {
            out.push_str(&rest[..i + skip]);
            rest = tail;
        }
    }
    out.push_str(rest);
    let groups = out.contains("xcl_group_pages(");
    let accessors = mem_accessors(windows, coherence, groups, out.contains("Fold("));
    let accessors = match (outline, outline_statics()) {
        (false, _) => accessors,
        (true, false) => outlined(&accessors, &outlined_accessor),
        (true, true) => format!("{OUTLINE_RESULT_STATICS}{}", outlined(&accessors, &outlined_accessor)),
    };
    out.replacen(MEM_ACCESSORS_HERE, &accessors, 1)
}

/// The accessor functions: one per `mem` method (and overload) the translator emits, each on
/// the raw view of its window in the descriptor heap (`IO_MEM_VIEWS`: window k at
/// `xcl_mem_views + k`, a 4 GB view each) – one memory access per access, where root
/// descriptors (not indexable) took a switch over the windows that cost the driver four times
/// the code. The multi-window path resolves explicit mappings before the default UMA view.
/// Misses use `MEM_NULL_VIEW`.
/// `xcl_m` accessors index with the wave's window (`xcl_w`, from scalar registers: a uniform
/// index), `xcl_v` ones with a lane's (`xcl_wv`, `NonUniformResourceIndex`).
#[cfg(test)]
pub(super) fn plain_mem_accessors(windows: u32, groups: bool) -> String {
    mem_accessors_in(windows, groups, false, 0)
}

/// (tests) The accessors in one form (`compact`: `compact_access`; else the earlier text, which
/// `plain_mem_accessors` and the tests of that text keep reading) and one coherence: 0 plain
/// views, 1 coherent ones, 2 coherent with the cached loads (`MemCoherence::CachedBefore`),
/// 3 coherent with the plain copies (`MemCoherence::PlainBefore`); and 4 more than one of
/// these: with the folded loads of a group as well (`group_fold`).
#[cfg(test)]
pub(super) fn mem_accessors_in(windows: u32, groups: bool, compact: bool, coherence: u8) -> String {
    let was = NO_COMPACT_ACCESS.replace(!compact);
    let fold = coherence >= 4;
    let coherence = match coherence & 3 {
        0 => MemCoherence::Plain,
        1 => MemCoherence::Coherent,
        2 => MemCoherence::CachedBefore(0),
        _ => MemCoherence::PlainBefore(0),
    };
    let s = mem_accessors(windows, coherence, groups, fold);
    NO_COMPACT_ACCESS.set(was);
    s
}

/// `fold`: with the folded loads of a group (`group_fold`), which a program that has such
/// loads asks for.
fn mem_accessors(windows: u32, coherence: MemCoherence, groups: bool, fold: bool) -> String {
    let mut sigs: Vec<(&str, String, &str, &str)> = vec![
        ("uint", "Load".into(), "uint a", "a"),
        ("uint2", "Load2".into(), "uint a", "a"),
        ("uint3", "Load3".into(), "uint a", "a"),
        ("uint4", "Load4".into(), "uint a", "a"),
        ("void", "Store".into(), "uint a, uint v", "a, v"),
        ("void", "Store2".into(), "uint a, uint2 v", "a, v"),
        ("void", "Store3".into(), "uint a, uint3 v", "a, v"),
        ("void", "Store4".into(), "uint a, uint4 v", "a, v"),
        ("void", "InterlockedCompareExchange".into(), "uint a, uint c, uint v, out uint o", "a, c, v, o"),
        ("void", "InterlockedCompareExchange64".into(), "uint a, uint64_t c, uint64_t v, out uint64_t o", "a, c, v, o"),
    ];
    for op in ["Add", "And", "Or", "Xor", "Exchange", "Min", "Max"] {
        sigs.push(("void", format!("Interlocked{op}"), "uint a, uint v, out uint o", "a, v, o"));
        if op != "Exchange" {
            sigs.push(("void", format!("Interlocked{op}"), "uint a, uint v", "a, v"));
        }
        sigs.push(("void", format!("Interlocked{op}64"), "uint a, uint64_t v, out uint64_t o", "a, v, o"));
        if op == "Min" || op == "Max" {
            sigs.push(("void", format!("Interlocked{op}"), "uint a, int v, out int o", "a, v, o"));
            sigs.push(("void", format!("Interlocked{op}64"), "uint a, int64_t v, out int64_t o", "a, v, o"));
        }
    }
    let families: &[(&str, &str)] = if windows > 1 {
        &[("xcl_m", "xcl_mem_views + xcl_w"), ("xcl_v", "NonUniformResourceIndex(xcl_mem_views + xcl_wv)")]
    } else {
        &[("xcl_m", "xcl_mem_views")]
    };
    let mut s = String::new();
    let shrink = groups && accessor_shrink();
    let coherent = if matches!(coherence, MemCoherence::Plain) { "" } else { "globallycoherent " };
    let compact = windows > 1 && compact_access();
    if windows > 1 {
        let _ = writeln!(s, "static const uint xcl_windows = {windows}u;");
        if compact {
            s.push_str(&compact_physical_access());
        } else {
            s.push_str(super::GPU_PAGE_DIRECTORY_HLSL);
            s.push_str(PHYSICAL_ACCESS);
        }
        if groups {
            let pages = PAGE_GROUPS.replace("XCL_NULL_VIEW", &super::MEM_NULL_VIEW.to_string());
            s.push_str(&if shrink { pages.replacen(GROUP_PAGES_TWICE, GROUP_PAGES_LOOP, 1) } else { pages });
        }
    }
    if compact {
        compact_accessors(&mut s, &sigs, families, coherence, groups, fold);
    }
    for &(prefix, view) in families.iter().filter(|_| !compact) {
        let w = if prefix == "xcl_m" { "xcl_w" } else { "xcl_wv" };
        for cached in [false, true] {
            if cached && (prefix != "xcl_m" || !matches!(coherence, MemCoherence::CachedBefore(_) | MemCoherence::PlainBefore(_))) {
                continue;
            }
            let prefix = if cached { "xcl_m_cached" } else { prefix };
            let qual = if cached { "" } else { coherent };
            let get = format!("{qual}RWByteAddressBuffer xcl_mb = ResourceDescriptorHeap[{view}];");
            for (ret, name, params, args) in &sigs {
                if cached && !matches!(name.as_str(), "Load" | "Load2" | "Load4") {
                    continue;
                }
                let ret_kw = if *ret == "void" { "" } else { "return " };
                let _ = write!(s, "{ret} {prefix}{name}({params}) {{ {get} ");
                if windows > 1 {
                    let n = name.strip_prefix("Load").or_else(|| name.strip_prefix("Store")).and_then(|x| x.parse::<u32>().ok()).unwrap_or(1);
                    let bytes = if name.ends_with("64") { 8 } else { n * 4 };
                    let _ = write!(s, "uint64_t va = xcl_operand_va(a); if (and(xcl_page_table == 0u, xcl_direct(va, {w}, {bytes}u))) {{ {ret_kw}xcl_mb.{name}({args}); ");
                    if *ret == "void" { s.push_str("return; "); }
                    s.push_str("} ");
                    s.push_str("uint2 p = xcl_resolve_va(va); ");
                    s.push_str(&atomic_null_view_guard(name, params));
                    if n > 1 {
                        let _ = write!(s, "if ((a & 65535u) > {}u) {{ uint2 q = xcl_resolve_va(xcl_operand_va((a | 65535u) + 2u)); ", 65536 - bytes);
                        for k in 0..n {
                            let o = 4 * k;
                            let _ = write!(
                                s,
                                "uint a{k} = a + {o}u; bool f{k} = and(xcl_page_table == 0u, xcl_direct(xcl_operand_va(a{k}), {w}, 4u)); bool h{k} = (a{k} >> 16) == (a >> 16); \
                                 {qual}RWByteAddressBuffer b{k} = ResourceDescriptorHeap[NonUniformResourceIndex(select(f{k}, xcl_mem_views + {w}, select(h{k}, p.x, q.x)))]; \
                                 uint o{k} = select(f{k}, a{k}, select(h{k}, select(p.y == 0u, 0u, p.y + {o}u), select(q.y == 0u, 0u, q.y + ((a{k} & 65535u) - 1u)))); "
                            );
                        }
                        if name.starts_with("Load") {
                            let words = (0..n).map(|k| format!("b{k}.Load(o{k})")).collect::<Vec<_>>().join(", ");
                            let _ = write!(s, "return {ret}({words}); ");
                        } else {
                            for k in 0..n {
                                let _ = write!(s, "b{k}.Store(o{k}, v[{k}]); ");
                            }
                            s.push_str("return; ");
                        }
                        s.push_str("} ");
                    }
                    let _ = writeln!(s, "{qual}RWByteAddressBuffer b = ResourceDescriptorHeap[NonUniformResourceIndex(p.x)]; {ret_kw}b.{name}(p.y{}); }}", &args[1..]);
                } else {
                    let _ = writeln!(s, "{ret_kw}xcl_mb.{name}({args}); }}");
                }
            }
        }
        if !groups {
            continue;
        }
        let get = format!("{coherent}RWByteAddressBuffer xcl_mb = ResourceDescriptorHeap[{view}];");
        for (n, ret) in [(1u32, "uint"), (2, "uint2"), (3, "uint3"), (4, "uint4")] {
            let name = if n == 1 { "Load".to_string() } else { format!("Load{n}") };
            let bytes = 4 * n;
            let _ = write!(s, "{ret} {prefix}{name}G(uint a, uint64_t g, uint4 r) {{ {get} uint64_t va = xcl_operand_va(a); if (and(xcl_page_table == 0u, xcl_direct(va, {w}, {bytes}u))) {{ return xcl_mb.{name}(a); }} ");
            if n > 1 {
                let _ = write!(s, "if ((a & 65535u) > {}u) {{ ", 65536 - bytes);
                for k in 0..n {
                    let _ = write!(
                        s,
                        "uint a{k} = a + {}u; bool f{k} = and(xcl_page_table == 0u, xcl_direct(xcl_operand_va(a{k}), {w}, 4u)); uint2 p{k} = xcl_group_at(xcl_operand_va(a{k}), g, r); \
                         {coherent}RWByteAddressBuffer b{k} = ResourceDescriptorHeap[NonUniformResourceIndex(select(f{k}, xcl_mem_views + {w}, p{k}.x))]; uint o{k} = select(f{k}, a{k}, p{k}.y); ",
                        4 * k
                    );
                }
                let words = (0..n).map(|k| format!("b{k}.Load(o{k})")).collect::<Vec<_>>().join(", ");
                let _ = write!(s, "return {ret}({words}); }} ");
            }
            let _ = writeln!(s, "uint2 p = xcl_group_at(va, g, r); {coherent}RWByteAddressBuffer b = ResourceDescriptorHeap[NonUniformResourceIndex(p.x)]; return b.{name}(p.y); }}");
        }
    }
    let view = families[0].1;
    if !compact {
        let _ = writeln!(s, "uint4 xcl_loadx4(uint4 a) {{ {coherent}RWByteAddressBuffer b = ResourceDescriptorHeap[{view}];");
        if windows > 1 {
            s.push_str("if (all((a >> 16) == (a.x >> 16))) { uint64_t va = xcl_operand_va(a.x); if (or(xcl_page_table != 0u, !xcl_direct(va, xcl_w, 4u))) { uint2 p = xcl_resolve_va(va); ");
            let _ = writeln!(s, "{coherent}RWByteAddressBuffer x = ResourceDescriptorHeap[NonUniformResourceIndex(p.x)]; a = (p.y & 0xffff0000u) | (a & 65535u); return uint4(x.Load(a.x), x.Load(a.y), x.Load(a.z), x.Load(a.w)); }} }} else {{ return uint4(xcl_mLoad(a.x), xcl_mLoad(a.y), xcl_mLoad(a.z), xcl_mLoad(a.w)); }}");
        }
        s.push_str("return uint4(b.Load(a.x), b.Load(a.y), b.Load(a.z), b.Load(a.w)); }\n");
        if windows > 1 && groups {
            let _ = write!(s, "uint4 xcl_loadx4G(uint4 a, uint64_t g, uint4 r) {{ {coherent}RWByteAddressBuffer b = ResourceDescriptorHeap[{view}]; ");
            if !shrink {
                s.push_str("uint2 z = xcl_resolve_va(xcl_operand_va(0u)); ");
            }
            for (k, c) in ["x", "y", "z", "w"].iter().enumerate() {
                if shrink {
                    let _ = write!(s, "uint64_t v{k} = xcl_operand_va(a.{c}); uint2 p{k} = xcl_group_at(v{k}, g, r); ");
                } else {
                    let _ = write!(s, "uint64_t v{k} = xcl_operand_va(a.{c}); uint2 q{k} = xcl_group_at(v{k}, g, r); uint2 p{k} = uint2(select(a.{c} == 0u, z.x, q{k}.x), select(a.{c} == 0u, z.y, q{k}.y)); ");
                }
            }
            let _ = write!(s, "if (all((a >> 16) == (a.x >> 16))) {{ if (or(xcl_page_table != 0u, !xcl_direct(v0, xcl_w, 4u))) {{ {coherent}RWByteAddressBuffer x = ResourceDescriptorHeap[NonUniformResourceIndex(p0.x)]; a = (p0.y & 0xffff0000u) | (a & 65535u); return uint4(x.Load(a.x), x.Load(a.y), x.Load(a.z), x.Load(a.w)); }} }} else {{ ");
            for (k, c) in ["x", "y", "z", "w"].iter().enumerate() {
                let _ = write!(s, "bool f{k} = and(xcl_page_table == 0u, xcl_direct(v{k}, xcl_w, 4u)); {coherent}RWByteAddressBuffer b{k} = ResourceDescriptorHeap[NonUniformResourceIndex(select(f{k}, xcl_mem_views + xcl_w, p{k}.x))]; uint o{k} = select(f{k}, a.{c}, p{k}.y); ");
            }
            s.push_str("return uint4(b0.Load(o0), b1.Load(o1), b2.Load(o2), b3.Load(o3)); }\nreturn uint4(b.Load(a.x), b.Load(a.y), b.Load(a.z), b.Load(a.w)); }\n");
        }
    }
    if matches!(coherence, MemCoherence::PlainBefore(_)) {
        // the group and four-address loads once more on the view that is not coherent: their text
        // without the qualifier, the single loads they fall back to with it
        let folded = ["LoadS", "Load2S", "Load3S", "Load4S", "Load2X", "Load3X", "Load4X"].map(|n| (format!("xcl_m{n}"), format!("xcl_m_cached{n}")));
        let folded = folded.iter().map(|(a, b)| (a.as_str(), b.as_str()));
        for (name, cached) in [("xcl_mLoadG", "xcl_m_cachedLoadG"), ("xcl_mLoad2G", "xcl_m_cachedLoad2G"), ("xcl_mLoad4G", "xcl_m_cachedLoad4G"), ("xcl_loadx4", "xcl_loadx4_cached"), ("xcl_loadx4G", "xcl_loadx4G_cached")].into_iter().chain(folded) {
            let Some(f) = function_text(&s, name) else { continue };
            let f = f.replacen(&format!(" {name}("), &format!(" {cached}("), 1).replace("globallycoherent ", "").replace("xcl_mLoad(", "xcl_m_cachedLoad(");
            s.push_str(&f);
            s.push('\n');
        }
    }
    s
}

/// The console has no memory at the null view (`MEM_NULL_VIEW`), so an access whose address
/// resolves there is not performed. D3D12 drops a write to a null descriptor, but the old value
/// an *atomic* returns for one is the implementation's, and not always 0: on an RTX 3080 an
/// `InterlockedAdd` against a null descriptor returns its own addend (that is what
/// `gpu_page_directory_carry_scatter_alias_and_override_uma` reads before this guard, 1 where the
/// console has 0). An atomic accessor therefore opens with this guard: the signatures with an out
/// parameter (`out uint o`, and the `int` / `int64_t` ones) give the console's 0, and the ones
/// without it (`InterlockedAdd(a, v)`) only drop the access.
pub(super) fn atomic_null_view_guard(name: &str, params: &str) -> String {
    if !name.starts_with("Interlocked") {
        return String::new();
    }
    let view = super::MEM_NULL_VIEW;
    if params.contains("out ") {
        format!("if (p.x == xcl_mem_views + {view}u) {{ o = 0; return; }} ")
    } else {
        format!("if (p.x == xcl_mem_views + {view}u) return; ")
    }
}

/// The accessors of several windows, compact (`compact_access`): what the earlier text computes,
/// written for a backend that inlines every call.
/// One dword, or an atomic: its view and offset once (`xcl_at`, the window's when the access is
/// direct, else the resolved page's), then the one access.
/// Several dwords: a loop that runs once when the access is direct or stays in its page (the
/// whole access at the view and offset of its first dword, as before) and once per dword when it
/// crosses a page, each dword then with its own direct test and the page it lies in: the page of
/// `a` for a dword of that page, the page after it (`vq`, the address the earlier text resolved
/// it at) for the others. The loop holds the one resolution and the one load of each kind.
/// A store that crosses a page so resolves a dword after it has stored the ones before it, where
/// the earlier text resolved both pages first. That is the same as long as no store reaches the
/// directory, and none can: its buffers are the host's, and no view of memory covers them.
/// A group's loads take their pages from the group (`xcl_group_at`) instead.
/// Four addresses (`xcl_loadx4`): once when they share a page, all four words then from the
/// first address's view and page; else once per address.
fn compact_accessors(s: &mut String, sigs: &[(&str, String, &str, &str)], families: &[(&str, &str)], coherence: MemCoherence, groups: bool, fold: bool) {
    let coherent = if matches!(coherence, MemCoherence::Plain) { "" } else { "globallycoherent " };
    let buffer = |qual: &str, view: &str| format!("{qual}RWByteAddressBuffer b = ResourceDescriptorHeap[NonUniformResourceIndex({view})];");
    // the last offset an access of `bytes` bytes may start at and stay in its window
    let last = |bytes: u32| format!("{:#010x}u", u32::MAX - (bytes - 1));
    let vector = |n: u32, word: &dyn Fn(u32) -> String| format!("uint{n}({})", (0..n).map(word).collect::<Vec<_>>().join(", "));
    // an access of `n` dwords, through a group's pages (`group`) or resolved here
    let words = |ret: &str, func: &str, params: &str, method: &str, n: u32, w: &str, qual: &str, group: bool| {
        let (bytes, store) = (4 * n, method.starts_with("Store"));
        let mut f = format!("{ret} {func}({params}) {{ ");
        if !group {
            f.push_str("uint64_t va = xcl_operand_va(a), vq = xcl_operand_va((a | 65535u) + 2u); ");
        }
        if !store {
            let _ = write!(f, "{ret} o = {}; ", vector(n, &|_| "0u".into()));
        }
        let _ = write!(
            f,
            "uint n = 1u; bool x = false; [loop] for (uint k = 0u; k < n; k++) {{ uint ak = a + 4u * k; uint64_t u = xcl_operand_va(ak); bool c = xcl_window(u, {w}); \
             x = select(k == 0u, and((a & 65535u) > {}u, !and(c, a <= {})), x); n = select(x, {n}u, 1u); ",
            65536 - bytes,
            last(bytes)
        );
        f.push_str(if group { "uint2 p = xcl_group_at(u, g, r); " } else { "uint2 p = xcl_resolve_va((select((ak >> 16) == (a >> 16), va, vq) & ~0xffffull) | (uint64_t)(ak & 65535u)); " });
        let _ = write!(f, "bool f = and(c, ak <= select(x, {}, {})); {} uint y = select(f, ak, p.y); ", last(4), last(bytes), buffer(qual, &format!("select(f, xcl_mem_views + {w}, p.x)")));
        if store {
            let _ = writeln!(f, "if (x) {{ b.Store(y, v[k]); }} else {{ b.{method}(y, v); }} }} }}");
        } else {
            let _ = writeln!(f, "if (x) {{ uint t = b.Load(y); o = select(k == {}, {}, o); }} else {{ o = b.{method}(y); }} }} return o; }}", vector(n, &|k| format!("{k}u")), vector(n, &|_| "t".into()));
        }
        f
    };
    for &(prefix, _) in families {
        let w = if prefix == "xcl_m" { "xcl_w" } else { "xcl_wv" };
        for cached in [false, true] {
            if cached && (prefix != "xcl_m" || !matches!(coherence, MemCoherence::CachedBefore(_) | MemCoherence::PlainBefore(_))) {
                continue;
            }
            let prefix = if cached { "xcl_m_cached" } else { prefix };
            let qual = if cached { "" } else { coherent };
            for (ret, name, params, args) in sigs {
                if cached && !matches!(name.as_str(), "Load" | "Load2" | "Load4") {
                    continue;
                }
                let n = name.strip_prefix("Load").or_else(|| name.strip_prefix("Store")).and_then(|x| x.parse::<u32>().ok()).unwrap_or(1);
                if n > 1 {
                    s.push_str(&words(ret, &format!("{prefix}{name}"), params, name, n, w, qual, false));
                    continue;
                }
                let ret_kw = if *ret == "void" { "" } else { "return " };
                let bytes = if name.ends_with("64") { 8 } else { 4 };
                let _ = writeln!(s, "{ret} {prefix}{name}({params}) {{ uint2 p = xcl_at(xcl_operand_va(a), {w}, {}); {}{} {ret_kw}b.{name}(p.y{}); }}", last(bytes), atomic_null_view_guard(name, params), buffer(qual, "p.x"), &args[1..]);
            }
        }
        if !groups {
            continue;
        }
        let _ = writeln!(
            s,
            "uint {prefix}LoadG(uint a, uint64_t g, uint4 r) {{ uint64_t va = xcl_operand_va(a); uint2 p = xcl_group_at(va, g, r); bool d = and(xcl_window(va, {w}), a <= {}); {} return b.Load(select(d, a, p.y)); }}",
            last(4),
            buffer(coherent, &format!("select(d, xcl_mem_views + {w}, p.x)"))
        );
        for n in 2..=4 {
            s.push_str(&words(&format!("uint{n}"), &format!("{prefix}Load{n}G"), "uint a, uint64_t g, uint4 r", &format!("Load{n}"), n, w, coherent, true));
        }
        if !fold {
            continue;
        }
        // the folded loads (`group_fold`). A page of the group is the window's own view at the
        // page's own offset when an access in it is direct, else as resolved; `y` is the page's
        // offset and 1, and 0 for a miss, as `xcl_group_pages` has it.
        let _ = writeln!(
            s,
            "uint4 {prefix}Fold(uint64_t g, uint4 r) {{ uint64_t s = g & ~0xffffull; bool d0 = xcl_window(s, {w}), d1 = xcl_window(s + 0x10000ull, {w}); uint v = xcl_mem_views + {w}; \
             return uint4(select(d0, v, r.x), select(d0, (uint)s + 1u, r.y), select(d1, v, r.z), select(d1, (uint)s + 0x10001u, r.w)); }}"
        );
        // `s`: the offset of the access from the start of the anchor's page, below 128 KiB
        let page = |s: &str| format!("bool q = {s} > 65535u; uint y = select(q, r.w, r.y); {}", buffer(coherent, "select(q, r.z, r.x)"));
        let _ = writeln!(s, "uint {prefix}LoadS(uint s, uint4 r) {{ {} return b.Load(select(y == 0u, 0u, y - 1u + (s & 65535u))); }}", page("s"));
        for n in 2..=4u32 {
            let each = format!("uint t = b.Load(select(y == 0u, 0u, y - 1u + (sk & 65535u))); o = select(k == {}, {}, o);", vector(n, &|k| format!("{k}u")), vector(n, &|_| "t".into()));
            // the dwords of one address: all of them in one read when they lie in one page, from
            // offset 0 on when that page is a miss
            let _ = writeln!(
                s,
                "uint{n} {prefix}Load{n}S(uint s, uint4 r) {{ uint{n} o = {}; bool x = (s & 65535u) > {}u; uint n = select(x, {n}u, 1u); \
                 [loop] for (uint k = 0u; k < n; k++) {{ uint sk = s + 4u * k; {} if (x) {{ {each} }} else {{ o = b.Load{n}(select(y == 0u, 0u, y - 1u + (sk & 65535u))); }} }} return o; }}",
                vector(n, &|_| "0u".into()),
                65536 - 4 * n,
                page("sk")
            );
            if prefix != "xcl_m" {
                continue;
            }
            // the dwords of a four-address load (`xcl_loadx4G`): in one read when they lie in one
            // page and every result is taken (`m`), else one a dword. A miss is read at offset 0,
            // or at the dword's own offset in the view when the four addresses were in one page
            // (`e`): that is the page of the dwords when all are taken, and page 0 of the low
            // word (the page of address 0, which a dword not taken has) when some are not; `z`
            // is the low word's page of the anchor.
            let own = (0..4).map(|k| format!("{}u", 4 * k.min(n - 1))).collect::<Vec<_>>().join(", ");
            let at = "select(y == 0u, select(e, sk & 65535u, 0u), y - 1u + (sk & 65535u))";
            let _ = writeln!(
                s,
                "uint4 {prefix}Load{n}X(uint s, uint z, uint4 r, bool4 m) {{ uint{n} o = {}; bool c = (s & 65535u) > {}u; bool x = or(c, !all(m)); \
                 bool e = or(!x, all(or(!m, ((z + ((s + uint4({own})) >> 16)) & 65535u) == 0u))); uint n = select(x, {n}u, 1u); \
                 [loop] for (uint k = 0u; k < n; k++) {{ uint sk = s + 4u * k; {} if (x) {{ uint t = b.Load({at}); o = select(k == {}, {}, o); }} else {{ o = b.Load{n}({at}); }} }} return uint4(o{}); }}",
                vector(n, &|_| "0u".into()),
                65536 - 4 * n,
                page("sk"),
                vector(n, &|k| format!("{k}u")),
                vector(n, &|_| "t".into()),
                ", 0u".repeat(4 - n as usize)
            );
        }
    }
    for group in [false, true].into_iter().filter(|g| groups || !g) {
        let (name, params) = if group { ("xcl_loadx4G", "uint4 a, uint64_t g, uint4 r") } else { ("xcl_loadx4", "uint4 a") };
        let at = if group {
            "uint2 p = xcl_group_at(u, g, r); bool f = and(xcl_window(u, xcl_w), ak <= 0xfffffffcu); p = uint2(select(f, xcl_mem_views + xcl_w, p.x), select(f, ak, p.y));"
        } else {
            "uint2 p = xcl_at(u, xcl_w, 0xfffffffcu);"
        };
        let _ = writeln!(
            s,
            "uint4 {name}({params}) {{ bool same = all((a >> 16) == (a.x >> 16)); uint4 o = uint4(0u, 0u, 0u, 0u); uint n = select(same, 1u, 4u); \
             [loop] for (uint k = 0u; k < n; k++) {{ uint ak = a[k]; uint64_t u = xcl_operand_va(ak); {at} {} \
             if (same) {{ uint4 q = (p.y & 0xffff0000u) | (a & 65535u); o = uint4(b.Load(q.x), b.Load(q.y), b.Load(q.z), b.Load(q.w)); }} \
             else {{ uint t = b.Load(p.y); o = select(k == uint4(0u, 1u, 2u, 3u), uint4(t, t, t, t), o); }} }} return o; }}",
            buffer(coherent, "p.x")
        );
    }
}

/// `PHYSICAL_ACCESS` for the compact accessors: its variables and `xcl_operand_va`, then
/// `COMPACT_RESOLVE` in the place of its direct test and its resolution.
fn compact_physical_access() -> String {
    let shared = PHYSICAL_ACCESS.split_once("bool xcl_direct(").expect("PHYSICAL_ACCESS has its direct test").0;
    format!("{shared}{COMPACT_RESOLVE}")
}

/// What `GPU_PAGE_DIRECTORY_HLSL` and `PHYSICAL_ACCESS` resolve, with one exit:
/// `xcl_resolve_va(va)` is the view and offset of the guest address `va` as before. The tests
/// that sent an address to the miss view at once (a high half past 16 bits is one whether it is
/// the address's or the window base's that stands for a null one: `ok`) and the decoding of a
/// page table entry are selects, and the walk (the directory entry of the address's 4 GiB, then its GPU leaf and,
/// where that has no entry, its default leaf) is the only code behind a branch. An entry of 0
/// after the walk, or without a directory, is an absent page: the window of the address, or a
/// miss past the windows.
/// `xcl_window(va, w)` is the earlier direct test without its length test, and
/// `xcl_at(va, w, last)` the view and offset of an access the accessors made in two paths: the
/// window `w`'s own view at the address when the access is direct (it starts at or before
/// `last`, the last offset it fits the window at), the resolved page's else.
const COMPACT_RESOLVE: &str = r#"uint2 xcl_resolve_va(uint64_t va) {
    uint hi = (uint)(va >> 32), lo = (uint)va;
    uint h = select(hi == 0u, xcl_uma_base, hi);
    bool ok = !or(xcl_origin > 65535u, or((xcl_origin == 0u) != (hi == 0u), h > 65535u));
    uint pte = 0u;
    if (and(ok, xcl_page_table != 0u)) {
        ByteAddressBuffer root = ResourceDescriptorHeap[xcl_page_table];
        uint2 leaves = root.Load2(h * 8u);
        if (leaves.x != 0u) { ByteAddressBuffer leaf0 = ResourceDescriptorHeap[NonUniformResourceIndex(leaves.x)]; pte = leaf0.Load((lo >> 16) * 4u); }
        if (and(pte == 0u, leaves.y != 0u)) { ByteAddressBuffer leaf1 = ResourceDescriptorHeap[NonUniformResourceIndex(leaves.y)]; pte = leaf1.Load((lo >> 16) * 4u); }
    }
    uint v = pte & 0xfffffu;
    bool mapped = and((pte & 0xf8000000u) == 0x80000000u, v != 0u);
    uint w = h - xcl_uma_base;
    bool hit = and(ok, or(mapped, and(pte == 0u, w < xcl_windows)));
    return uint2(select(hit, select(mapped, v, xcl_mem_views + w), xcl_mem_views + 4u),
        select(hit, select(mapped, ((pte >> 20) & 127u) << 16, lo & 0xffff0000u) | (lo & 65535u), 0u));
}
uint2 xcl_resolve_read(uint a) { return xcl_resolve_va(xcl_operand_va(a)); }
bool xcl_window(uint64_t va, uint w) {
    uint hi = (uint)(va >> 32);
    return and(and(xcl_page_table == 0u, xcl_origin <= 65535u), and(w < xcl_windows, select(xcl_origin == 0u, and(hi == 0u, w == 0u), hi == xcl_uma_base + w)));
}
uint2 xcl_at(uint64_t va, uint w, uint last) {
    uint2 p = xcl_resolve_va(va);
    bool d = and(xcl_window(va, w), (uint)va <= last);
    return uint2(select(d, xcl_mem_views + w, p.x), select(d, (uint)va, p.y));
}
"#;

/// The definition of function `name` in `src` (it starts a line), to its closing brace.
fn function_text<'a>(src: &'a str, name: &str) -> Option<&'a str> {
    let head = format!(" {name}(");
    let mut from = 0;
    let start = loop {
        let line = &src[from..];
        let end = line.find('\n').unwrap_or(line.len());
        if line[..end].split_once(&head).is_some_and(|(ret, rest)| !ret.contains(' ') && rest.contains(") {")) {
            break from;
        }
        from += end + 1;
        if from >= src.len() {
            return None;
        }
    };
    let mut depth = 0;
    for (j, c) in src[start..].char_indices() {
        match c {
            '{' => depth += 1,
            '}' if depth == 1 => return Some(&src[start..start + j + 1]),
            '}' => depth -= 1,
            _ => {}
        }
    }
    None
}

/// The instruction helpers carry the low word of a byte address. Their component offsets are
/// small signed deltas from the full effective address (alignment can round down by 3 bytes).
/// Apply those deltas before selecting a page, including when the low word wraps.
pub(super) const PHYSICAL_ACCESS: &str = r#"
static uint xcl_page_table = 0u;
static uint64_t xcl_ea = 0;
static uint xcl_origin = 0u;

uint xcl_topology_for_recording(uint locator) {
    if (locator == 0u) return 0u;
    ByteAddressBuffer selected = ResourceDescriptorHeap[locator];
    return selected.Load(0u);
}

uint64_t xcl_operand_va(uint a) {
    return select(and(xcl_ea == 0, xcl_origin == 0u), (uint64_t)a, xcl_ea + (uint64_t)(int64_t)(int)(a - (uint)xcl_ea));
}
bool xcl_direct(uint64_t va, uint w, uint bytes) {
    uint hi = (uint)(va >> 32);
    return and(and(xcl_origin <= 65535u, w < xcl_windows), and((uint)va <= 0xffffffffu - (bytes - 1u),
        select(xcl_origin == 0u, and(hi == 0u, w == 0u), hi == xcl_uma_base + w)));
}
uint2 xcl_resolve_va(uint64_t va) {
    uint hi = (uint)(va >> 32), lo = (uint)va;
    uint2 miss = uint2(xcl_mem_views + 4u, 0u);
    if (or(or(hi > 65535u, xcl_origin > 65535u), (xcl_origin == 0u) != (hi == 0u))) return miss;
    return xcl_raw_gpuva(uint2(lo, select(hi == 0u, xcl_uma_base, hi)), xcl_page_table, xcl_mem_views, xcl_uma_base, xcl_windows);
}
uint2 xcl_resolve_read(uint a) { return xcl_resolve_va(xcl_operand_va(a)); }
"#;

/// A page group's pages (`Em::page_group`): those of the anchor `g` and the next, each resolved
/// at the address 1 of its page, so a resolved offset of 0 is a miss and nothing else; and the
/// page of an address `va` in them: `xcl_resolve_va(va)` for an address in the two pages, the
/// null view elsewhere (an address a load's result is not taken from).
pub(super) const PAGE_GROUPS: &str = r#"uint4 xcl_group_pages(uint64_t g) {
    uint64_t s = g & ~0xffffull;
    return uint4(xcl_resolve_va(s | 1ull), xcl_resolve_va(s + 0x10001ull));
}
uint2 xcl_group_at(uint64_t va, uint64_t g, uint4 r) {
    uint64_t k = (va - (g & ~0xffffull)) >> 16;
    uint x = select(k == 0ull, r.x, select(k == 1ull, r.z, xcl_mem_views + XCL_NULL_VIEWu));
    uint y = select(k == 0ull, r.y, select(k == 1ull, r.w, 0u));
    return uint2(x, select(y == 0u, 0u, y - 1u + ((uint)va & 65535u)));
}
"#;

/// `xcl_group_pages` with one resolution in a loop (`accessor_shrink`): the same pages, half the
/// code of the page walk.
const GROUP_PAGES_TWICE: &str = "    return uint4(xcl_resolve_va(s | 1ull), xcl_resolve_va(s + 0x10001ull));\n";
const GROUP_PAGES_LOOP: &str = "    uint4 r = uint4(0u, 0u, 0u, 0u);\n    [loop] for (uint k = 0u; k < 2u; k++) {\n        uint2 p = xcl_resolve_va(s + 0x10000ull * k + 1ull);\n        r = select(k == 0u, uint4(p, r.zw), uint4(r.xy, p));\n    }\n    return r;\n";

/// `ld_raw`'s loads, and the same loads in one page group (`accessor_shrink`): its 20 bytes from
/// `b` lie in `b`'s page and the next.
pub(super) const LD_RAW_LOADS: &str = "uint4 w = mem.Load4(b); uint w4 = mem.Load(b + 16u);";
pub(super) const LD_RAW_GROUPED: &str = "uint64_t g = xcl_operand_va(b); uint4 r = xcl_group_pages(g); uint4 w = mem.Load4G(b, g, r); uint w4 = mem.LoadG(b + 16u, g, r);";
/// The same group with its pages folded (`group_fold`).
pub(super) const LD_RAW_FOLDED: &str = "uint64_t g = xcl_operand_va(b); uint gs = (uint)g & 65535u; uint4 r = mem.Fold(g, xcl_group_pages(g)); uint4 w = mem.Load4S(gs, r); uint w4 = mem.LoadS(gs + 16u, r);";

/// The memory helpers of `src` (`PRELUDE_MEM_ACCESS`, or a line of the program) on the
/// per-lane window: `memv` and the helpers' `_v` forms.
fn lane_helpers(src: &str) -> String {
    let mut s = src.replace("mem.", "memv.");
    for f in ["ld_raw", "st_part", "st_bytes", "bvh_intersect"] {
        s = s.replace(&format!("{f}("), &format!("{f}_v("));
    }
    s
}

/// Sub-dword d16 forms: (bytes, sign-extend, store, half: 0 low / 1 high) by the name after
/// the `buffer_` / `flat_` / `global_` prefix.
fn d16_small(op: &str) -> Option<(u32, bool, bool, u32)> {
    Some(match op {
        "load_ubyte_d16" => (1, false, false, 0),
        "load_ubyte_d16_hi" => (1, false, false, 1),
        "load_sbyte_d16" => (1, true, false, 0),
        "load_sbyte_d16_hi" => (1, true, false, 1),
        "load_short_d16" => (2, false, false, 0),
        "load_short_d16_hi" => (2, false, false, 1),
        "store_byte_d16_hi" => (1, false, true, 1),
        "store_short_d16_hi" => (2, false, true, 1),
        _ => return None,
    })
}

/// FLAT / global sub-dword forms (plain and d16): (bytes, sign-extend, store, half: 0 low,
/// 1 high, 2 = the whole VGPR).
fn flat_small(op: &str) -> Option<(u32, bool, bool, u32)> {
    Some(match op {
        "load_ubyte" => (1, false, false, 2),
        "load_sbyte" => (1, true, false, 2),
        "load_ushort" => (2, false, false, 2),
        "load_sshort" => (2, true, false, 2),
        "store_byte" => (1, false, true, 2),
        "store_short" => (2, false, true, 2),
        _ => return d16_small(op),
    })
}

/// DS d16 forms: (bits, sign-extend, write, half).
fn ds_d16(name: &str) -> Option<(u32, bool, bool, u32)> {
    Some(match name {
        "ds_read_u8_d16" => (8, false, false, 0),
        "ds_read_u8_d16_hi" => (8, false, false, 1),
        "ds_read_i8_d16" => (8, true, false, 0),
        "ds_read_i8_d16_hi" => (8, true, false, 1),
        "ds_read_u16_d16" => (16, false, false, 0),
        "ds_read_u16_d16_hi" => (16, false, false, 1),
        "ds_write_b8_d16_hi" => (8, false, true, 1),
        "ds_write_b16_d16_hi" => (16, false, true, 1),
        _ => return None,
    })
}

/// The data a d16 store takes from VGPR `v` (half 1: the high 16 bits).
fn d16_data(v: &str, half: u32) -> String {
    if half == 1 {
        format!("({v} >> 16)")
    } else {
        v.to_string()
    }
}

/// VGPR `v` after loading `n` bytes (`raw`, low bits) as half 0 / 1 (the other half kept)
/// or as the whole register (half 2).
fn d16_merge(v: &str, raw: &str, n: u32, signed: bool, half: u32) -> String {
    let bits = 8 * n;
    let val = if signed { format!("(uint)(((int)(({raw}) << {}u)) >> {}u)", 32 - bits, 32 - bits) } else { format!("(({raw}) & {}u)", (1u64 << bits) - 1) };
    match half {
        0 => format!("({v} & 0xFFFF0000u) | ({val} & 0xFFFFu)"),
        1 => format!("({v} & 0xFFFFu) | ({val} << 16)"),
        _ => val,
    }
}

/// Per-lane private memory of scratch_* (static = thread-private in HLSL; 4 KB per lane).
const PRELUDE_SCRATCH: &str = r#"
static uint xcl_scratch[1024];
uint scr_ld(uint a) { uint b = (a >> 2) & 1023u; uint s = (a & 3u) * 8u; uint lo = xcl_scratch[b]; uint hi = xcl_scratch[(b + 1u) & 1023u]; return select(s == 0u, lo, (lo >> s) | (hi << ((32u - s) & 31u))); }
void scr_st(uint a, uint v, uint n) {
    uint b = (a >> 2) & 1023u; uint s = (a & 3u) * 8u; uint m = select(n >= 4u, 0xFFFFFFFFu, (1u << ((8u * n) & 31u)) - 1u);
    xcl_scratch[b] = (xcl_scratch[b] & ~(m << s)) | ((v & m) << s);
    if (s != 0u && s + 8u * n > 32u) { uint b2 = (b + 1u) & 1023u; xcl_scratch[b2] = (xcl_scratch[b2] & ~(m >> (32u - s))) | ((v & m) >> (32u - s)); }
}
"#;

pub(super) const PRELUDE_MEM: &str = r#"
// format helpers: no loops, no branches (inlined at every buffer access; `?:` and `if`
// on scalars become control flow in HLSL 2021, which DXC is slow to clean up)
uint bits_at(uint4 r, uint off, uint w) {
    uint i = off >> 5; uint s = off & 31u;
    // selects, not `r[i]`: a dynamically indexed vector is an array in local memory
    uint lo = select(i == 0u, r.x, select(i == 1u, r.y, select(i == 2u, r.z, r.w)));
    uint hi = select(i == 0u, r.y, select(i == 1u, r.z, select(i == 2u, r.w, 0u)));
    uint v = select(s == 0u, lo, (lo >> s) | (hi << ((32u - s) & 31u)));
    return select(w >= 32u, v, v & ((1u << (w & 31u)) - 1u));
}
uint fmt_bytes(uint info) { return (((info >> 8) & 63u) + ((info >> 14) & 63u) + ((info >> 20) & 63u) + ((info >> 26) & 63u)) / 8u; }
// a component of a buffer format: e = FMT_COMP[4 * format + component], decoded ahead
uint fmt_comp(uint4 r, uint4 e) {
    // no component crosses a dword (`buf_format_comp`)
    uint off = e.x & 0xFFu; uint i = off >> 5;
    uint v = (select(i == 0u, r.x, select(i == 1u, r.y, select(i == 2u, r.z, r.w))) >> (off & 31u)) & e.z;
    // sign-extended (unsigned: a shift of 0), as a float either way
    uint sh = (e.x >> 16) & 31u;
    int sv = ((int)(v << sh)) >> sh;
    float fx = select(((e.x >> 29) & 1u) != 0u, (float)sv, (float)v);
    // exact endpoints (the hardware conversion is exact; DXC divides approximately)
    float m = asfloat(e.y);
    uint nrm = asuint(select(v == 0u, 0.0f, select(fx >= m, 1.0f, max(fx / m, -1.0f))));
    // 11- and 10-bit floats (5-bit exponent, no sign) as halves: their NaNs are the canonical one
    uint h = v << ((e.x >> 21) & 31u);
    uint flt = select(((e.x >> 27) & 1u) != 0u, v, select(and(((e.x >> 28) & 1u) != 0u, (h & 0x7FFFu) > 0x7C00u), 0x7FC00000u, asuint(f16tof32(h))));
    uint cls = (e.x >> 14) & 3u;
    uint res = select(cls == 0u, nrm, select(cls == 1u, asuint(fx), select(cls == 2u, (uint)sv, flt)));
    return select(((e.x >> 26) & 1u) != 0u, e.w, res);
}
// image_bvh(64)_intersect_ray: type = node & 7, at = low 32 bits of base + (node & ~7) * 8.
// box32 (5) / box16 (4): 4 child ids + boxes → hit children (closest first when sorting),
// misses 0xFFFFFFFF; triangle (0..3): (t numerator, denominator, i, j numerators), miss t = inf;
// instance / AABB nodes are left to the shader (all 0xFFFFFFFF).
int gather_axis(int i, int n, uint mode) {
    if (mode <= 1u) {
        int period = mode == 0u ? n : 2 * n;
        int at = i % period;
        at += at < 0 ? period : 0;
        return at < n ? at : period - at - 1;
    }
    int at = ((mode & 1u) != 0u && i < 0) ? ~i : i;
    if (mode >= 4u && (at < 0 || at >= n)) return -1;
    return clamp(at, 0, n - 1);
}
float gather_compare(float reference, float texel, uint func) {
    bool pass = func == 1u ? reference < texel : func == 2u ? reference == texel :
        func == 3u ? reference <= texel : func == 4u ? reference > texel :
        func == 5u ? reference != texel : func == 6u ? reference >= texel : func == 7u;
    return pass ? 1.0f : 0.0f;
}
uint img_cls(uint fmt) { uint ty = select(fmt <= 77u, (FMT_INFO[min(fmt, 77u)] >> 3) & 7u, 6u); return select(ty == 4u, 1u, select(ty == 5u, 2u, 0u)); }
void put_bits(inout uint4 r, uint off, uint w, uint v) {
    uint m = w >= 32u ? 0xFFFFFFFFu : ((1u << w) - 1u); v &= m;
    uint i = off >> 5; uint s = off & 31u;
    r[i] |= v << s;
    if (s != 0u && s + w > 32u && i < 3u) r[i + 1u] |= v >> (32u - s);
}
uint fmt_encode(uint x, uint info, uint c) {
    uint ty = (info >> 3) & 7u; uint w = (info >> (8u + 6u * c)) & 63u; float f = asfloat(x);
    if (ty <= 1u) {
        uint mask = w >= 32u ? 0xFFFFFFFFu : (1u << (w & 31u)) - 1u;
        return cvt_norm_f32(f, ty == 0u ? mask : mask >> 1u, ty == 1u);
    }
    if (ty == 2u) return (uint)f;
    if (ty == 3u) return (uint)(int)f;
    if (ty == 4u || ty == 5u || w == 32u) return x;
    if (w == 16u) return f32tof16(f);
    if (isnan(f)) return w == 11u ? 0x7E0u : 0x3F0u;
    if (f <= 0.0f) return 0u;
    uint h = f32tof16(f);
    return w == 11u ? ((h >> 4) & 0x7FFu) : ((h >> 5) & 0x3FFu);
}
uint4 fmt_pack(uint4 v, uint info) {
    uint4 r = uint4(0u, 0u, 0u, 0u); uint n = info & 7u; uint off = 0u;
    [unroll] for (uint c = 0u; c < 4u; c++) { if (c < n) { uint w = (info >> (8u + 6u * c)) & 63u; put_bits(r, off, w, fmt_encode(v[c], info, c)); off += w; } }
    return r;
}
// a destination component of a buffer format load, in two parts: what the descriptor gives,
// worked out once per descriptor – the FMT_COMP entry its DST_SEL `sel` picks (`fi`: 4 *
// format) and the value of a constant DST_SEL (0, 1) – and the load's (`zero`: no data)
uint4 fmt_slot(uint fi, uint sel) { return FMT_COMP[fi + ((sel - 4u) & 3u)]; }
uint fmt_const(uint sel, bool isint) { return select(sel == 1u, select(isint, 1u, 0x3F800000u), 0u); }
uint fmt_pick(uint4 r, uint4 e, bool decode, uint constant, bool zero) { return select(decode, select(zero, 0u, fmt_comp(r, e)), constant); }
"#;

// xsemu: from fxceless/victory-fork d4b786f (PR 927, gpu/half-views) crates/victory-shader/src/emit/lower.rs (component 0x409 to 0x405, bufferLoad.i32), crates/victory-gpu/src/descriptor/host.rs (half_view), GPL-3.0
/// `XCL_RECOMP_D16_HALF_BITS` (`d16_half_bits`): the 16 bits a d16 access moves, as they are.
pub(super) const PRELUDE_D16_BITS: &str = r#"
// A d16 access's channel: the format's 16 bits as they are (an absent channel's and a
// DST_SEL constant's converted as the format says: a half of 1.0, or the integer 1), and 0
// at an odd address.
uint fmt_pick_d16(uint4 r, uint4 e, bool isint, bool decode, uint constant, bool zero) {
    uint raw = bits_at(r, e.x & 0xFFu, (e.x >> 8) & 63u);
    uint absent = ((e.x >> 26) & 1u) != 0u;
    uint v = select(absent, select(isint, e.w, f32tof16(asfloat(e.w))), raw);
    v = select(zero, 0u, v);
    return select(decode, v, constant);
}
// The half-bits value of a DST_SEL constant: the integer 1, or 1.0 as a half.
uint fmt_const_half(uint sel, bool isint) { return select(sel == 1u, select(isint, 1u, 0x3C00u), 0u); }
// Components placed as they are, without the format's conversion (an integer or a half is
// already a channel's 16 bits).
uint4 fmt_pack_d16(uint4 v, uint info) {
    uint4 r = uint4(0u, 0u, 0u, 0u); uint n = info & 7u; uint off = 0u;
    [unroll] for (uint c = 0u; c < 4u; c++) { if (c < n) { uint w = (info >> (8u + 6u * c)) & 63u; put_bits(r, off, w, v[c]); off += w; } }
    return r;
}
"#;

/// Unaligned and sub-dword memory access, BVH nodes. With several memory windows also
/// emitted on the per-lane window (`lane_helpers`).
pub(super) const PRELUDE_MEM_ACCESS: &str = r#"
uint4 bvh_intersect(uint type, uint at, float tmax, float3 o, float3 d, float3 inv, bool sort) {
    if (type == 4u || type == 5u) {
        uint4 child = mem.Load4(at);
        float tn[4]; uint id[4];
        float3 ninf = asfloat(0xFF800000u), pinf = asfloat(0x7F800000u);
        [unroll] for (uint k = 0u; k < 4u; k++) {
            float3 mn, mx;
            if (type == 5u) { mn = asfloat(mem.Load3(at + 16u + 24u * k)); mx = asfloat(mem.Load3(at + 28u + 24u * k)); }
            else { uint3 h = mem.Load3(at + 16u + 12u * k); mn = float3(f16tof32(h.x), f16tof32(h.x >> 16), f16tof32(h.y)); mx = float3(f16tof32(h.y >> 16), f16tof32(h.z), f16tof32(h.z >> 16)); }
            float3 t1 = (mn - o) * inv, t2 = (mx - o) * inv;
            bool3 in_slab = and(o >= mn, o <= mx);
            float3 lo = select(isinf(inv), select(in_slab, ninf, pinf), min(t1, t2));
            float3 hi = select(isinf(inv), select(in_slab, pinf, ninf), max(t1, t2));
            float a = max(max(lo.x, lo.y), lo.z);
            float b = min(min(hi.x, hi.y), hi.z);
            bool valid = and(child[k] != 0xFFFFFFFFu, all(mn <= mx));
            bool hit = and(and(valid, a <= b), and(b >= 0.0f, a <= tmax));
            tn[k] = hit ? a : asfloat(0x7F800000u);
            id[k] = hit ? child[k] : 0xFFFFFFFFu;
        }
        if (sort) {
            // sorting network for 4: (0,1) (2,3) (0,2) (1,3) (1,2)
            uint2 pairs[5] = { uint2(0, 1), uint2(2, 3), uint2(0, 2), uint2(1, 3), uint2(1, 2) };
            [unroll] for (uint p = 0u; p < 5u; p++) {
                uint i = pairs[p].x, j = pairs[p].y;
                if (tn[j] < tn[i]) { float ft = tn[i]; tn[i] = tn[j]; tn[j] = ft; uint ui = id[i]; id[i] = id[j]; id[j] = ui; }
            }
        }
        return uint4(id[0], id[1], id[2], id[3]);
    }
    if (type <= 3u) {
        // GPURT gfx10 node: a pair of triangles, type 0 = (v0, v1, v2), type 1 = (v1, v3, v2)
        bool t1 = type == 1u;
        float3 v0 = asfloat(mem.Load3(at + (t1 ? 12u : 0u))), v1 = asfloat(mem.Load3(at + (t1 ? 36u : 12u))), v2 = asfloat(mem.Load3(at + 24u));
        float3 e1 = v1 - v0, e2 = v2 - v0, p = cross(d, e2);
        float det = dot(e1, p);
        float3 sv = o - v0, q = cross(sv, e1);
        float i = dot(sv, p), j = dot(d, q), t = dot(e2, q);
        // inside when i, j, 1 - i - j >= 0 relative to det (either winding); avoid det * det underflow/overflow
        bool hit = det > 0.0f ? (i >= 0.0f && j >= 0.0f && i + j <= det) : (det < 0.0f && i <= 0.0f && j <= 0.0f && i + j >= det);
        // barycentrics back to the original vertex order: triangle id @60, per triangle I / J source
        float bc[4] = { det - i - j, i, j, 0.0f };
        uint tid = mem.Load(at + 60u) >> (8u * type);
        return hit ? uint4(asuint(t), asuint(det), asuint(bc[tid & 3u]), asuint(bc[(tid >> 2) & 3u])) : uint4(0x7F800000u, asuint(1.0f), 0u, 0u);
    }
    return uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
}
uint4 ld_raw(uint a) {
    // one Load4 + one Load (with several memory windows each checks its window) and no branch
    uint b = a & ~3u; uint s = (a & 3u) * 8u;
    uint4 w = mem.Load4(b); uint w4 = mem.Load(b + 16u);
    uint4 n = uint4(w.yzw, w4);
    return select((s == 0u).xxxx, w, (w >> s) | (n << ((32u - s) & 31u)));
}
void st_part(uint b, uint m, uint v) { mem.InterlockedAnd(b, ~m); mem.InterlockedOr(b, v & m); }
void st_bytes(uint a, uint4 r, uint n) {
    uint s = (a & 3u) * 8u; uint b = a & ~3u;
    if (s == 0u && (n & 3u) == 0u) { [unroll] for (uint k = 0u; k < 4u; k++) if (k * 4u < n) mem.Store(b + 4u * k, r[k]); return; }
    [unroll] for (uint k = 0u; k < 4u; k++) {
        if (k * 4u < n) {
            uint rem = min(4u, n - k * 4u);
            uint m = rem >= 4u ? 0xFFFFFFFFu : ((1u << (8u * rem)) - 1u);
            uint w = r[k];
            st_part(b + 4u * k, m << s, w << s);
            if (s != 0u && s + 8u * rem > 32u) st_part(b + 4u * k + 4u, m >> (32u - s), w >> (32u - s));
        }
    }
}
"#;

/// `XCL_RT_MISS_SHAPE` (`recomp::rt_miss_shape`): the triangle miss in `PRELUDE_BVH_NODE_FIX` — the
/// console's, t = +infinity with its denominator 1 and zero where the triangle id and hit status
/// (return mode 0) or i and j (mode 1) go — and the block it replaces, which keeps the plane's
/// denominator and barycentrics. The sign goes with them: a back-facing plane's sign kept beside a
/// denominator of 1 would read as a distance of -infinity, nearer than any real hit.
const BVH_MISS_TODAY: &str = "        if (mode1 && det != 0.0f && all(isfinite(float4(t, det, i, j)))) {\n            res.x = (res.y & 0x80000000u) | 0x7F800000u;\n            return res;\n        }\n        return uint4(0x7F800000u, asuint(1.0f), 0u, 0u);\n";
const BVH_MISS_SHAPE: &str = "        return uint4(0x7F800000u, asuint(1.0f), 0u, 0u);\n";

const PRELUDE_BVH_NODE_FIX: &str = r#"
uint4 bvh_intersect(uint type, uint at, float tmax, float3 o, float3 d, float3 inv, uint box_info, bool mode1, bool spec) {
    if (type == 4u || type == 5u) {
        uint4 child = mem.Load4(at);
        float tn[4]; uint id[4];
        uint ulps = box_info & 0xFFu;
        // box growing as it was before `spec`: a tolerance on the ray's interval
        float grow = 1.0f + ulps * 5.960464477539063e-8f;
        bool3 negative = (asuint(inv) & 0x80000000u) != 0u;
        [unroll] for (uint k = 0u; k < 4u; k++) {
            float3 mn, mx;
            if (type == 5u) { mn = asfloat(mem.Load3(at + 16u + 24u * k)); mx = asfloat(mem.Load3(at + 28u + 24u * k)); }
            else { uint3 h = mem.Load3(at + 16u + 12u * k); mn = float3(f16tof32(h.x), f16tof32(h.x >> 16), f16tof32(h.y)); mx = float3(f16tof32(h.y >> 16), f16tof32(h.z), f16tof32(h.z >> 16)); }
            // box growing (GDK 261000, rt-hardware-design.md, "BVH descriptor" bits 62:55): the
            // number of ULPs to add during a ray-box test, each bound moving outward by that
            // many representable floats of its own magnitude. The ordered-integer key of a
            // float - its bits with the sign folded in, so the key's order is the float's and
            // neighbouring keys are neighbouring floats - steps through zeros, denormals and
            // both signs without a branch
            if (spec) {
                uint3 kn = asuint(mn) ^ (asuint(asint(mn) >> 31) | 0x80000000u);
                uint3 kx = asuint(mx) ^ (asuint(asint(mx) >> 31) | 0x80000000u);
                kn = kn - ulps; kx = kx + ulps;
                mn = asfloat(kn ^ (~asuint(asint(kn) >> 31) | 0x80000000u));
                mx = asfloat(kx ^ (~asuint(asint(kx) >> 31) | 0x80000000u));
            }
            float3 t1 = (mn - o) * inv, t2 = (mx - o) * inv;
            float3 lo = select(negative, t2, t1);
            float3 hi = select(negative, t1, t2);
            float a = max(0.0f, max(max(lo.x, lo.y), lo.z));
            float b = min(tmax, min(min(hi.x, hi.y), hi.z));
            bool valid = and(child[k] != 0xFFFFFFFFu, !or(isnan(tmax), or(all(isnan(lo)), all(isnan(hi)))));
            bool hit = and(valid, spec ? a <= b : a <= b * grow);
            tn[k] = hit ? a : asfloat(0x7F800000u);
            id[k] = hit ? child[k] : 0xFFFFFFFFu;
        }
        if ((box_info & 0x100u) != 0u) {
            uint2 pairs[5] = { uint2(0, 2), uint2(1, 3), uint2(0, 1), uint2(2, 3), uint2(1, 2) };
            [unroll] for (uint p = 0u; p < 5u; p++) {
                uint i = pairs[p].x, j = pairs[p].y;
                if (tn[j] < tn[i]) { float ft = tn[i]; tn[i] = tn[j]; tn[j] = ft; uint ui = id[i]; id[i] = id[j]; id[j] = ui; }
            }
        }
        return uint4(id[0], id[1], id[2], id[3]);
    }
    if (type <= 3u) {
        const uint3 offsets[4] = { uint3(0, 12, 24), uint3(12, 36, 24), uint3(24, 36, 48), uint3(24, 48, 0) };
        uint3 off = offsets[type];
        float3 v0 = asfloat(mem.Load3(at + off.x)), v1 = asfloat(mem.Load3(at + off.y)), v2 = asfloat(mem.Load3(at + off.z));
        float3 e1 = v1 - v0, e2 = v2 - v0, p = cross(d, e2);
        float det = dot(e1, p);
        float3 sv = o - v0, q = cross(sv, e1);
        float i = dot(sv, p), j = dot(d, q), t = dot(e2, q);
        // inside when i, j, 1 - i - j >= 0 relative to det (either winding); avoid det * det underflow/overflow
        bool hit = det > 0.0f ? (t >= 0.0f && i >= 0.0f && j >= 0.0f && i + j <= det) : (det < 0.0f && t <= 0.0f && i <= 0.0f && j <= 0.0f && i + j >= det);
        uint tid = mem.Load(at + 60u) >> (8u * type);
        // triangle return mode 0 (GDK 261000, rt-hardware-design.md, "Intersection return data"):
        // GPR2 is the node's triangle id (bytes 63:60) plus the index of the triangle tested and
        // GPR3 the hit status; a miss keeps the mode-1 miss's t and denominator, with no id and
        // no hit. `mode1` is the descriptor's triangle return mode (word 3 bit 24)
        if (spec && !mode1)
            return hit ? uint4(asuint(t), asuint(det), (tid & 0x0Fu) + type, 1u) : uint4(0x7F800000u, asuint(1.0f), 0u, 0u);
        // barycentrics back to the original vertex order: triangle id @60, per triangle I / J source
        float bc[4] = { det - i - j, i, j, det - i - j };
        uint4 res = uint4(asuint(t), asuint(det), asuint(bc[tid & 3u]), asuint(bc[(tid >> 2) & 3u]));
        if (mode1 && (any(isnan(d)) || any(isnan(inv)) || isnan(tmax) || !all(isfinite(o))))
            return uint4(0x7F800000u, asuint(1.0f), 0u, 0u);
        if (hit) return res;
        if (mode1 && det != 0.0f && all(isfinite(float4(t, det, i, j)))) {
            res.x = (res.y & 0x80000000u) | 0x7F800000u;
            return res;
        }
        return uint4(0x7F800000u, asuint(1.0f), 0u, 0u);
    }
    return uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
}
"#;

// xsemu: from xcl-dev/xcl nvidia-dev 9b455a1a,67a08dbe crates/xcl/src/gpu/recomp/emit.rs
/// `xcl_x_lw` bits: LDS written, LDS read since the halves last met.
pub(crate) const LDS_WROTE: u32 = 1;
pub(crate) const LDS_READ: u32 = 2;

/// Split wave64: how the LDS instruction `name` (lower case) keeps the console wave's order of
/// LDS accesses across its halves (`xcl_x_lw`): (the bits after which it meets the other half
/// first, the bits it sets). A load waits for the other half's earlier writes, a store for its
/// earlier reads (on the console every lane reads before any lane of a later instruction
/// writes), an atomic (and the `src2` forms, which read LDS too) for both; the cross-lane DS
/// forms touch no LDS. A store does not wait for the other half's earlier stores.
pub(crate) fn x64_lds_order(name: &str) -> (u32, u32) {
    if matches!(name, "ds_swizzle_b32" | "ds_bpermute_b32" | "ds_permute_b32" | "ds_nop") || !name.starts_with("ds_") {
        (0, 0)
    } else if name.starts_with("ds_read") {
        (LDS_WROTE, LDS_READ)
    } else if name.starts_with("ds_write") && !name.contains("src2") {
        (LDS_READ, LDS_WROTE)
    } else {
        (LDS_WROTE | LDS_READ, LDS_WROTE | LDS_READ)
    }
}

/// Whether the program writes LDS (`x64_lds_order`): without that its split wave64 form
/// needs no meet for the order of its LDS accesses.
pub(crate) fn writes_lds(insts: &[Decoded]) -> bool {
    insts.iter().any(|d| d.enc.name == "ENC_DS" && x64_lds_order(&d.inst.name.to_ascii_lowercase()).1 & LDS_WROTE != 0)
}

/// Whether the split wave64 form keeps the console wave's order of LDS accesses
/// (`x64_lds_order`); `XCL_X_LDS_ORDER=0` leaves it out (the translated cache's identity
/// tells the two apart).
pub(crate) fn lds_order_wanted() -> bool {
    #[cfg(test)]
    if NO_LDS_ORDER.get() {
        return false;
    }
    lds_order_for(std::env::var("XCL_X_LDS_ORDER").ok().as_deref())
}

/// `lds_order_wanted` for the value `env` of `XCL_X_LDS_ORDER`: on unless it is `0`.
pub(super) fn lds_order_for(env: Option<&str>) -> bool {
    env.map_or(true, |v| v.trim() != "0")
}

/// Split wave64 translations that kept the LDS order: the first is logged (the switch engaged),
/// then every power of ten.
fn note_lds_order() {
    static PROGRAMS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = PROGRAMS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n == 1 {
        crate::xlog_info!("[SHADER] XCL_X_LDS_ORDER: split wave64 LDS order engaged (an LDS read meets the other half after its writes, a write after its reads; XCL_X_LDS_ORDER=0 turns it off)");
    } else if 10u64.pow(n.ilog10()) == n {
        crate::xlog_info!("[SHADER] XCL_X_LDS_ORDER: {n} split wave64 translations kept the LDS order");
    }
}

#[cfg(test)]
thread_local! {
    /// tests: the NaN scrub (`XCL_NAN_SCRUB`) on this thread
    pub(super) static NAN_SCRUB: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `XCL_NAN_SCRUB=1` (off by default): a NaN or an infinity that a pixel shader exports as a
/// float colour, or stores to an image of the float class, is written as 0. One bad value that
/// reaches the title's blur, bloom or temporal upscaler spreads into black patches that stay in
/// its history. Not what the console does, so it is a switch, and part of the translation's
/// identity (`pso::translated::identity_for_layout`).
///
/// xsemu: the behaviour of trustno1-coder/VIctory-NVIDIA 77e13a974aed142f5d9f8b80d54ed6de41bfa140
/// `crates/victory-shader/src/emit/lower.rs` (`VICTORY_NAN_SCRUB`, `Lower::scrub_nan`), written
/// for this translator's HLSL. SPDX-License-Identifier: GPL-3.0-or-later. This program is free
/// software: you can redistribute it and/or modify it under the terms of the GNU General Public
/// License as published by the Free Software Foundation, either version 3 of the License, or (at
/// your option) any later version; see <https://www.gnu.org/licenses/gpl-3.0.html>.
pub(super) fn nan_scrub() -> bool {
    #[cfg(test)]
    if let Some(on) = NAN_SCRUB.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_NAN_SCRUB").is_ok_and(|v| v.trim() == "1"))
}

/// `v`, or `zero` where the bits `bits` say it is NaN or infinite (`nan_scrub`): the exponent
/// field all ones covers an infinity and every NaN of a float, with no float compare involved
/// (DXC's comparisons are IEEE-exact only under `-Gis`, and the direct DXIL backend is not DXC).
/// One `and` and one compare per value.
fn scrubbed(v: &str, bits: &str, zero: &str, what: &str) -> String {
    if !nan_scrub() {
        return v.to_string();
    }
    note_nan_scrub(what);
    format!("select(({bits} & 0x7F800000u) == 0x7F800000u, {zero}, {v})")
}

/// NaN scrubs emitted: the first is logged (the switch engaged), then every power of ten.
fn note_nan_scrub(what: &str) {
    static SCRUBS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = SCRUBS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n == 1 {
        crate::xlog_info!("[SHADER] XCL_NAN_SCRUB: NaN scrub engaged: NaN and infinite colour exports and float image stores are written as 0 (first: {what}; unset XCL_NAN_SCRUB to turn it off)");
    } else if 10u64.pow(n.ilog10()) == n {
        crate::xlog_info!("[SHADER] XCL_NAN_SCRUB: {n} NaN scrubs emitted");
    }
}

/// `XCL_RT_MISS_SHAPE` (`recomp::rt_miss_shape`): the first miss written with the console's values
/// is logged (the switch engaged).
fn miss_shape_engaged(what: &str) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        crate::xlog_info!("[SHADER] XCL_RT_MISS_SHAPE: a miss writes the console's values, t = +infinity with its denominator 1 and zero for a triangle's id and barycentrics, 0xFFFFFFFF for a node that answers with its children (first: {what}; unset XCL_RT_MISS_SHAPE to turn it off)")
    });
}

/// `PRELUDE_X64` continued for a program that keeps the LDS order (`x64_lds_order`).
const PRELUDE_X64_LDS_ORDER: &str = "static uint xcl_x_lw = 0u; // LDS written (1) / read (2) since the halves last met: a read meets first after a write, a write after a read\n";

/// The step both meets start with, after which the LDS order's flag is cleared (before any
/// return: a meet without a partner half clears it too).
const X64_MEET_STEP: &str = "    xcl_xp = xcl_xp ^ XCL_X_SLOT;\n";

/// A console wave64 as two hardware wave32 halves of one thread group (docs/wave64-on-wave32.md):
/// per-lane code is unchanged, and the halves meet ("exchange") wherever a value has to be
/// the whole wave's – masks, lane reads, coherent scalar loads – so both hold the same SGPRs
/// and take the same branches. Follows `PRELUDE` (`lane_id`, `xcl_half`); the emitter
/// defines `XCL_X_SLOT` (words per exchange), `XCL_X_SPIN`, `XCL_X_PAIR` and the storage `XCL_XS(i)` /
/// `XCL_XC(i)` before it.
const PRELUDE_X64: &str = r#"
// console wave in the group; exchanges so far (the same in both halves; counted by the
// arrival-counter meet); lanes of the other half (0: it does not exist – nothing to exchange with)
static uint xcl_cw = 0u;
static uint xcl_xk = 0u;
static uint xcl_xn = 0u;
// the other half did not arrive in time (a desynchronised pair): no more exchanges, the
// wave finishes with its own half's values instead of hanging the GPU
static bool xcl_x_dead = false;
// The console thread (index in the group) this hardware thread stands for. The threads of a
// group are interchangeable, but the console forms its waves from consecutive thread
// indices and the PC GPU need not (NVIDIA does not for 3-D groups such as 8 x 8 x 4): each
// hardware wave takes the next 32 console threads as it arrives (a partial wave the last
// ones), and the program sees those threads' ids. Also zeroes the arrival counters.
uint xcl_x_thread(uint gi) {
    if (gi == 0u) XCL_XW = 0u;
    if (gi < 2u * XCL_X_WAVES) XCL_XC(gi) = 0u;
    GroupMemoryBarrierWithGroupSync();
    uint n = WaveActiveCountBits(true);
    uint base = XCL_X_THREADS & ~31u;
    if (WaveIsFirstLane() && n == 32u) InterlockedAdd(XCL_XW, 32u, base);
    return WaveReadLaneFirst(base) + WavePrefixCountBits(true);
}
// a slot per (console wave, half, parity of the exchange): the other half can be at most one
// exchange ahead, so it never overwrites the slot being read. The parity's offset in the slot
// pair: the coming exchange's, and the one last met's (what `xcl_x_get` reads)
static uint xcl_xp = 0u;
static uint xcl_xq = 0u;
"#;

/// `PRELUDE_X64` continued, the pair form (`XCL_X_SPIN 0`): the slots and the meet at a group
/// barrier. Its `XCL_X_SPIN` arm is no longer compiled (`PRELUDE_X64_MEET_COUNTED` is what
/// programs with counted meets get); the text is kept byte for byte, so the HLSL of every
/// pair-form program – and with it the cached DXIL and driver blobs – is what it was. Drop the
/// arm with the next change that rewrites those programs anyway.
const PRELUDE_X64_MEET: &str = r#"void xcl_x_put(uint i, uint v) { XCL_XS((xcl_cw * 2u + xcl_half) * 2u * XCL_X_SLOT + xcl_xp + i) = v; }
uint xcl_x_get(uint i) { return XCL_XS((xcl_cw * 2u + (xcl_half ^ 1u)) * 2u * XCL_X_SLOT + xcl_xq + i); }
// meet the other half after `xcl_x_put`: true = its words are readable (`xcl_x_get`)
bool xcl_x_meet() {
    xcl_xq = xcl_xp;
    xcl_xp = xcl_xp ^ XCL_X_SLOT;
#if XCL_X_SPIN
    uint k = xcl_xk;
    xcl_xk = k + 1u;
    if (xcl_xn == 0u) return false;
    // several console waves per group: a group barrier would wait for the other console
    // waves too, whose control flow may differ – the pair meets through arrival counters
    // instead. Every lane fences its slot store; the wave's lane count (a wave operation:
    // all its lanes got here) goes into this half's counter in one atomic, and one lane
    // waits for the other half's count (one atomic per poll), the others for its verdict.
    if (xcl_x_dead) return false;
    GroupMemoryBarrier();
    uint lanes = WaveActiveCountBits(true);
    uint ok = 1u;
    if (WaveIsFirstLane()) {
        uint o;
        InterlockedAdd(XCL_XC(xcl_cw * 2u + xcl_half), lanes, o);
        uint need = (k + 1u) * xcl_xn;
        [loop] for (uint n = 0u; ; n++) {
            uint c;
            InterlockedAdd(XCL_XC(xcl_cw * 2u + (xcl_half ^ 1u)), 0u, c);
            if ((int)(c - need) >= 0) break;
            if (n >= 1024u) { ok = 0u; break; }
        }
    }
    if (WaveReadLaneFirst(ok) == 0u) { xcl_x_dead = true; xcl_trip(1u); return false; }
    GroupMemoryBarrier();
#else
    // one console wave per group: its two halves are the whole group and reach every
    // exchange together (`XCL_X_PAIR`: both halves always have lanes)
#if !XCL_X_PAIR
    if (xcl_xn == 0u) return false;
#endif
    GroupMemoryBarrierWithGroupSync();
#endif
    return true;
}
"#;

/// `PRELUDE_X64` continued, counted meets (`XCL_X_SPIN 1`; after `PRELUDE_TICK`).
const PRELUDE_X64_MEET_COUNTED: &str = r#"// The words of a 64-bit mask that a scalar test of it reads (`Em::mask_any`): both, and this
// half's own once the other half is gone (`xcl_x_dead`) – its ballots are 0 from then on, so
// its bits in a mask saved before never clear, and a loop that runs while the mask has bits
// would spin until the loop budget is spent.
static uint xcl_x_klo = 0xFFFFFFFFu;
static uint xcl_x_khi = 0xFFFFFFFFu;
// (a half that gave up stores no more: the other one may still read the slot it met last)
void xcl_x_put(uint i, uint v) { if (!xcl_x_dead) XCL_XS((xcl_cw * 2u + xcl_half) * 2u * XCL_X_SLOT + xcl_xp + i) = v; }
uint xcl_x_get(uint i) { return XCL_XS((xcl_cw * 2u + (xcl_half ^ 1u)) * 2u * XCL_X_SLOT + xcl_xq + i); }
// meet the other half after `xcl_x_put`: true = its words are readable (`xcl_x_get`).
// Several console waves per group: a group barrier would wait for the other console waves
// too, whose control flow may differ – the pair meets through arrival counters instead.
// Every lane fences its slot store; the wave's lane count (a wave operation: all its lanes
// got here) goes into this half's counter in one atomic, and one lane waits for the other
// half's count, the others for its verdict. The wait gives up when the group's progress
// stood still for 1024 polls (`xcl_tick`: no wave runs any more, the other half will not
// come), never while a wave still works. A half that gave up says so in bit 31 of its
// counter: the other one stops meeting without a wait of its own.
bool xcl_x_meet() {
    xcl_xq = xcl_xp;
    xcl_xp = xcl_xp ^ XCL_X_SLOT;
    uint k = xcl_xk;
    xcl_xk = k + 1u;
    if (xcl_xn == 0u) return false;
    if (xcl_x_dead) return false;
    GroupMemoryBarrier();
    uint lanes = WaveActiveCountBits(true);
    uint ok = 1u;
    if (WaveIsFirstLane()) {
        uint o;
        InterlockedAdd(XCL_XC(xcl_cw * 2u + xcl_half), lanes, o);
        uint seen;
        InterlockedAdd(XCL_PROG, 1u, seen);
        seen = seen + 1u;
        uint need = (k + 1u) * xcl_xn;
        uint still = 0u;
        [loop] for (;;) {
            uint c;
            InterlockedAdd(XCL_XC(xcl_cw * 2u + (xcl_half ^ 1u)), 0u, c);
            if ((int)c < 0) { ok = 2u; break; }
            if ((int)(c - need) >= 0) break;
            uint p;
            InterlockedAdd(XCL_PROG, 0u, p);
            if (p != seen) still = 0u; else still++;
            seen = p;
            if (still >= 1024u) { ok = 0u; break; }
        }
        if (ok == 0u) InterlockedAdd(XCL_XC(xcl_cw * 2u + xcl_half), 0x80000000u, o);
    }
    ok = WaveReadLaneFirst(ok);
    if (ok != 1u) {
        xcl_x_dead = true;
        if (xcl_half != 0u) xcl_x_klo = 0u; else xcl_x_khi = 0u;
        if (ok == 0u) xcl_trip(1u);
        return false;
    }
    GroupMemoryBarrier();
    return true;
}
"#;

/// `PRELUDE_X64` continued: what the halves exchange.
const PRELUDE_X64_LANES: &str = r#"uint2 xcl_x_ballot(bool b) {
    uint m = WaveActiveBallot(b).x;
    xcl_x_put(0u, m);
    uint o = xcl_x_meet() ? xcl_x_get(0u) : 0u;
    return xcl_half != 0u ? uint2(o, m) : uint2(m, o);
}
// v_readlane / v_readfirstlane: the same lane index in both halves; the owner half's value
uint xcl_x_rla_uniform(uint v, uint l) {
    uint m = WaveReadLaneAt(v, l & 31u);
    xcl_x_put(0u, m);
    uint o = xcl_x_meet() ? xcl_x_get(0u) : 0u;
    return (l >> 5) == xcl_half ? m : o;
}
// ds_bpermute: any lane of the wave
uint xcl_x_rla_any(uint v, uint l) {
    xcl_x_put(WaveGetLaneIndex(), v);
    uint o = xcl_x_meet() ? xcl_x_get(l & 31u) : 0u;
    uint m = WaveReadLaneAt(v, l & 31u);
    return (l >> 5) == xcl_half ? m : o;
}
// a mask only ever read lane by lane (v_cndmask, carry-ins; `x64_masks`): each half's own
// word, the other half's 0 – no exchange
uint2 xcl_x_ballot_local(bool b) {
    uint m = WaveActiveBallot(b).x;
    return xcl_half != 0u ? uint2(0u, m) : uint2(m, 0u);
}
// DPP16, DPP8, ds_swizzle, v_permlane(x)16: the ISA keeps the source in the reader's half
uint xcl_x_rla_half(uint v, uint l) { return WaveReadLaneAt(v, l & 31u); }
"#;

/// The group's progress word (`Em::waits`; the emitter defines `XCL_PROG` before it).
const PRELUDE_TICK: &str = r#"
// The group's progress: a hardware wave adds one at every loop iteration, at every meet and
// barrier it reaches, and every 64 console instructions in between. After 1024 unchanged
// polls the split-wave meet gives up, but the group barrier only reports the delay.
void xcl_tick() {
    if (WaveIsFirstLane()) { uint _o; InterlockedAdd(XCL_PROG, 1u, _o); }
}
"#;

/// Console instructions between two `xcl_tick`s of straight-line code (`Em::waits`).
const TICK_EVERY: u32 = 64;

/// Early-exit-safe workgroup barrier for multi-warp Compute / Mesh `s_barrier`
/// (after `PRELUDE_TICK`; mesh barriers proven convergent use the group's own instead).
///
/// On RDNA2, `S_ENDPGM` decrements the CU's active wave count so remaining waves executing
/// `S_BARRIER` never wait for already-exited waves. On PC D3D12/NVIDIA, `GroupMemoryBarrierWithGroupSync()`
/// compiles to `bar.sync 0`, which waits for every warp in the CTA forever if any warp exits early
/// (`s_endpgm`), exhausts `xcl_budget` (`LOOP_GUARD`), or diverges after a split-wave64 desync.
///
/// `XCL_BAR_ALIVE` counts live warps (decremented once on exit); `XCL_BAR_STATE` packs
/// `(gen: 20 bits, arrived: 12 bits)`. Advancing the generation
/// atomically resets the arrival count.
///
/// An unchanged progress counter is diagnostic only. The barrier releases when every
/// still-live wave has arrived, including when a missing wave legitimately retires.
const PRELUDE_SAFE_BARRIER: &str = r#"
static bool xcl_bar_alive = true;
void xcl_s_barrier_init(uint gi) {
    if (gi == 0u) { XCL_BAR_ALIVE = 0u; XCL_BAR_STATE = 0u; XCL_PROG = 0u; }
    GroupMemoryBarrierWithGroupSync();
    if (WaveIsFirstLane()) { uint _o; InterlockedAdd(XCL_BAR_ALIVE, 1u, _o); }
    GroupMemoryBarrierWithGroupSync();
}
void xcl_s_barrier_exit() {
    if (xcl_bar_alive) {
        xcl_bar_alive = false;
        uint _act = WaveActiveCountBits(true);
        if (WaveIsFirstLane() && _act != 0u) {
            uint _o;
            InterlockedAdd(XCL_BAR_ALIVE, 0xFFFFFFFFu, _o);
            InterlockedAdd(XCL_PROG, 1u, _o);
        }
    }
}
void xcl_s_barrier() {
    GroupMemoryBarrier();
    uint _lanes = WaveActiveCountBits(true);
    bool _leader = WaveIsFirstLane() && _lanes != 0u;
    uint _old = 0u, _seen = 0u;
    if (_leader) {
        InterlockedAdd(XCL_BAR_STATE, 1u, _old);
        InterlockedAdd(XCL_PROG, 1u, _seen);
        _seen = _seen + 1u;
    }
    uint _gen = WaveReadLaneFirst(_old) >> 12;
    uint _next = (_gen + 1u) << 12;
    uint _still = 0u;
    [loop] while (true) {
        uint _released = 0u;
        if (_leader) {
            uint _s;
            InterlockedAdd(XCL_BAR_STATE, 0u, _s);
            if ((_s >> 12) != _gen) {
                _released = 1u;
            } else {
                uint _alive;
                InterlockedAdd(XCL_BAR_ALIVE, 0u, _alive);
                if ((_s & 0xFFFu) == _alive) {
                    uint _orig;
                    InterlockedCompareExchange(XCL_BAR_STATE, _s, _next, _orig);
                    _released = uint(_orig == _s);
                }
                if (_released == 0u) {
                    uint _p;
                    InterlockedAdd(XCL_PROG, 0u, _p);
                    if (_p != _seen) _still = 0u; else _still++;
                    _seen = _p;
                    if (_still == 1024u) xcl_trip(2u);
                }
            }
        }
        if (WaveReadLaneFirst(_released) != 0u) break;
    }
    GroupMemoryBarrier();
}
"#;

const PRELUDE_START: &str = r#"
static uint lane_id;
// loop iterations a lane may run (`LOOP_GUARD`; the translation's `loop_guard`)
static uint xcl_budget = XCL_LOOP_GUARD;
"#;

/// `PRELUDE_START` of a program with region budgets (`LoopBudget::Regions`).
pub(super) const PRELUDE_START_REGIONS: &str = r#"
static uint lane_id;
// loop iterations a lane may still run in the loop region it is in (`LOOP_GUARD`), and in all
// the regions after it (`LOOP_REGION_ENTER`; the translation's `loop_budget`)
static uint xcl_budget = 0u;
static uint xcl_btotal = XCL_LOOP_TOTAL;
"#;

const PRELUDE_TRIP_COUNTERS: &str = r#"// a guard gave up in this lane (0: the loop budget, 1: a wave64 meet, 2: a barrier, 3: a
// compare-exchange loop): once per kind, one more in the counter XCL reads back
// (io[IO_TRIP_AT] = 460: its place in memory window io[IO_TRIP_WINDOW] = 464, whose view is
// at io[IO_MEM_VIEWS] = 452 + that window)
static uint xcl_tripped = 0u;
void xcl_trip(uint k) {
#ifdef XCL_PIXEL
#else
    if (((xcl_tripped >> k) & 1u) != 0u) return;
    xcl_tripped = xcl_tripped | (1u << k);
    uint at = io.Load(460u);
    if (at != 0u) { RWByteAddressBuffer xcl_tb = ResourceDescriptorHeap[io.Load(452u) + io.Load(464u)]; uint o; xcl_tb.InterlockedAdd(at + 4u * k, 1u, o); }
#endif
}
"#;

pub(super) const PRELUDE: &str = r#"// the high half of a 32 x 32-bit product, from 16-bit parts: DXC turns
// `(uint)(((uint64_t)a * b) >> 32) != 0` (the console's integer division code) into
// umul.with.overflow, which DXIL does not allow (validation fails)
uint mul_hi_u32(uint a, uint b) {
    uint al = a & 0xFFFFu, ah = a >> 16, bl = b & 0xFFFFu, bh = b >> 16;
    uint lh = al * bh, hl = ah * bl;
    uint mid = ((al * bl) >> 16) + (lh & 0xFFFFu) + (hl & 0xFFFFu);
    return ah * bh + (lh >> 16) + (hl >> 16) + (mid >> 16);
}
// wave32 program in a 64-lane hardware wave: each half is its own wave (xcl_half = 0 / 1)
static bool xcl_w32 = false;
static uint xcl_half = 0u;
bool lanebit(uint lo, uint hi) { return ((select(lane_id < 32u, lo, hi) >> (lane_id & 31u)) & 1u) != 0u; }
uint2 ballot(bool b) {
    uint4 m = WaveActiveBallot(b);
    return uint2(select(and(xcl_w32, xcl_half != 0u), m.y, m.x), select(xcl_w32, 0u, m.y));
}
uint rla(uint v, uint l) {
    uint target = l + 32u * xcl_half;
    bool in_range = target < WaveGetLaneCount();
    uint lane = WaveGetLaneIndex();
    uint h = select(in_range, target, 0u);
    uint w = WaveReadLaneAt(v, h);
#ifdef XCL_PIXEL
    // A lane of the reader's own quad through a quad read: those see helper lanes (wave reads
    // do not before SM 6.7), and the console's derivatives (DPP quad_perm, ds_swizzle) read the
    // helper pixels of a quad a primitive's edge splits.
    uint q0 = QuadReadLaneAt(v, 0u), q1 = QuadReadLaneAt(v, 1u), q2 = QuadReadLaneAt(v, 2u), q3 = QuadReadLaneAt(v, 3u);
    uint q = select((l & 2u) != 0u, select((l & 1u) != 0u, q3, q2), select((l & 1u) != 0u, q1, q0));
    // A helper lane of another quad: after s_wqm the console's v_readfirstlane often picks
    // one (the first lane of EXEC on a primitive's edge), and a wave read of it is undefined
    // here (0 in practice: every other quad of the wave got the wrong value, e.g. a shader's
    // draw type, and took the wrong branch). Its own quad sees it through a quad read; the
    // reader takes that from a live lane of the same quad.
    uint4 xcl_lv = WaveActiveBallot(true);
    uint nib = (xcl_lv[min(h >> 5, 3u)] >> (h & 28u)) & 15u;
    uint src = select(nib != 0u, (h & ~3u) + firstbitlow(nib), lane);
    uint r0 = WaveReadLaneAt(q0, src), r1 = WaveReadLaneAt(q1, src), r2 = WaveReadLaneAt(q2, src), r3 = WaveReadLaneAt(q3, src);
    uint r = select((l & 2u) != 0u, select((l & 1u) != 0u, r3, r2), select((l & 1u) != 0u, r1, r0));
    w = select(and(nib != 0u, ((nib >> (h & 3u)) & 1u) == 0u), r, w);
    w = select((l >> 2) == (lane_id >> 2), q, w);
#endif
    return select(in_range, w, 0u);
}
bool lanebit_at(uint lo, uint hi, uint l) { return ((select(l < 32u, lo, hi) >> (l & 31u)) & 1u) != 0u; }
uint sdwa_sel(uint x, uint sel, bool sext) {
    if (sel >= 6u) return x;
    uint sh = select(sel < 4u, 8u * sel, 16u * (sel - 4u)); uint w = select(sel < 4u, 8u, 16u);
    uint v = (x >> sh) & ((1u << w) - 1u);
    return select(sext, (uint)(((int)(v << (32u - w))) >> (32u - w)), v);
}
uint sdwa_dst(uint r, uint old, uint sel, uint unused) {
    if (sel >= 6u) return r;
    uint sh = select(sel < 4u, 8u * sel, 16u * (sel - 4u)); uint w = select(sel < 4u, 8u, 16u);
    uint m = ((1u << w) - 1u) << sh; uint v = (r << sh) & m;
    if (unused == 2u) return (old & ~m) | v;
    if (unused == 1u) { uint top = sh + w; bool s = ((r >> (w - 1u)) & 1u) != 0u; return v | select(and(s, top < 32u), 0xFFFFFFFFu << top, 0u); }
    return v;
}
float cube_id(float x, float y, float z) { if (abs(z) >= abs(x) && abs(z) >= abs(y)) return z < 0.0f ? 5.0f : 4.0f; if (abs(y) >= abs(x)) return y < 0.0f ? 3.0f : 2.0f; return x < 0.0f ? 1.0f : 0.0f; }
float cube_sc(float x, float y, float z) { if (abs(z) >= abs(x) && abs(z) >= abs(y)) return z < 0.0f ? -x : x; if (abs(y) >= abs(x)) return x; return x < 0.0f ? z : -z; }
float cube_tc(float x, float y, float z) { if (abs(z) >= abs(x) && abs(z) >= abs(y)) return -y; if (abs(y) >= abs(x)) return y < 0.0f ? -z : z; return -y; }
float cube_ma(float x, float y, float z) { if (abs(z) >= abs(x) && abs(z) >= abs(y)) return 2.0f * z; if (abs(y) >= abs(x)) return 2.0f * y; return 2.0f * x; }
float3 cube_face_vector(float u, float v, float major, float face) {
    uint f = ((uint)round(face)) % 8u;
    if (f == 0u) return float3(major, -v, -u);
    if (f == 1u) return float3(-major, -v, u);
    if (f == 2u) return float3(u, major, v);
    if (f == 3u) return float3(u, -major, -v);
    if (f == 4u) return float3(u, -v, major);
    return float3(-u, -v, -major);
}
// AMD cube coordinates (sc/|2ma| + 1.5, tc/|2ma| + 1.5, face) back to a direction
float3 cube_dir(float s, float t, float face) {
    return cube_face_vector((s - 1.5f) * 2.0f, (t - 1.5f) * 2.0f, 1.0f, face);
}
// the cube of a cube array the face coordinate (face + 8 · slice) is in
float cube_slice(float face) { return (float)(((uint)round(face)) / 8u); }
uint first_lane(uint lo, uint hi) { return select(lo != 0u, firstbitlow(lo), select(hi != 0u, 32u + firstbitlow(hi), 0u)); }
uint lanemask_lt_lo() { return lane_id >= 32u ? 0xFFFFFFFFu : (lane_id == 0u ? 0u : (0xFFFFFFFFu >> (32u - lane_id))); }
uint lanemask_lt_hi() { return lane_id <= 32u ? 0u : (0xFFFFFFFFu >> (64u - lane_id)); }
uint wqm(uint m) { uint q = m | (m >> 1); q = q | (q >> 2); q &= 0x11111111u; return q * 15u; }
uint quadmask(uint x) {
    x |= x >> 1u;
    x = (x | (x >> 2u)) & 0x11111111u;
    x = (x | (x >> 3u)) & 0x03030303u;
    x = (x | (x >> 6u)) & 0x000F000Fu;
    return (x | (x >> 12u)) & 0xFFu;
}
uint bitrep16(uint x) {
    x &= 0xFFFFu;
    x = (x | (x << 8u)) & 0x00FF00FFu;
    x = (x | (x << 4u)) & 0x0F0F0F0Fu;
    x = (x | (x << 2u)) & 0x33333333u;
    x = (x | (x << 1u)) & 0x55555555u;
    return x | (x << 1u);
}
float mul_legacy(float a, float b) { return select(or(a == 0.0f, b == 0.0f), 0.0f, a * b); }
uint absd8(uint a, uint b, uint k) { uint x = (a >> k) & 0xFFu; uint y = (b >> k) & 0xFFu; return max(x, y) - min(x, y); }
uint absd16(uint a, uint b, uint k) { uint x = (a >> k) & 0xFFFFu; uint y = (b >> k) & 0xFFFFu; return max(x, y) - min(x, y); }
uint sad_u8(uint a, uint b) { return absd8(a, b, 0u) + absd8(a, b, 8u) + absd8(a, b, 16u) + absd8(a, b, 24u); }
uint msad_u8(uint a, uint b) { return select((b & 0xFFu) != 0u, absd8(a, b, 0u), 0u) + select(((b >> 8) & 0xFFu) != 0u, absd8(a, b, 8u), 0u) + select(((b >> 16) & 0xFFu) != 0u, absd8(a, b, 16u), 0u) + select((b >> 24) != 0u, absd8(a, b, 24u), 0u); }
uint pk_sad_u16(uint acc, uint sad_lo, uint sad_hi, bool sat) {
    uint lo = (acc & 0xFFFFu) + sad_lo;
    uint hi = (acc >> 16) + sad_hi;
    return select(sat, min(lo, 0xFFFFu), lo & 0xFFFFu) | (select(sat, min(hi, 0xFFFFu), hi & 0xFFFFu) << 16);
}
uint lerp8(uint a, uint b, uint c, uint k) { return ((((a >> k) & 0xFFu) + ((b >> k) & 0xFFu) + ((c >> k) & 1u)) >> 1) << k; }
uint lerp_u8(uint a, uint b, uint c) { return lerp8(a, b, c, 0u) | lerp8(a, b, c, 8u) | lerp8(a, b, c, 16u) | lerp8(a, b, c, 24u); }
// branchless saturate: Windows SDK DXC 1.7-1.9.2602 turns `select(r > 0xFFFFFFFFu, ...)`
// on a 64-bit product into forbidden `llvm.umul.with.overflow.i32` (DXIL validation fails)
uint sat_u32(uint64_t r) { return (uint)r | (0u - min((uint)(r >> 32), 1u)); }
uint sat_i32(int64_t r) { return select(r > (int64_t)0x7FFFFFFF, 0x7FFFFFFFu, select(r < -(int64_t)0x80000000u, 0x80000000u, (uint)r)); }
// select instead of `clamp(r, -32768, 32767) & 0xFFFFu`: NVIDIA's SPIR-V backend drops the
// `& 0xFFFFu` mask after `SMin(SMax(r, -32768), 32767)`, leaking sign bits into the upper half
uint sat_i16(int r) { return select(r > 32767, 0x7FFFu, select(r < -32768, 0x8000u, (uint)r & 0xFFFFu)); }
float div_fixup(float q, float d, float n) { return select(or(or(isnan(d), isnan(n)), or(d == 0.0f, or(isinf(d), isinf(n)))), n / d, q); }
float fma_legacy(float a, float b, float c) {
    precise float zero_product_sum = 0.0f + c;
    return (a == 0.0f || b == 0.0f) ? zero_product_sum : mad(a, b, c);
}
float mad_nf(float a, float b, float c) { precise float p = a * b; precise float r = p + c; return r; }
float xcl_fmin(float a, float b) {
    uint bits = asuint(a) | asuint(b);
    return asfloat(select((bits & 0x7FFFFFFFu) == 0u, bits, asuint(min(a, b))));
}
float xcl_fmax(float a, float b) {
    uint aa = asuint(a), bb = asuint(b);
    return asfloat(select(((aa | bb) & 0x7FFFFFFFu) == 0u, aa & bb, asuint(max(a, b))));
}
int xcl_atomic_order(uint a, uint b) {
    uint ax = a & 0x7fffffffu, bx = b & 0x7fffffffu;
    if (ax > 0x7f800000u || bx > 0x7f800000u) return 2;
    if (a == b || (ax | bx) == 0) return 0;
    bool an = a != ax, bn = b != bx;
    return (an != bn ? an : (an ? ax > bx : ax < bx)) ? -1 : 1;
}
int xcl_atomic_order(uint64_t a, uint64_t b) {
    uint64_t ax = a & 0x7fffffffffffffffull, bx = b & 0x7fffffffffffffffull;
    if (ax > 0x7ff0000000000000ull || bx > 0x7ff0000000000000ull) return 2;
    if (a == b || (ax | bx) == 0) return 0;
    bool an = a != ax, bn = b != bx;
    return (an != bn ? an : (an ? ax > bx : ax < bx)) ? -1 : 1;
}
// IEEE-754 binary32 -> binary16 under RDNA2 MODE[3:2]: 0 = RNE, 1 = +inf, 2 = -inf, 3 = RTZ.
uint f32_to_f16_rm(float f, uint rm) {
    uint x = asuint(f);
    uint sign = (x >> 16) & 0x8000u;
    uint ax = x & 0x7FFFFFFFu;
    if (ax >= 0x7F800000u) return sign | select(ax == 0x7F800000u, 0x7C00u, 0x7E00u | ((ax >> 13) & 0x01FFu));
    if (ax == 0u) return sign;
    bool away = or(rm == 0u, or(and(rm == 1u, sign == 0u), and(rm == 2u, sign != 0u)));
    if (ax >= 0x47800000u) return sign | select(away, 0x7C00u, 0x7BFFu);
    if (ax < 0x33800000u) {
        bool inc = select(rm == 0u, ax > 0x33000000u, or(and(rm == 1u, sign == 0u), and(rm == 2u, sign != 0u)));
        return sign | (uint)inc;
    }
    uint h, rem, half_bit;
    if (ax >= 0x38800000u) {
        h = (((ax >> 23) - 112u) << 10) | ((ax >> 13) & 0x3FFu);
        rem = ax & 0x1FFFu;
        half_bit = 0x1000u;
    } else {
        uint sh = 126u - (ax >> 23);
        uint sig = 0x00800000u | (ax & 0x007FFFFFu);
        h = sig >> sh;
        half_bit = 1u << (sh - 1u);
        rem = sig & ((1u << sh) - 1u);
    }
    bool rne_inc = or(rem > half_bit, and(rem == half_bit, (h & 1u) != 0u));
    bool dir_inc = and(rem != 0u, or(and(rm == 1u, sign == 0u), and(rm == 2u, sign != 0u)));
    bool inc = select(rm == 0u, rne_inc, dir_inc);
    return sign | (h + (uint)inc);
}
float mad_nf_f16(float a, float b, float c, uint rm) { precise float p = a * b; float p16 = f16tof32(f32_to_f16_rm(p, rm)); precise float r = p16 + c; return r; }
float med3f(float a, float b, float c) {
    float lo = min(a, b);
    if (or(or(isnan(a), isnan(b)), isnan(c))) return min(lo, c);
    return max(lo, min(max(a, b), c));
}
uint med3u(uint a, uint b, uint c) { return max(min(a, b), min(max(a, b), c)); }
int med3i(int a, int b, int c) { return max(min(a, b), min(max(a, b), c)); }
float trig_turns(float x, bool cosine) {
    if ((asuint(x) & 0x7FFFFFFFu) == 0u && !cosine) return x;
    precise float phase = x - round(x);
    if (abs(phase) == select(cosine, 0.25f, 0.5f)) return 0.0f;
    return select(cosine, cos(phase * 6.2831853f), sin(phase * 6.2831853f));
}
// x - floor(x) below 1.0 (RDNA: a NaN stays NaN and ±inf gives NaN – min() would return the
// clamp for both: HLSL min returns its non-NaN operand)
float fract_f(float x, float ceiling) {
    uint bits = asuint(x - floor(x));
    uint cap = asuint(ceiling);
    return asfloat(select(bits <= 0x3F800000u, min(bits, cap), bits));
}
uint cvt_u32(float f) { return select(or(isnan(f), f <= 0.0f), 0u, select(f >= 4294967296.0f, 0xFFFFFFFFu, (uint)f)); }
int cvt_i32(float f) { return select(isnan(f), 0, select(f <= -2147483648.0f, (int)0x80000000u, select(f >= 2147483648.0f, 0x7FFFFFFF, (int)f))); }
int i24(uint v) { return ((int)(v << 8)) >> 8; }
uint bfe_u(uint v, uint o, uint w) { o &= 31u; w &= 31u; return select(w == 0u, 0u, (v >> o) & (0xFFFFFFFFu >> ((32u - w) & 31u))); }
int bfe_i(uint v, uint o, uint w) { o &= 31u; w &= 31u; uint s = (32u - w) & 31u; return select(w == 0u, 0, ((int)(((uint)(((int)v) >> o)) << s)) >> s); }
uint sbfe_u(uint v, uint c) { uint o = c & 31u; uint w = (c >> 16) & 0x7Fu; return select(w == 0u, 0u, select(w >= 32u, v >> o, (v >> o) & (0xFFFFFFFFu >> ((32u - w) & 31u)))); }
int sbfe_i(uint v, uint c) { uint o = c & 31u; uint w = (c >> 16) & 0x7Fu; uint s = (32u - w) & 31u; return select(w == 0u, 0, select(w >= 32u, ((int)v) >> o, ((int)(((uint)(((int)v) >> o)) << s)) >> s)); }
uint ffbh_i(uint v) { uint x = select((int)v < 0, ~v, v); return select(x == 0u, 0xFFFFFFFFu, 31u - firstbithigh(x)); }
uint alignbit(uint s0, uint s1, uint s) { s &= 31u; return select(s == 0u, s1, (s1 >> s) | (s0 << ((32u - s) & 31u))); }
uint perm_b32(uint s0, uint s1, uint sel) {
    uint r = 0u;
    [unroll] for (uint i = 0u; i < 4u; i++) {
        uint k = (sel >> (8u * i)) & 0xFFu; uint b;
        if (k >= 13u) b = 0xFFu; else if (k == 12u) b = 0u;
        else if (k >= 8u) { uint s = (k == 8u) ? (s1 >> 15) : ((k == 9u) ? (s1 >> 31) : ((k == 10u) ? (s0 >> 15) : (s0 >> 31))); b = (s & 1u) != 0u ? 0xFFu : 0u; }
        else b = ((k < 4u) ? (s1 >> (8u * k)) : (s0 >> (8u * (k - 4u)))) & 0xFFu;
        r |= b << (8u * i);
    }
    return r;
}
uint f16_rtz(float f) { uint h = f32tof16(f) & 0xFFFFu; return h - (uint)and(and(!isnan(f), (h & 0x7FFFu) != 0u), abs(f16tof32(h)) > abs(f)); }
// Exact binary16 → unorm16/snorm16 (round-to-nearest-even, NaN → 0, ±Inf/≥1 → ±scale, subnormals exact).
// Avoids fp32 double-rounding (e.g. 0x3801 * 65535 = 32799.4995 → 32799, not 32800) and DXIL clamp(NaN).
uint cvt_norm_f16(uint h, uint scale) {
    if ((h & 0x7FFFu) > 0x7C00u) return 0u;
    uint exp = (h >> 10) & 0x1Fu;
    uint frac = h & 0x3FFu;
    if (exp >= 15u) return scale;
    uint m = exp == 0u ? frac : (1024u | frac);
    uint s = exp == 0u ? 24u : (25u - exp);
    uint prod = m * scale;
    uint q = prod >> s;
    uint rem = prod & ((1u << s) - 1u);
    uint half_bit = 1u << (s - 1u);
    return q + (uint)(rem > half_bit || (rem == half_bit && (q & 1u) != 0u));
}
uint cvt_norm_u16_f16(uint h) {
    if ((h & 0x8000u) != 0u) return 0u;
    return cvt_norm_f16(h, 65535u);
}
uint cvt_norm_i16_f16(uint h) {
    uint r = cvt_norm_f16(h, 32767u);
    return ((h & 0x8000u) != 0u ? (uint)(-(int)r) : r) & 0xFFFFu;
}
uint cvt_norm_f32(float f, uint scale, bool is_signed) {
    uint bits = asuint(f);
    uint mag = bits & 0x7FFFFFFFu;
    bool neg = bits != mag;
    if (mag > 0x7F800000u || (!is_signed && neg)) return 0u;
    uint q = scale;
    if (mag < 0x3F800000u) {
        uint shift = 150u - (mag >> 23u);
        if (shift >= 64u) return 0u;
        uint64_t prod = (uint64_t)((mag & 0x7FFFFFu) | 0x800000u) * (uint64_t)scale;
        q = (uint)(prod >> shift);
        uint64_t rem = prod & ((1ull << shift) - 1ull);
        uint64_t half_bit = 1ull << (shift - 1u);
        q += (uint)(rem > half_bit || (rem == half_bit && (q & 1u) != 0u));
    }
    return neg ? 0u - q : q;
}
float frexp_mant(float x) {
    float e;
    return (isinf(x) || isnan(x)) ? x : asfloat(asuint(frexp(x, e)) | (asuint(x) & 0x80000000u));
}
int frexp_exp(float x) { float e; frexp(x, e); return (isinf(x) || isnan(x)) ? 0 : (int)e; }
// Exact f32 x * 2^n on the IEEE-754 bits: handles |n| >= 127, ±0, ±inf, NaN, and subnormals
// without exp2() overflow/underflow or FTZ flushing.
float ldexp_f(float x, int n) {
    uint u = asuint(x);
    uint sign = u & 0x80000000u;
    uint exp = (u >> 23) & 0xFFu;
    uint mant = u & 0x7FFFFFu;
    if (exp == 0xFFu || (exp == 0u && mant == 0u)) return x;
    int e = (int)exp;
    if (exp == 0u) {
        uint top = firstbithigh(mant);
        mant = (mant << (23u - top)) & 0x7FFFFFu;
        e = (int)top - 22;
    }
    int eo = e + clamp(n, -500, 500);
    if (eo >= 255) return asfloat(sign | 0x7F800000u);
    if (eo >= 1) return asfloat(sign | ((uint)eo << 23) | mant);
    uint sh = (uint)(1 - eo);
    if (sh > 24u) return asfloat(sign);
    uint sig = 0x00800000u | mant;
    uint q = sig >> sh;
    uint half_bit = 1u << (sh - 1u);
    uint rem = sig & ((1u << sh) - 1u);
    bool inc = rem > half_bit || (rem == half_bit && (q & 1u) != 0u);
    return asfloat(sign | (q + (uint)inc));
}
// f64 frexp pair: input = mant * 2^exp with |mant| in [0.5, 1); denormals are normalized.
// 0/±inf/NaN: mant = input, exp = 0 (per the ISA and the amdgcn frexp intrinsics).
// Bit-exact by construction – HLSL frexp() only takes float and would narrow the input.
double frexp_mant_d(double x) {
    uint l, h; asuint(x, l, h);
    uint e = (h >> 20) & 0x7FFu;
    uint m = h & 0xFFFFFu;
    if (e == 0x7FFu || (e == 0u && (m | l) == 0u)) return x;
    uint s = h & 0x80000000u;
    if (e != 0u) return asdouble(l, s | m | 0x3FE00000u);
    uint top = m != 0u ? 32u + firstbithigh(m) : firstbithigh(l);
    uint64_t f = ((uint64_t)m << 32) | (uint64_t)l;
    uint64_t ff = (f << (52u - top)) & 0x000FFFFFFFFFFFFFull;
    return asdouble((uint)ff, s | 0x3FE00000u | (uint)(ff >> 32));
}
int frexp_exp_d(double x) {
    uint l, h; asuint(x, l, h);
    uint e = (h >> 20) & 0x7FFu;
    uint m = h & 0xFFFFFu;
    if (e == 0x7FFu || (e == 0u && (m | l) == 0u)) return 0;
    if (e != 0u) return (int)e - 1022;
    uint top = m != 0u ? 32u + firstbithigh(m) : firstbithigh(l);
    return (int)top - 1073;
}
// f64 classes from the bits. DXC narrows isinf and isnan of a double to f32, so 1e300 tested as inf.
bool isnan_d(double x) { uint l, h; asuint(x, l, h); h &= 0x7FFFFFFFu; return h > 0x7FF00000u || (h == 0x7FF00000u && l != 0u); }
bool isinf_d(double x) { uint l, h; asuint(x, l, h); return (h & 0x7FFFFFFFu) == 0x7FF00000u && l == 0u; }
// f64 rounding on the bits. An int64_t cast breaks at |x| >= 2^63, on inf and NaN, and on the
// sign of zero. |x| >= 2^52, inf and NaN are already integral, and |x| < 1 gives a zero of x's sign.
double trunc_d(double x) {
    uint l, h; asuint(x, l, h);
    uint e = (h >> 20) & 0x7FFu;
    if (e >= 1075u) return x;
    if (e < 1023u) return asdouble(0u, h & 0x80000000u);
    uint64_t bits = (((uint64_t)h << 32) | (uint64_t)l) & ~((1ull << (1075u - e)) - 1ull);
    return asdouble((uint)bits, (uint)(bits >> 32));
}
// t ± 1 only happens where |x| < 2^52, so it is exact. floor(−0) = −0 and ceil(−0.5) = −0.
double floor_d(double x) { double t = trunc_d(x); return t > x ? t - 1.0 : t; }
// no f64 negation here: -floor_d(-x) gave -0.0 for 1.5625 on an AMD driver
double ceil_d(double x) { double t = trunc_d(x); return t < x ? t + 1.0 : t; }
// x · 2^n for any n, rounded once. 2^n is built from bits in at most three steps whose
// intermediate results stay normal, as in musl's scalbn. exp2() works in f32 and ends at 2^±127.
// The steps are `precise` because DXC otherwise folds them into one product that over- or underflows.
double ldexp_d(double x, int n) {
    if (isnan_d(x) || isinf_d(x) || x == 0.0) return x;
    precise double r = x;
    n = clamp(n, -2200, 2200);
    if (n > 1023) {
        r *= asdouble(0u, 0x7FE00000u); n -= 1023;
        if (n > 1023) { r *= asdouble(0u, 0x7FE00000u); n = min(n - 1023, 1023); }
    } else if (n < -1022) {
        // 2^-1022 · 2^53, so only the last step can round into a denormal
        r *= asdouble(0u, 0x03600000u); n += 969;
        if (n < -1022) { r *= asdouble(0u, 0x03600000u); n = max(n + 969, -1022); }
    }
    r *= asdouble(0u, (uint)(n + 1023) << 20);
    return r;
}
// HLSL has no f64 sqrt, its sqrt works in f32. x is scaled by 2^-2k into [0.5, 2), its f32 root
// is refined by two Newton steps in f64, the second with an exact fma residual, and the result
// is scaled back by 2^k. Denormals and values outside the f32 range work too. The result is
// within 1 ulp of the correctly rounded root, and exact on 98.6 % of 64 000 random inputs.
// ±0, +inf and NaN return x, and x < 0 gives NaN.
double sqrt_d(double x) {
    if (isnan_d(x) || x == 0.0 || (isinf_d(x) && x > 0.0)) return x;
    if (x < 0.0) return asdouble(0u, 0x7FF80000u);
    int k = frexp_exp_d(x) >> 1;
    precise double s = ldexp_d(x, -2 * k);
    precise double y = (double)sqrt((float)s);
    y = y + (s - y * y) / (y + y);
    y = y + fma(-y, y, s) / (y + y);
    return ldexp_d(y, k);
}
double rcp_d(double x) {
    uint lo, hi; asuint(x, lo, hi);
    uint sign = hi & 0x80000000u;
    if (isnan_d(x)) return x;
    if (isinf_d(x)) return asdouble(0u, sign);
    if (((hi & 0x7FFFFFFFu) | lo) == 0u) return asdouble(0u, sign | 0x7FF00000u);
    precise double reciprocal = 1.0 / frexp_mant_d(x);
    return ldexp_d(reciprocal, -frexp_exp_d(x));
}
// ±inf gives NaN, and NaN gives x
double fract_d(double x) {
    if (isnan_d(x)) return x;
    if (isinf_d(x)) return asdouble(0u, 0x7FF80000u);
    // a zero result is +0, as x - floor(x) gives in IEEE. With the inline constant 0, an AMD
    // driver ran 0.0 - floor_d(0.0) as a negation and gave -0.
    double f = x - floor_d(x);
    return f == 0.0 ? asdouble(0u, 0u) : min(f, asdouble(0xFFFFFFFFu, 0x3FEFFFFFu));
}
double round_ne_d(double x) {
    uint l, h; asuint(x, l, h);
    uint sign = h & 0x80000000u;
    uint e = (h >> 20) & 0x7FFu;
    uint64_t mag = ((uint64_t)(h & 0x7FFFFFFFu) << 32) | (uint64_t)l;
    if (e == 0x7FFu || e >= 1075u) return x;
    if (e < 1022u) return asdouble(0u, sign);
    if (e == 1022u) {
        bool above_half = (mag & 0x000FFFFFFFFFFFFFull) != 0ull;
        return above_half ? asdouble(0u, sign | 0x3FF00000u) : asdouble(0u, sign);
    }
    uint shift = 1075u - e;
    uint64_t mask = (1ull << shift) - 1ull;
    uint64_t half = 1ull << (shift - 1u);
    uint64_t fraction = mag & mask;
    uint64_t whole = mag & ~mask;
    if (fraction > half || (fraction == half && ((whole >> shift) & 1ull) != 0ull)) whole += 1ull << shift;
    return asdouble((uint)whole, sign | (uint)(whole >> 32));
}
uint dot4_u8(uint a, uint b, uint c) { uint r = c; [unroll] for (uint i = 0u; i < 32u; i += 8u) r += ((a >> i) & 0xFFu) * ((b >> i) & 0xFFu); return r; }
uint dot4_i8(uint a, uint b, uint c) { int r = (int)c; [unroll] for (uint i = 0u; i < 32u; i += 8u) r += (((int)(a << (24u - i))) >> 24) * (((int)(b << (24u - i))) >> 24); return (uint)r; }
uint dot8_u4(uint a, uint b, uint c) { uint r = c; [unroll] for (uint i = 0u; i < 32u; i += 4u) r += ((a >> i) & 0xFu) * ((b >> i) & 0xFu); return r; }
uint dot8_i4(uint a, uint b, uint c) { int r = (int)c; [unroll] for (uint i = 0u; i < 32u; i += 4u) r += (((int)(a << (28u - i))) >> 28) * (((int)(b << (28u - i))) >> 28); return (uint)r; }
uint fclass16(uint h) {
    uint e = (h >> 10) & 0x1Fu; uint m = h & 0x3FFu; bool n = (h & 0x8000u) != 0u;
    if (e == 0x1Fu) return m != 0u ? (((m & 0x200u) != 0u) ? 1u : 0u) : (n ? 2u : 9u);
    if (e == 0u) return m == 0u ? (n ? 5u : 6u) : (n ? 4u : 7u);
    return n ? 3u : 8u;
}
uint fclass(float f) {
    uint u = asuint(f); uint e = (u >> 23) & 0xFFu; uint m = u & 0x7FFFFFu; bool n = (u >> 31) != 0u;
    if (e == 0xFFu) return m != 0u ? (((m & 0x400000u) != 0u) ? 1u : 0u) : (n ? 2u : 9u);
    if (e == 0u) return m == 0u ? (n ? 5u : 6u) : (n ? 4u : 7u);
    return n ? 3u : 8u;
}
uint fclass64(double f) {
    uint l, h; asuint(f, l, h);
    uint e = (h >> 20) & 0x7FFu; uint m = (h & 0xFFFFFu) | l; bool n = (h >> 31) != 0u;
    if (e == 0x7FFu) return m != 0u ? (((h & 0x80000u) != 0u) ? 1u : 0u) : (n ? 2u : 9u);
    if (e == 0u) return m == 0u ? (n ? 5u : 6u) : (n ? 4u : 7u);
    return n ? 3u : 8u;
}
"#;

#[cfg(test)]
mod barrier_uniformity_tests {
    use super::*;

    /// The decision, exhaustively: a group barrier is the group's own only where no branch spans
    /// it, the early-exit-safe form where the prelude carries one, and otherwise refused – never
    /// written unproven, which hangs the GPU instead of slowing it down.
    #[test]
    fn a_group_barrier_is_written_only_where_every_wave_reaches_it() {
        assert_eq!(barrier_form(true, false, true), Barrier::Group);
        assert_eq!(barrier_form(true, true, true), Barrier::Group);
        assert_eq!(barrier_form(false, true, true), Barrier::Safe);
        assert_eq!(barrier_form(false, false, true), Barrier::Refused);
        assert_eq!(barrier_form(false, true, false), Barrier::Safe);
        assert_eq!(barrier_form(false, false, false), Barrier::Group, "XCL_BARRIER_UNIFORMITY=0 is the way back to the unproven form");
    }

    /// What makes a barrier unprovable is a branch edge over it, a barrier at or after the first
    /// s_endpgm, or an indirect branch anywhere; nothing else does.
    #[test]
    fn a_branch_over_the_barrier_is_what_makes_it_unprovable() {
        let mut em = Em::new(Options::default());
        assert!(em.group_sync_converges(0x20), "no branch recorded: the barrier is on the only path");
        em.group_sync_edges = vec![(0x10, 0x30)];
        assert!(!em.group_sync_converges(0x20), "a branch from 0x10 to 0x30 spans 0x20");
        assert!(em.group_sync_converges(0x40), "and not 0x40, past it");
        em.group_sync_edges.clear();
        em.group_sync_end = Some(0x20);
        assert!(!em.group_sync_converges(0x20), "a barrier at the first s_endpgm or after it may not be reached at all");
        em.group_sync_end = None;
        em.group_sync_indirect = true;
        assert!(!em.group_sync_converges(0x40), "an indirect branch says nothing about where a wave goes");
    }
}
