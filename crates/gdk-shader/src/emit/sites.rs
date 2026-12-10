//! Host ray queries in place of inlined RDNA2 BVH traversal walks using
//! `sites/table.rs` (gated behind `MACBOX_METAL_HW_RT_SHADERS=1`).

#![allow(dead_code)]

use std::sync::OnceLock;

use crate::gfx10::{Encoding, Fields, Instruction};
use crate::ir::{Block, EXEC, Exit, Inst, Program, Reg};
use crate::ShaderError;

/// Whether `RayQuery` site substitution is enabled (`MACBOX_METAL_HW_RT=1` and
/// `MACBOX_METAL_HW_RT_SHADERS=1`).
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let env_on = |k: &str| {
            std::env::var(k)
                .ok()
                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        };
        env_on("MACBOX_METAL_HW_RT") && env_on("MACBOX_METAL_HW_RT_SHADERS")
    })
}

/// Whether all 25 candidate-body sites are lowered as single-call opaque
/// hardware `RayQuery` (`MACBOX_METAL_HW_RT_ALL=1`).
pub fn all_sites_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("MACBOX_METAL_HW_RT_ALL")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    })
}

/// Whether candidate-body (`Proceed()` alpha-test) `RayQuery` substitution is
/// enabled (`MACBOX_METAL_HW_RT_CANDIDATES=1`). Disabled by default on Apple
/// Silicon where `metal-shaderconverter` `Proceed()` loops are slower than
/// software BVH traversal.
pub fn candidates_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("MACBOX_METAL_HW_RT_CANDIDATES")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    })
}

/// Optional bitmask of `TABLE` shader entries enabled for hardware `RayQuery`
/// substitution (`MACBOX_METAL_HW_RT_MASK`, hex `0x...` or decimal; default all).
pub fn shader_mask() -> u64 {
    static MASK: OnceLock<u64> = OnceLock::new();
    *MASK.get_or_init(|| {
        let Some(v) = std::env::var("MACBOX_METAL_HW_RT_MASK").ok() else {
            return u64::MAX;
        };
        let s = v.trim();
        if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
            u64::from_str_radix(hex, 16).unwrap_or(u64::MAX)
        } else {
            s.parse::<u64>().unwrap_or(u64::MAX)
        }
    })
}

/// D3D12 ray flags.
const FORCE_OPAQUE: u32 = 0x1;
const FORCE_NON_OPAQUE: u32 = 0x2;
const ACCEPT_FIRST_HIT_AND_END_SEARCH: u32 = 0x4;
const CULL_BACK_FACING_TRIANGLES: u32 = 0x10;
const CULL_FRONT_FACING_TRIANGLES: u32 = 0x20;

/// Spare VGPR layout per candidate-body site:
/// - `0`: `PROCEED` flag
/// - `1..=5`: `CANDIDATE_FIELDS` (5 dwords)
/// - `6..=10`: `COMMITTED_FIELDS` (5 dwords)
pub(crate) const PROCEED: u8 = 0;
pub(crate) const CANDIDATE_FIELDS: u8 = 1;
pub(crate) const COMMITTED_FIELDS: u8 = 6;
pub(crate) const FIELD_SLOTS: u8 = 5;
pub(crate) const SPARES: u8 = 11;

/// What a register holds after X (committed hit) or at C (candidate).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Meaning {
    Hit,
    Instance,
    Zero,
    CommittedTOrEntry,
    T,
    HitKind,
    BaryI,
    BaryJ,
}

impl Meaning {
    fn reads_entry(self) -> bool {
        matches!(
            self,
            Meaning::CommittedTOrEntry | Meaning::HitKind | Meaning::BaryI | Meaning::BaryJ
        )
    }
}

/// A field loaded from a hit's instance or triangle node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum Field {
    InstanceId,
    Contribution,
    Base,
    InstanceIndex,
    Geometry,
    Primitive,
}

impl Field {
    /// Slot index `0..5` in `CANDIDATE_FIELDS` / `COMMITTED_FIELDS`, or `None` for constant 0 (`Base`).
    pub(crate) fn slot(self) -> Option<u8> {
        match self {
            Field::InstanceId => Some(0),
            Field::Contribution => Some(1),
            Field::Base => None,
            Field::InstanceIndex => Some(2),
            Field::Geometry => Some(3),
            Field::Primitive => Some(4),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Tmin {
    Const(f32),
    Reg { reg: u8, test: usize },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Commit {
    Eq(u32),
    Ne(u32),
}

pub(crate) struct Body {
    pub(crate) c: usize,
    pub(crate) j: usize,
    pub(crate) decision: u8,
    pub(crate) commit: Commit,
    pub(crate) candidates: &'static [(u8, Meaning)],
    pub(crate) loads: &'static [(usize, Field)],
}

pub(crate) struct Site {
    pub(crate) entry: usize,
    pub(crate) exit: usize,
    pub(crate) test: usize,
    pub(crate) bottom: Option<usize>,
    pub(crate) ray: [u8; 7],
    pub(crate) view: usize,
    pub(crate) roots: &'static [usize],
    pub(crate) flags: u32,
    pub(crate) mask: u32,
    pub(crate) tmin: Tmin,
    pub(crate) outputs: &'static [(u8, Meaning)],
    pub(crate) loads: &'static [(usize, Field)],
    pub(crate) body: Option<Body>,
    pub(crate) pair: Option<usize>,
}

impl Site {
    pub(crate) fn needs_t(&self) -> bool {
        self.outputs
            .iter()
            .any(|&(_, m)| m == Meaning::CommittedTOrEntry)
    }
}

struct Entry {
    hash: u64,
    sites: &'static [Site],
}

const TABLE: &[Entry] = include!("sites/table.rs");

pub(crate) fn site(ordinal: u32) -> Option<&'static Site> {
    let mut n = ordinal as usize;
    for e in TABLE {
        if n < e.sites.len() {
            return Some(&e.sites[n]);
        }
        n -= e.sites.len();
    }
    None
}

/// Exact 5-bit mask of `COMMITTED_FIELDS` slots actually read after `ordinal`
/// (union of `site.loads`, its `site.pair` partner, and any site pointing to it).
pub(crate) fn committed_field_mask(ordinal: u32) -> u8 {
    let mut n = ordinal as usize;
    for e in TABLE {
        if n < e.sites.len() {
            let s = &e.sites[n];
            let mut mask = 0u8;
            let mut add = |loads: &[(usize, Field)]| {
                for &(_, f) in loads {
                    if let Some(slot) = f.slot() {
                        mask |= 1u8 << slot;
                    }
                }
            };
            add(s.loads);
            if let Some(p) = s.pair
                && let Some(ps) = e.sites.get(p)
            {
                add(ps.loads);
            }
            for other in e.sites {
                if other.pair == Some(n) {
                    add(other.loads);
                }
            }
            return mask;
        }
        n -= e.sites.len();
    }
    0
}

/// Exact 5-bit mask of `CANDIDATE_FIELDS` slots read by `body.loads`.
pub(crate) fn candidate_field_mask(body: &Body) -> u8 {
    let mut mask = 0u8;
    for &(_, f) in body.loads {
        if let Some(slot) = f.slot() {
            mask |= 1u8 << slot;
        }
    }
    mask
}

/// True when a candidate-body site is a single-block front/back-face check
/// (`body.loads` empty, `Commit::Ne(0xfe)`, no culling, no committed loads)
/// that can be replaced by two single-call opaque hardware queries (back-face
/// commit + clamped front-face side-channel) with zero `Proceed()` loop.
fn is_dual_opaque_backface(s: &Site, c_pos: (usize, usize), j_pos: (usize, usize)) -> bool {
    let Some(body) = &s.body else {
        return false;
    };
    body.loads.is_empty()
        && body.commit == Commit::Ne(0xfe)
        && s.loads.is_empty()
        && s.pair.is_none()
        && (s.flags & (CULL_BACK_FACING_TRIANGLES | CULL_FRONT_FACING_TRIANGLES)) == 0
        && c_pos.0 == j_pos.0
        && c_pos.1 <= j_pos.1
}

/// Synthetic marker magic stored in `Instruction::words[0]`.
const SYNTH_MAGIC: u32 = 0x5251_0000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    Query = 0,
    Init = 1,
    Trace = 2,
    Proceed = 3,
    Candidate = 4,
    Commit = 5,
    Committed = 6,
    DualBackface = 7,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Synthetic {
    pub(crate) kind: Kind,
    pub(crate) site: u32,
    pub(crate) spare: u8,
}

impl Synthetic {
    pub(crate) fn of(inst: &Instruction) -> Option<Self> {
        if inst.encoding == Encoding::Sopp
            && inst.words.len() == 2
            && (inst.words[0] & 0xFFFF_0000) == SYNTH_MAGIC
        {
            let kind = match inst.words[0] & 0xFF {
                0 => Kind::Query,
                1 => Kind::Init,
                2 => Kind::Trace,
                3 => Kind::Proceed,
                4 => Kind::Candidate,
                5 => Kind::Commit,
                6 => Kind::Committed,
                7 => Kind::DualBackface,
                _ => return None,
            };
            let spare = ((inst.words[0] >> 8) & 0xFF) as u8;
            Some(Self {
                kind,
                site: inst.words[1],
                spare,
            })
        } else {
            None
        }
    }

    pub(crate) fn proceed(self) -> Reg {
        Reg::V(self.spare + PROCEED)
    }

    pub(crate) fn candidate_fields(self) -> [Reg; 5] {
        std::array::from_fn(|k| Reg::V(self.spare + CANDIDATE_FIELDS + k as u8))
    }

    pub(crate) fn committed_fields(self) -> [Reg; 5] {
        std::array::from_fn(|k| Reg::V(self.spare + COMMITTED_FIELDS + k as u8))
    }

    pub(crate) fn operand_reads(self, lanes: u8) -> Vec<Reg> {
        let mut regs: Vec<Reg> = (0..lanes).map(|k| Reg::S(EXEC + k)).collect();
        let Some(s) = site(self.site) else {
            return regs;
        };
        let mut add = |r: Reg| {
            if !regs.contains(&r) {
                regs.push(r);
            }
        };
        match self.kind {
            Kind::Query | Kind::DualBackface => {
                for &r in &s.ray {
                    add(Reg::V(r));
                }
                if let Tmin::Reg { reg, .. } = s.tmin {
                    add(Reg::V(reg));
                }
                for &(r, m) in s.outputs {
                    if m.reads_entry() {
                        add(Reg::V(r));
                    }
                }
            }
            Kind::Init | Kind::Proceed | Kind::Candidate => {}
            Kind::Trace => {
                for &r in &s.ray {
                    add(Reg::V(r));
                }
                if let Tmin::Reg { reg, .. } = s.tmin {
                    add(Reg::V(reg));
                }
            }
            Kind::Commit => {
                if let Some(body) = &s.body {
                    add(Reg::V(body.decision));
                }
            }
            Kind::Committed => {
                for &(r, m) in s.outputs {
                    if m.reads_entry() {
                        add(Reg::V(r));
                    }
                }
            }
        }
        regs
    }

    fn make_inst(self, offset: usize, wave64: bool) -> Inst {
        let lanes = 1 + u8::from(wave64);
        let mut reads = self.operand_reads(lanes);
        if matches!(self.kind, Kind::Candidate | Kind::Commit) && !reads.contains(&self.proceed()) {
            reads.push(self.proceed());
        }
        let mut writes = Vec::new();
        let mut add_w = |r: Reg| {
            if !writes.contains(&r) {
                writes.push(r);
            }
            if !reads.contains(&r) {
                reads.push(r);
            }
        };
        match self.kind {
            Kind::Init => {
                for k in 0..SPARES {
                    add_w(Reg::V(self.spare + k));
                }
            }
            Kind::Query => {
                if let Some(s) = site(self.site) {
                    for &(r, _) in s.outputs {
                        add_w(Reg::V(r));
                    }
                    if committed_field_mask(self.site) != 0 {
                        for r in self.committed_fields() {
                            add_w(r);
                        }
                    }
                }
            }
            Kind::DualBackface => {
                if let Some(s) = site(self.site) {
                    for &(r, _) in s.outputs {
                        add_w(Reg::V(r));
                    }
                    if let Some(body) = &s.body {
                        for &(r, _) in body.candidates {
                            add_w(Reg::V(r));
                        }
                    }
                }
                add_w(self.proceed());
            }
            Kind::Trace => {
                add_w(self.proceed());
            }
            Kind::Commit => {}
            Kind::Proceed => {
                add_w(self.proceed());
            }
            Kind::Candidate => {
                if let Some(s) = site(self.site)
                    && let Some(body) = &s.body
                {
                    for &(r, _) in body.candidates {
                        add_w(Reg::V(r));
                    }
                    if candidate_field_mask(body) != 0 {
                        for r in self.candidate_fields() {
                            add_w(r);
                        }
                    }
                }
            }
            Kind::Committed => {
                if let Some(s) = site(self.site) {
                    for &(r, _) in s.outputs {
                        add_w(Reg::V(r));
                    }
                }
                if committed_field_mask(self.site) != 0 {
                    for r in self.committed_fields() {
                        add_w(r);
                    }
                }
            }
        }
        let tag = SYNTH_MAGIC | (u32::from(self.spare) << 8) | (self.kind as u32);
        Inst {
            machine: Instruction::synthetic(offset, Encoding::Sopp, 0, vec![tag, self.site]),
            fields: Fields::Sopp { imm: 0 },
            reads: reads.into_iter().map(|r| (r, crate::ir::NONE)).collect(),
            writes: writes.into_iter().map(|r| (r, crate::ir::NONE)).collect(),
        }
    }
}

fn hash_container(raw: &[u8]) -> u64 {
    let h = blake3::hash(raw);
    u64::from_be_bytes(h.as_bytes()[..8].try_into().expect("8 bytes"))
}

/// Returns true if `container_raw` matches an entry in the ray-query site table
/// (used by the shader cache to scope HW-RT cache keys strictly to RT shaders).
pub fn matches_container(container_raw: &[u8]) -> bool {
    let hash = hash_container(container_raw);
    TABLE.iter().any(|e| e.hash == hash)
}

fn first_ordinal(hash: u64) -> u32 {
    TABLE
        .iter()
        .take_while(|e| e.hash != hash)
        .map(|e| e.sites.len() as u32)
        .sum()
}

fn highest_vgpr(p: &Program) -> u16 {
    let mut hi = 0u16;
    for b in &p.blocks {
        for inst in &b.insts {
            for &(r, _) in inst.reads.iter().chain(&inst.writes) {
                if let Reg::V(v) = r {
                    hi = hi.max(u16::from(v) + 1);
                }
            }
        }
    }
    hi
}

/// First unused general SGPR (aligned to an even pair in wave64) for saving
/// `EXEC` across `Proceed()` / `DualBackface` narrowing, or `None` if full.
fn spare_sgpr(p: &Program) -> Option<u8> {
    let mut hi = 0u8;
    for b in &p.blocks {
        for inst in &b.insts {
            for &(r, _) in inst.reads.iter().chain(&inst.writes) {
                if let Reg::S(s) = r
                    && s < 106
                {
                    hi = hi.max(s + 1);
                }
            }
        }
    }
    if p.wave64 {
        let aligned = (hi + 1) & !1;
        (aligned + 1 < 106).then_some(aligned)
    } else {
        (hi < 106).then_some(hi)
    }
}

fn encode_save_exec(save: u8, wave64: bool) -> u32 {
    // s_mov_b64 s[save:save+1], exec (op 0x04) or s_mov_b32 s<save>, exec_lo (op 0x03)
    let op = if wave64 { 0x04u32 } else { 0x03u32 };
    0xBE80_0000 | (u32::from(save) << 16) | (op << 8) | 0x7E
}

fn encode_restore_exec(save: u8, wave64: bool) -> u32 {
    // s_mov_b64 exec, s[save:save+1] or s_mov_b32 exec_lo, s<save>
    let op = if wave64 { 0x04u32 } else { 0x03u32 };
    0xBE80_0000 | (0x7E << 16) | (op << 8) | u32::from(save)
}

fn encode_and_exec_vcc(wave64: bool) -> u32 {
    // s_and_b64 exec, exec, vcc (SOP2 op 0x0F) or s_and_b32 exec_lo, exec_lo, vcc_lo (op 0x0E)
    let op = if wave64 { 0x0Fu32 } else { 0x0Eu32 };
    0x8000_0000 | (op << 23) | (0x7E << 16) | (0x6A << 8) | 0x7E
}

fn encode_and_saveexec_vcc(save: u8, wave64: bool) -> u32 {
    // s_and_saveexec_b64 s[save:save+1], vcc (0x24) or s_and_saveexec_b32 s<save>, vcc_lo (0x3C)
    let op = if wave64 { 0x24u32 } else { 0x3Cu32 };
    0xBE80_0000 | (u32::from(save) << 16) | (op << 8) | 0x6A
}

fn encode_cbranch_execz() -> u32 {
    // s_cbranch_execz -1 (SOPP op 0x08)
    0xBF80_0000 | (0x08 << 16) | 0xFFFF
}

#[derive(Clone, Copy)]
enum LoadSrc {
    Const(u8),
    Reg(u8),
}

fn replace_load(blocks: &mut [Block], offset: usize, from: LoadSrc, wave64: bool) -> bool {
    let mut found = false;
    let src = match from {
        LoadSrc::Const(k) if k <= 64 => 128 + u32::from(k),
        LoadSrc::Reg(v) => 256 + u32::from(v),
        LoadSrc::Const(_) => return false,
    };
    for block in blocks.iter_mut() {
        for inst in block.insts.iter_mut().filter(|i| i.machine.offset == offset) {
            let word = match (inst.writes.first().map(|w| w.0), from) {
                (Some(Reg::V(dst)), _) => 0x7E00_0000 | (u32::from(dst) << 17) | (1 << 9) | src,
                (Some(Reg::S(dst)), LoadSrc::Const(_)) if dst < 106 => {
                    0xBE80_0000 | (u32::from(dst) << 16) | (3 << 8) | src
                }
                _ => continue,
            };
            let mut bytes = [0u8; 8];
            bytes[..4].copy_from_slice(&word.to_le_bytes());
            bytes[4..].copy_from_slice(&0xBF81_0000u32.to_le_bytes());
            if let Ok(decoded) = crate::gfx10::decode(&bytes)
                && let Some(mut m) = decoded.into_iter().next()
            {
                m.offset = offset;
                if let Ok(Some(new_inst)) = crate::ir::inst_of(m, wave64, 256) {
                    *inst = new_inst;
                    found = true;
                }
            }
        }
    }
    found
}

fn decode_word(word: u32, offset: usize, wave64: bool) -> Result<Inst, &'static str> {
    let mut bytes = [0u8; 8];
    bytes[..4].copy_from_slice(&word.to_le_bytes());
    bytes[4..].copy_from_slice(&0xBF81_0000u32.to_le_bytes());
    let decoded = crate::gfx10::decode(&bytes).map_err(|_| "decode synthetic")?;
    let mut m = decoded.into_iter().next().ok_or("decode empty")?;
    m.offset = offset;
    crate::ir::inst_of(m, wave64, 256)
        .map_err(|_| "inst_of synthetic")?
        .ok_or("dropped synthetic")
}

/// Substitutes listed ray-query sites (both opaque and candidate-body sites)
/// in `p` when `MACBOX_METAL_HW_RT_SHADERS=1`.
pub fn substituted(container_raw: &[u8], p: &Program) -> Option<Program> {
    if !enabled() {
        return None;
    }
    let hash = hash_container(container_raw);
    let (entry_idx, entry) = TABLE.iter().enumerate().find(|(_, e)| e.hash == hash)?;
    if entry_idx < 64 && (shader_mask() & (1u64 << entry_idx)) == 0 {
        return None;
    }
    let base_ord = first_ordinal(hash);
    let shared_spare = highest_vgpr(p);
    let exec_save = spare_sgpr(p);

    struct MatchedSite {
        ord: u32,
        site: &'static Site,
        eb: usize,
        xb: usize,
        spare: u8,
        cj: Option<((usize, usize), (usize, usize))>,
        dual_backface: bool,
    }

    let mut matched: Vec<MatchedSite> = Vec::new();
    for (idx, s) in entry.sites.iter().enumerate() {
        let Some(eb) = p.blocks.iter().position(|b| b.offset == s.entry) else {
            continue;
        };
        let Some(xb) = p.blocks.iter().position(|b| b.offset == s.exit) else {
            continue;
        };
        let has_bvh = p.blocks.iter().any(|b| {
            b.insts.iter().any(|i| {
                i.machine.offset == s.test
                    && matches!(
                        i.name(),
                        "image_bvh64_intersect_ray" | "image_bvh_intersect_ray"
                    )
            })
        });
        let has_view = p
            .blocks
            .iter()
            .any(|b| b.insts.iter().any(|i| i.machine.offset == s.view));
        if !has_bvh || !has_view {
            continue;
        }
        let ord = base_ord + idx as u32;
        let (spare, cj, dual_backface) = if let Some(body) = &s.body {
            if !all_sites_enabled() && !candidates_enabled() {
                continue;
            }
            if shared_spare + u16::from(SPARES) > 256 {
                continue;
            }
            if !candidates_enabled() {
                // Single-call opaque hardware RayQuery: skips the Proceed()
                // alpha-test callback loop while preserving all committed hit
                // outputs and field loads.
                (shared_spare as u8, None, false)
            } else {
                let find_inst = |off: usize| -> Option<(usize, usize)> {
                    let bi = p
                        .blocks
                        .iter()
                        .enumerate()
                        .filter(|(_, blk)| blk.offset <= off)
                        .max_by_key(|(_, blk)| blk.offset)
                        .map(|(bi, _)| bi)?;
                    let ii = p.blocks[bi]
                        .insts
                        .iter()
                        .position(|ins| ins.machine.offset >= off)
                        .unwrap_or(p.blocks[bi].insts.len());
                    Some((bi, ii))
                };
                let (Some(c_pos), Some(j_pos)) = (find_inst(body.c), find_inst(body.j)) else {
                    continue;
                };
                let dual = exec_save.is_some() && is_dual_opaque_backface(s, c_pos, j_pos);
                (shared_spare as u8, Some((c_pos, j_pos)), dual)
            }
        } else if committed_field_mask(ord) != 0 {
            if shared_spare + u16::from(SPARES) > 256 {
                continue;
            }
            (shared_spare as u8, None, false)
        } else {
            (0, None, false)
        };
        matched.push(MatchedSite {
            ord,
            site: s,
            eb,
            xb,
            spare,
            cj,
            dual_backface,
        });
    }
    if matched.is_empty() {
        return None;
    }

    let rebuilt = crate::ir::rebuilt(p, |blocks| {
        for ms in &matched {
            let s = ms.site;
            // Replace root-pointer header loads with constant 1.
            for &root_off in s.roots {
                let _ = replace_load(blocks, root_off, LoadSrc::Const(1), p.wave64);
            }
            if ms.dual_backface
                && let (Some(body), Some((c_pos, j_pos)), Some(save_sgpr)) = (&s.body, ms.cj, exec_save)
            {
                // Dual-opaque back-face + nearest-front-face replacement:
                // zero Proceed() loop, executes single-block body c..j at most
                // once on lanes with a closer front-face hit.
                let init_s = Synthetic {
                    kind: Kind::Init,
                    site: ms.ord,
                    spare: ms.spare,
                };
                let b0_off = blocks[0].offset;
                blocks[0].insts.insert(0, init_s.make_inst(b0_off, p.wave64));

                let n = blocks.len();
                let (body_blk, done_blk) = (n, n + 1);
                let mk_blk = |offset: usize, insts: Vec<Inst>, exit: Exit| Block {
                    offset,
                    preds: Vec::new(),
                    phis: Vec::new(),
                    insts,
                    exit,
                };
                let body_insts = blocks[c_pos.0].insts[c_pos.1..j_pos.1].to_vec();
                let dual_s = Synthetic {
                    kind: Kind::DualBackface,
                    site: ms.ord,
                    spare: ms.spare,
                };
                let flag = u32::from(ms.spare + PROCEED);
                let test = decode_word(0x7C00_0000 | (0xC5 << 17) | (flag << 9) | 128, s.entry, p.wave64)?;
                let narrow = decode_word(encode_and_saveexec_vcc(save_sgpr, p.wave64), s.entry, p.wave64)?;
                let branch = decode_word(encode_cbranch_execz(), s.entry, p.wave64)?;
                let restore = decode_word(encode_restore_exec(save_sgpr, p.wave64), s.exit, p.wave64)?;

                blocks[ms.eb].insts = vec![dual_s.make_inst(s.entry, p.wave64), test, narrow, branch];
                blocks[ms.eb].exit = Exit::Branch {
                    taken: done_blk,
                    not_taken: body_blk,
                };
                blocks.push(mk_blk(body.c, body_insts, Exit::Jump(done_blk)));
                blocks.push(mk_blk(s.exit, vec![restore], Exit::Jump(ms.xb)));
            } else if let (Some(body), Some((c_pos, j_pos))) = (&s.body, ms.cj) {
                // Insert Init at start of block 0.
                let init_s = Synthetic {
                    kind: Kind::Init,
                    site: ms.ord,
                    spare: ms.spare,
                };
                let b0_off = blocks[0].offset;
                blocks[0].insts.insert(0, init_s.make_inst(b0_off, p.wave64));

                // Rewrite committed and candidate field loads to read spare VGPRs.
                for &(o, field) in s.loads {
                    let from = field
                        .slot()
                        .map_or(LoadSrc::Const(0), |k| LoadSrc::Reg(ms.spare + COMMITTED_FIELDS + k));
                    let _ = replace_load(blocks, o, from, p.wave64);
                }
                for &(o, field) in body.loads {
                    let from = field
                        .slot()
                        .map_or(LoadSrc::Const(0), |k| LoadSrc::Reg(ms.spare + CANDIDATE_FIELDS + k));
                    let _ = replace_load(blocks, o, from, p.wave64);
                }

                let n = blocks.len();
                let (head, cand, commit, out) = (n, n + 1, n + 2, n + 3);
                let mk_blk = |offset: usize, insts: Vec<Inst>, exit: Exit| Block {
                    offset,
                    preds: Vec::new(),
                    phis: Vec::new(),
                    insts,
                    exit,
                };

                let into = if c_pos.1 == 0 {
                    c_pos.0
                } else {
                    let end = if c_pos.0 == j_pos.0 {
                        j_pos.1
                    } else {
                        blocks[c_pos.0].insts.len()
                    };
                    let tail = blocks[c_pos.0].insts[c_pos.1..end].to_vec();
                    let exit = if c_pos.0 == j_pos.0 {
                        Exit::Jump(commit)
                    } else {
                        blocks[c_pos.0].exit
                    };
                    blocks.push(mk_blk(body.c, tail, exit));
                    n + 4
                };
                if c_pos.1 == 0 || c_pos.0 != j_pos.0 {
                    blocks[j_pos.0].insts.truncate(j_pos.1);
                    blocks[j_pos.0].exit = Exit::Jump(commit);
                }

                let trace_s = Synthetic {
                    kind: Kind::Trace,
                    site: ms.ord,
                    spare: ms.spare,
                };
                let proceed_s = Synthetic {
                    kind: Kind::Proceed,
                    site: ms.ord,
                    spare: ms.spare,
                };
                let flag = u32::from(ms.spare + PROCEED);
                // v_cmp_ne_u32_e32 vcc, 0, v<flag>
                let test = decode_word(0x7C00_0000 | (0xC5 << 17) | (flag << 9) | 128, s.entry, p.wave64)?;
                let cand_s = Synthetic {
                    kind: Kind::Candidate,
                    site: ms.ord,
                    spare: ms.spare,
                };
                let commit_s = Synthetic {
                    kind: Kind::Commit,
                    site: ms.ord,
                    spare: ms.spare,
                };
                let committed_s = Synthetic {
                    kind: Kind::Committed,
                    site: ms.ord,
                    spare: ms.spare,
                };

                let (eb_insts, head_insts, out_insts) = if let Some(save_sgpr) = exec_save {
                    // Narrow EXEC monotonically across Proceed() iterations so
                    // finished lanes never execute alpha-test texture fetches
                    // or clobber side-channel registers, then restore EXEC in `out`.
                    let save = decode_word(encode_save_exec(save_sgpr, p.wave64), s.entry, p.wave64)?;
                    let narrow = decode_word(encode_and_exec_vcc(p.wave64), s.entry, p.wave64)?;
                    let branch = decode_word(encode_cbranch_execz(), s.entry, p.wave64)?;
                    let restore = decode_word(encode_restore_exec(save_sgpr, p.wave64), s.exit, p.wave64)?;
                    (
                        vec![trace_s.make_inst(s.entry, p.wave64), save],
                        vec![proceed_s.make_inst(s.entry, p.wave64), test, narrow, branch],
                        vec![restore, committed_s.make_inst(s.exit, p.wave64)],
                    )
                } else {
                    let branch = decode_word(0xBF80_0000 | (6 << 16) | 0xFFFF, s.entry, p.wave64)?;
                    (
                        vec![trace_s.make_inst(s.entry, p.wave64)],
                        vec![proceed_s.make_inst(s.entry, p.wave64), test, branch],
                        vec![committed_s.make_inst(s.exit, p.wave64)],
                    )
                };

                blocks[ms.eb].insts = eb_insts;
                blocks[ms.eb].exit = Exit::Jump(head);

                let mut added = vec![
                    mk_blk(
                        s.entry,
                        head_insts,
                        Exit::Branch {
                            taken: out,
                            not_taken: cand,
                        },
                    ),
                    mk_blk(body.c, vec![cand_s.make_inst(body.c, p.wave64)], Exit::Jump(into)),
                    mk_blk(body.j, vec![commit_s.make_inst(body.j, p.wave64)], Exit::Jump(head)),
                    mk_blk(s.exit, out_insts, Exit::Jump(ms.xb)),
                ];
                let tail: Vec<Block> = blocks.drain(n..).collect();
                blocks.append(&mut added);
                blocks.extend(tail);
            } else {
                // Single-call opaque hardware RayQuery (also handles body: Some
                // sites when MACBOX_METAL_HW_RT_CANDIDATES is not enabled).
                if committed_field_mask(ms.ord) != 0 {
                    let init_s = Synthetic {
                        kind: Kind::Init,
                        site: ms.ord,
                        spare: ms.spare,
                    };
                    let b0_off = blocks[0].offset;
                    blocks[0].insts.insert(0, init_s.make_inst(b0_off, p.wave64));
                    for &(o, field) in s.loads {
                        let from = field
                            .slot()
                            .map_or(LoadSrc::Const(0), |k| LoadSrc::Reg(ms.spare + COMMITTED_FIELDS + k));
                        let _ = replace_load(blocks, o, from, p.wave64);
                    }
                }
                let synth = Synthetic {
                    kind: Kind::Query,
                    site: ms.ord,
                    spare: ms.spare,
                };
                blocks[ms.eb].insts = vec![synth.make_inst(s.entry, p.wave64)];
                blocks[ms.eb].exit = Exit::Jump(ms.xb);
            }
        }
        // Clear blocks made unreachable so `resource::track` never sees dead BVH ops.
        let nb = blocks.len();
        let mut seen = vec![false; nb];
        let mut stack = vec![0usize];
        while let Some(u) = stack.pop() {
            if u < nb && !seen[u] {
                seen[u] = true;
                match blocks[u].exit {
                    Exit::Jump(t) => stack.push(t),
                    Exit::Branch { taken, not_taken, .. } => {
                        stack.push(taken);
                        stack.push(not_taken);
                    }
                    Exit::End | Exit::Indirect => {}
                }
            }
        }
        for (u, block) in blocks.iter_mut().enumerate() {
            if !seen[u] {
                block.insts.clear();
                block.exit = Exit::End;
            }
        }
        Ok(())
    });

    rebuilt.ok()
}

fn _check(_: ShaderError) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_synthetic_vcc_branch_words() {
        let test = decode_word(0x7C00_0000 | (0xC5 << 17) | (16 << 9) | 128, 0x100, false)
            .expect("v_cmp_ne_u32_e32 must decode");
        assert_eq!(test.name(), "v_cmp_ne_u32");
        let branch = decode_word(0xBF80_0000 | (6 << 16) | 0xFFFF, 0x100, false)
            .expect("s_cbranch_vccz must decode");
        assert_eq!(branch.name(), "s_cbranch_vccz");
    }

    #[test]
    fn decodes_synthetic_exec_narrowing_words() {
        for wave64 in [false, true] {
            let save = decode_word(encode_save_exec(24, wave64), 0x100, wave64)
                .expect("save exec must decode");
            assert_eq!(save.name(), if wave64 { "s_mov_b64" } else { "s_mov_b32" });
            let and_exec = decode_word(encode_and_exec_vcc(wave64), 0x100, wave64)
                .expect("and exec must decode");
            assert_eq!(and_exec.name(), if wave64 { "s_and_b64" } else { "s_and_b32" });
            let and_save = decode_word(encode_and_saveexec_vcc(24, wave64), 0x100, wave64)
                .expect("and_saveexec must decode");
            assert_eq!(
                and_save.name(),
                if wave64 { "s_and_saveexec_b64" } else { "s_and_saveexec_b32" }
            );
            let restore = decode_word(encode_restore_exec(24, wave64), 0x100, wave64)
                .expect("restore exec must decode");
            assert_eq!(restore.name(), if wave64 { "s_mov_b64" } else { "s_mov_b32" });
            let br = decode_word(encode_cbranch_execz(), 0x100, wave64)
                .expect("s_cbranch_execz must decode");
            assert_eq!(br.name(), "s_cbranch_execz");
        }
    }

    #[test]
    fn paired_far_sites_inherit_partner_committed_field_mask() {
        let mut ord = 0u32;
        let mut checked_paired_far = 0usize;
        let mut checked_dual_backface = 0usize;
        for entry in TABLE {
            for s in entry.sites {
                let mask = committed_field_mask(ord);
                if s.loads.is_empty() && s.pair.is_some() {
                    assert_ne!(
                        mask, 0,
                        "paired far site ord {ord} must inherit non-zero committed field mask from its pair"
                    );
                    checked_paired_far += 1;
                }
                if let Some(body) = &s.body
                    && body.loads.is_empty()
                    && body.commit == Commit::Ne(0xfe)
                {
                    assert_eq!(mask, 0, "back-face check site ord {ord} reads no committed fields");
                    checked_dual_backface += 1;
                }
                ord += 1;
            }
        }
        assert!(checked_paired_far >= 6, "expected >=6 paired far sites, found {checked_paired_far}");
        assert!(checked_dual_backface >= 4, "expected >=4 dual-backface sites, found {checked_dual_backface}");
    }
}
