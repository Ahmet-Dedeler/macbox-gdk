//! A program with some of its skips left out, so that every lane walks the
//! code they skipped (`emit::walk`, `emit::Options::halves_walk`).
//!
//! The console's compiler puts `s_cbranch_execz` around code no lane of the
//! wave is left for: an `if` body, or the rest of the program (the
//! early-out `if (!inside) return;`). The per-lane form (`structure`) turns
//! it into a branch on the lane's own bit, so the lanes outside EXEC go
//! round the code and the blocks in it are run by some lanes only. A console
//! wave64 that runs as two host waves can hand a value across its halves
//! only in a block every lane runs (`emit::lower::exchange`: the hand-over
//! needs a group barrier), so a lane mask counted inside such code got each
//! half's own answer.
//!
//! Here the branch is left out and the code goes on into the skipped
//! region: a lane outside EXEC walks it with its EXEC bit clear, as it does
//! on the console whenever some other lane of its wave is inside. Vector
//! instructions are masked by EXEC there as everywhere (the per-lane form
//! gives each a guard where reaching it no longer proves the bit), so the
//! lane changes no register and no memory; what it gains is that it arrives
//! at the region's barriers.
//!
//! Which branches ([`skip`]):
//!
//! * `s_cbranch_execz` to a block that only ends the program, and its long
//!   form for a program whose end the 16-bit branch offset does not reach,
//!   `s_cbranch_execnz` over a far jump to such a block: the early-out;
//! * `s_cbranch_execz` over a region with one way in (the branch) and one
//!   way out (the branch's target), no end of the program inside and no way
//!   back to the branch, where the target merges no scalar register or SCC
//!   that the region changed with the value from before. A lane that went
//!   round arrived there with the old scalars; now it arrives with the
//!   region's, and nothing after can tell.
//!
//! Only the skips around the blocks asked for are left out
//! ([`walked`]): every other region is still gone round, so a lane walks no
//! more than the way to the hand-overs.
//!
//! What the caller still has to check, with the lane masks of the new
//! program ([`Skip`]): that no vector instruction of a region runs in a lane
//! outside the EXEC the branch tested, and that such a lane leaves the
//! region outside EXEC. Then each lane does in the new program what it did
//! in the old one.
//!
//! The idea is hyphennn's (upstream/upstream port 578d459, `without_early_outs`
//! and `without_skips`) with upstream 4fd34fdd's far early-out; the code
//! here is new: chosen skips only, scalar join checks that follow copies and
//! SGPR spill-reloads (`s_mov_b32`/`s_mov_b64` and `v_writelane_b32`/
//! `v_readlane_b32`) while rejecting real scalar mutations, and the EXEC
//! values a caller needs for the check.

use super::*;

/// A branch [`walked`] left out.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Skip {
    /// The block that ended in it.
    pub at: usize,
    /// The blocks it went round, which every lane arriving at `at` now
    /// walks: for an early-out, all the code after it.
    pub inside: Vec<bool>,
    /// EXEC (its low dword's value in the new program) as the branch
    /// tested it.
    pub exec: Value,
    /// For a region with a join where EXEC is still read: each block of the
    /// region that leaves for the join, with EXEC at its end.
    pub leaves: Vec<(usize, Value)>,
    /// The block where the region's way out joins the code that went round
    /// it; none for an early-out (mac: `emit::walk`, whole-wave code).
    pub join: Option<usize>,
}

/// The VGPRs `inst` reads as operands: its reads without the old values of
/// the VGPRs it writes, which [`Inst::reads`] holds as well (lanes outside
/// EXEC keep them). `None` where the instruction is not one the IR keeps.
/// Mac: `emit::walk` follows what whole-wave code leaves in a register.
pub(crate) fn operand_vgprs(inst: &Inst, wave64: bool) -> Option<Vec<u8>> {
    let lanes = if wave64 { 2 } else { 1 };
    let (reads, _) = super::effects_with(
        &inst.machine,
        &inst.fields,
        inst.name(),
        lanes,
        256,
        None,
        false,
    )
    .ok()??;
    Some(
        reads
            .into_iter()
            .filter_map(|(reg, _)| match reg {
                Reg::V(v) => Some(v),
                _ => None,
            })
            .collect(),
    )
}

/// Whether block `b` only ends the program.
fn ends_program(p: &Program, b: usize) -> bool {
    p.blocks[b].exit == Exit::End
        && p.blocks[b]
            .insts
            .iter()
            .all(|i| matches!(i.fields, Fields::Sopp { .. }))
}

/// Whether block `b` is the far jump of a branch whose target the branch's
/// 16-bit offset does not reach (`s_getpc_b64`, an offset added to it,
/// `s_setpc_b64`), to a block that only ends the program.
fn far_jump_to_end(p: &Program, b: usize) -> bool {
    let block = &p.blocks[b];
    matches!(block.exit, Exit::Jump(t) if ends_program(p, t))
        && block.insts.iter().all(|i| {
            matches!(
                i.name(),
                "s_getpc_b64" | "s_add_u32" | "s_addc_u32" | "s_setpc_b64"
            )
        })
}

/// Follows scalar copies (`s_mov_b32`/`s_mov_b64`), SGPR spill-reloads
/// (`v_writelane_b32` + `v_readlane_b32` of a constant lane), and scalar phis
/// whose incoming values all resolve to one origin, returning a map `v -> origin`.
///
/// Uses a monotone flat lattice (`Top -> Origin(v) -> Bottom`) so termination
/// is guaranteed on any CFG (including loops and dead phi cycles) and two
/// scalar values with the same origin are guaranteed to hold the same bits
/// whenever both are evaluated.
fn canonical_scalars(p: &Program) -> Vec<Value> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Lat {
        Top,
        Origin(Value),
        Bottom,
    }
    fn meet(a: Lat, b: Lat) -> Lat {
        match (a, b) {
            (Lat::Top, x) | (x, Lat::Top) => x,
            (Lat::Origin(x), Lat::Origin(y)) if x == y => Lat::Origin(x),
            _ => Lat::Bottom,
        }
    }

    let mut max_id = 0u32;
    for &(_, v) in &p.inputs {
        if v != NONE {
            max_id = max_id.max(v.0);
        }
    }
    for blk in &p.blocks {
        for phi in &blk.phis {
            if phi.value != NONE {
                max_id = max_id.max(phi.value.0);
            }
        }
        for inst in &blk.insts {
            for &(_, w) in &inst.writes {
                if w != NONE {
                    max_id = max_id.max(w.0);
                }
            }
        }
    }
    let count = max_id as usize + 1;
    let mut defs: Vec<Option<(usize, usize)>> = vec![None; count];
    let mut phis: Vec<Option<(usize, usize)>> = vec![None; count];
    for (bi, blk) in p.blocks.iter().enumerate() {
        for (pi, phi) in blk.phis.iter().enumerate() {
            if let Some(slot) = phis.get_mut(phi.value.0 as usize) {
                *slot = Some((bi, pi));
            }
        }
        for (ii, inst) in blk.insts.iter().enumerate() {
            for &(_, w) in &inst.writes {
                if let Some(slot) = defs.get_mut(w.0 as usize) {
                    *slot = Some((bi, ii));
                }
            }
        }
    }

    fn spilled(
        p: &Program,
        defs: &[Option<(usize, usize)>],
        phis: &[Option<(usize, usize)>],
        v: Value,
        lane: u32,
        seen: &mut Vec<Value>,
    ) -> Result<Option<Value>, ()> {
        if let Some((b, i)) = phis.get(v.0 as usize).copied().flatten() {
            if seen.contains(&v) {
                return Ok(None);
            }
            seen.push(v);
            let mut found = None;
            for &a in &p.blocks[b].phis[i].args {
                if let Some(s) = spilled(p, defs, phis, a, lane, seen)? {
                    if found.is_some_and(|f| f != s) {
                        return Err(());
                    }
                    found = Some(s);
                }
            }
            return Ok(found);
        }
        let (b, i) = defs.get(v.0 as usize).copied().flatten().ok_or(())?;
        let inst = &p.blocks[b].insts[i];
        let Fields::Valu(w) = &inst.fields else {
            return Err(());
        };
        let (Some(Operand::Vector { reg, .. }), [value, at]) = (w.dst, &w.src[..]) else {
            return Err(());
        };
        if inst.name() != "v_writelane_b32" {
            return Err(());
        }
        if crate::resource::lane_of(*at).ok_or(())? != lane {
            return spilled(p, defs, phis, inst.read(Reg::V(reg)).ok_or(())?, lane, seen);
        }
        match *value {
            Operand::Scalar { code, .. } if code != crate::gfx10::NULL => {
                inst.read(Reg::S(code)).map(Some).ok_or(())
            }
            _ => Err(()),
        }
    }

    let mut direct: Vec<(Value, Value)> = Vec::new();
    for blk in &p.blocks {
        for inst in &blk.insts {
            match inst.name() {
                "s_mov_b32" => {
                    if let Fields::Sop {
                        dst: Some(Operand::Scalar { code: dc, dwords: 1 }),
                        src,
                        ..
                    } = &inst.fields
                        && let [Operand::Scalar { code: sc, dwords: 1 }] = src[..]
                        && *dc != crate::gfx10::NULL
                        && sc != crate::gfx10::NULL
                        && let Some(r) = inst.read(Reg::S(sc))
                        && let Some(w) = inst.write(Reg::S(*dc))
                    {
                        direct.push((w, r));
                    }
                }
                "s_mov_b64" => {
                    if let Fields::Sop {
                        dst: Some(Operand::Scalar { code: dc, dwords: 2 }),
                        src,
                        ..
                    } = &inst.fields
                        && let [Operand::Scalar { code: sc, dwords: 2 }] = src[..]
                        && *dc != crate::gfx10::NULL
                        && sc != crate::gfx10::NULL
                        && let (Some(r0), Some(r1)) = (
                            inst.read(Reg::S(sc)),
                            inst.read(Reg::S(sc + 1)),
                        )
                        && let (Some(w0), Some(w1)) = (
                            inst.write(Reg::S(*dc)),
                            inst.write(Reg::S(*dc + 1)),
                        )
                    {
                        direct.push((w0, r0));
                        direct.push((w1, r1));
                    }
                }
                "v_readlane_b32" => {
                    if let Fields::Valu(v) = &inst.fields
                        && let [Operand::Vector { reg, .. }, lane] = v.src[..]
                        && let Some(lane) = crate::resource::lane_of(lane)
                        && let Some(sp) = inst.read(Reg::V(reg))
                        && let Ok(Some(s)) = spilled(p, &defs, &phis, sp, lane, &mut Vec::new())
                        && let Some(&(_, w)) = inst.writes.first()
                    {
                        direct.push((w, s));
                    }
                }
                _ => {}
            }
        }
    }

    let scalar_phis: Vec<&Phi> = p
        .blocks
        .iter()
        .flat_map(|b| &b.phis)
        .filter(|phi| !matches!(phi.reg, Reg::V(_)))
        .collect();
    // Non-copy, non-phi values are their own fixed origins; copies and scalar
    // phis start at Top and descend monotonically toward Origin(v) or Bottom.
    let mut lat: Vec<Lat> = (0..count as u32).map(|i| Lat::Origin(Value(i))).collect();
    for &(w, _) in &direct {
        if let Some(slot) = lat.get_mut(w.0 as usize) {
            *slot = Lat::Top;
        }
    }
    for phi in &scalar_phis {
        if let Some(slot) = lat.get_mut(phi.value.0 as usize) {
            *slot = Lat::Top;
        }
    }
    let lat_of = |lat: &[Lat], v: Value| -> Lat {
        lat.get(v.0 as usize).copied().unwrap_or(Lat::Bottom)
    };
    let mut changed = true;
    while changed {
        changed = false;
        for &(w, src) in &direct {
            let next = meet(lat_of(&lat, w), lat_of(&lat, src));
            if let Some(slot) = lat.get_mut(w.0 as usize)
                && *slot != next
            {
                *slot = next;
                changed = true;
            }
        }
        for phi in &scalar_phis {
            let mut next = lat_of(&lat, phi.value);
            for &a in &phi.args {
                next = meet(next, lat_of(&lat, a));
                if next == Lat::Bottom {
                    break;
                }
            }
            if let Some(slot) = lat.get_mut(phi.value.0 as usize)
                && *slot != next
            {
                *slot = next;
                changed = true;
            }
        }
    }
    lat.into_iter()
        .enumerate()
        .map(|(i, l)| match l {
            Lat::Origin(v) => v,
            Lat::Top | Lat::Bottom => Value(i as u32),
        })
        .collect()
}

/// The skip block `b` ends in, if it is one that can be left out (the
/// module notes): where the code goes on, the region, and the region's join
/// (none for an early-out).
pub(crate) fn skip(p: &Program, b: usize) -> Option<(usize, Vec<bool>, Option<usize>)> {
    let mut canon = None;
    skip_with_canon(p, b, &mut canon)
}

fn skip_with_canon(
    p: &Program,
    b: usize,
    canon: &mut Option<Vec<Value>>,
) -> Option<(usize, Vec<bool>, Option<usize>)> {
    let Exit::Branch { taken, not_taken } = p.blocks[b].exit else {
        return None;
    };
    let (next, join) = match p.blocks[b].insts.last()?.name() {
        "s_cbranch_execz" if ends_program(p, taken) => (not_taken, None),
        "s_cbranch_execnz" if far_jump_to_end(p, not_taken) => (taken, None),
        "s_cbranch_execz" => (not_taken, Some(taken)),
        _ => return None,
    };
    let mut inside = vec![false; p.blocks.len()];
    let mut stack = vec![next];
    while let Some(x) = stack.pop() {
        if Some(x) == join || inside[x] {
            continue;
        }
        if ends_program(p, x) {
            if join.is_some() {
                return None; // the region ends the program
            }
            continue;
        }
        if x == b {
            return None; // a way back to the branch
        }
        inside[x] = true;
        match p.blocks[x].exit {
            Exit::Indirect => return None,
            Exit::End if join.is_some() => return None,
            exit => stack.extend(exit.successors()),
        }
    }
    let Some(j) = join else {
        return Some((next, inside, None));
    };
    // One way in.
    let side = |x: usize| p.blocks[x].preds.iter().any(|&q| q != b && !inside[q]);
    if (0..inside.len()).any(|x| inside[x] && side(x)) {
        return None;
    }
    // The join merges no scalar the region changed (allowing register copies
    // and SGPR spill-reloads that restore the exact value from before `b`).
    let join = &p.blocks[j];
    for phi in &join.phis {
        let scalar = match phi.reg {
            Reg::S(c) => c != EXEC && c != EXEC + 1,
            Reg::Scc => true,
            Reg::V(_) => false,
        };
        if !scalar {
            continue;
        }
        let args = || join.preds.iter().zip(&phi.args);
        let before: Vec<Value> = args().filter(|a| *a.0 == b).map(|a| *a.1).collect();
        if args().any(|(q, a)| inside[*q] && !before.contains(a)) {
            let c = canon.get_or_insert_with(|| canonical_scalars(p));
            let lookup = |v: Value| c.get(v.0 as usize).copied().unwrap_or(v);
            let before_c: Vec<Value> = before.iter().map(|&v| lookup(v)).collect();
            if args().any(|(q, a)| inside[*q] && !before_c.contains(&lookup(*a))) {
                return None;
            }
        }
    }
    Some((next, inside, Some(j)))
}

/// `p` without the skips ([`skip`]) that go round a block of `wanted`, and
/// those skips; `None` if there is none, or the control flow that is left
/// would need blocks copied.
pub(crate) fn walked(p: &Program, wanted: &[bool]) -> Option<(Program, Vec<Skip>)> {
    let open: Vec<bool> = (0..p.blocks.len())
        .map(|b| {
            skip(p, b)
                .is_some_and(|(_, inside, _)| inside.iter().zip(wanted).any(|(i, w)| *i && *w))
        })
        .collect();
    walked_blocks(p, &open)
}

/// `p` with only the skips at blocks where `open[b]` holds left out; `None` if
/// none is opened or the resulting CFG would require block duplication.
pub(crate) fn walked_blocks(p: &Program, open: &[bool]) -> Option<(Program, Vec<Skip>)> {
    let n = p.blocks.len();
    let mut blocks = p.blocks.clone();
    let mut left = Vec::new();
    let mut canon = None;
    for (b, block) in blocks.iter_mut().enumerate() {
        if open.get(b).copied().unwrap_or(false)
            && let Some((next, inside, join)) = skip_with_canon(p, b, &mut canon)
        {
            // (the branch instruction stays until its EXEC has its new name)
            block.exit = Exit::Jump(next);
            left.push((b, inside, join));
        }
    }
    if left.is_empty() {
        return None;
    }
    // What nothing reaches any more (the far jump of an early-out) is empty.
    let mut reached = vec![false; n];
    let mut stack = vec![0];
    while let Some(b) = stack.pop() {
        if !std::mem::replace(&mut reached[b], true) {
            stack.extend(blocks[b].exit.successors());
        }
    }
    for (block, _) in blocks.iter_mut().zip(&reached).filter(|(_, r)| !**r) {
        block.insts.clear();
        block.exit = Exit::End;
    }
    for block in &mut blocks {
        block.phis.clear();
    }
    link(&mut blocks);
    split_irreducible(&mut blocks).ok()?;
    if blocks.len() != n {
        return None;
    }
    let mut q = rename(blocks, p.wave64);
    // The lanes a dispatch counted in threads launches stay what they were.
    q.thread_counts = p.thread_counts;
    let mut tested = Vec::new();
    for &(b, ..) in &left {
        tested.push(q.blocks[b].insts.pop()?.read(Reg::S(EXEC))?);
    }
    let order = reverse_postorder(&q.blocks);
    let (live_in, _) = liveness(&q.blocks, &order);
    let mut skips = Vec::new();
    for ((at, inside, join), exec) in left.into_iter().zip(tested) {
        let mut leaves = Vec::new();
        if let Some(j) = join
            && contains(&live_in[j], Reg::S(EXEC))
        {
            for &x in q.blocks[j].preds.iter().filter(|x| inside[**x]) {
                leaves.push((x, exec_at_end(&q, x)?));
            }
        }
        skips.push(Skip {
            at,
            inside,
            exec,
            leaves,
            join,
        });
    }
    Some((q, skips))
}

/// Builds a [`Skip`] descriptor for an **unflattened** skip branch at `at`
/// still present in `p` (for group-uniform lockstep skip lowering).
pub(crate) fn kept_skip(p: &Program, at: usize) -> Option<Skip> {
    let (_, inside, join) = skip(p, at)?;
    let exec = p.blocks[at].insts.last()?.read(Reg::S(EXEC))?;
    let order = reverse_postorder(&p.blocks);
    let (live_in, _) = liveness(&p.blocks, &order);
    let mut leaves = Vec::new();
    if let Some(j) = join
        && contains(&live_in[j], Reg::S(EXEC))
    {
        for &x in p.blocks[j].preds.iter().filter(|x| inside[**x]) {
            leaves.push((x, exec_at_end(p, x)?));
        }
    }
    Some(Skip {
        at,
        inside,
        exec,
        leaves,
        join,
    })
}

/// EXEC's low dword at the end of block `b`, where it is live: the block's
/// last write of it, else its join there, else what the block before it
/// left (without a join every way in brings the same value).
pub(crate) fn exec_at_end(p: &Program, mut b: usize) -> Option<Value> {
    for _ in 0..p.blocks.len() {
        let block = &p.blocks[b];
        if let Some(v) = block
            .insts
            .iter()
            .rev()
            .find_map(|i| i.write(Reg::S(EXEC)))
        {
            return Some(v);
        }
        if let Some(phi) = block.phis.iter().find(|f| f.reg == Reg::S(EXEC)) {
            return Some(phi.value);
        }
        match block.preds.first() {
            Some(&q) => b = q,
            None => return p.inputs.iter().find(|i| i.0 == Reg::S(EXEC)).map(|i| i.1),
        }
    }
    None
}

/// Names the values of `blocks` (linked, without phis) anew: the second
/// half of [`build_bounded`], which this copies so that the build itself
/// stays as it is (the test below holds the two together).
fn rename(mut blocks: Vec<Block>, wave64: bool) -> Program {
    let order = reverse_postorder(&blocks);
    let (live_in, live_out) = liveness(&blocks, &order);
    let mut values = 0u32;
    let mut new_value = || {
        values += 1;
        Value(values - 1)
    };
    let mut inputs = Vec::new();
    let mut outs: Vec<Vec<(Reg, Value)>> = vec![Vec::new(); blocks.len()];
    let mut current = [NONE; REGS];
    for &b in &order {
        current.fill(NONE);
        let block = &mut blocks[b];
        for reg in members(&live_in[b]) {
            current[index(reg)] = match block.preds[..] {
                [] => {
                    let v = new_value();
                    inputs.push((reg, v));
                    v
                }
                [p] => lookup(&outs[p], reg),
                _ => {
                    let value = new_value();
                    block.phis.push(Phi {
                        reg,
                        value,
                        args: Vec::new(),
                    });
                    value
                }
            };
        }
        for inst in &mut block.insts {
            for (reg, v) in &mut inst.reads {
                *v = current[index(*reg)];
            }
            for (reg, v) in &mut inst.writes {
                *v = new_value();
                current[index(*reg)] = *v;
            }
        }
        outs[b] = members(&live_out[b])
            .map(|reg| (reg, current[index(reg)]))
            .collect();
    }
    for block in &mut blocks {
        for phi in &mut block.phis {
            phi.args = block
                .preds
                .iter()
                .map(|&p| lookup(&outs[p], phi.reg))
                .collect();
        }
    }
    remove_trivial_phis_steps(&mut blocks, values);
    Program {
        wave64,
        blocks,
        inputs,
        thread_counts: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const S_ENDPGM: u32 = 0xBF81_0000;
    /// `s_mov_b64 s[2:3], exec`, `s_mov_b64 exec, s[2:3]`.
    const SAVE: u32 = 0xBE82_047E;
    const RESTORE: u32 = 0xBEFE_0402;
    /// `v_cmpx_ne_u32 exec, 5, v0`.
    const CMPX: u32 = 0x7DAA_0085;
    /// `s_cbranch_execz` over `n` words.
    const fn execz(n: u32) -> u32 {
        0xBF88_0000 | n
    }

    fn build_words(words: &[u32]) -> Program {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        build(&code, true, 16).unwrap()
    }

    fn all(p: &Program) -> Vec<bool> {
        vec![true; p.blocks.len()]
    }

    /// An `if` whose body writes `v1`, then the end.
    fn an_if(body: &[u32]) -> Vec<u32> {
        let mut w = vec![SAVE, CMPX, execz(body.len() as u32)];
        w.extend(body);
        w.extend([RESTORE, 0x7E04_0301, S_ENDPGM]); // v_mov_b32 v2, v1
        w
    }

    /// The copy of the renaming is the build's: a program whose values are
    /// named anew is the program.
    #[test]
    fn naming_the_values_anew_gives_the_build() {
        for words in [
            an_if(&[0x7E02_0280]),
            an_if(&[0xBE84_0380, 0x7E02_0204]),
            vec![SAVE, CMPX, execz(2), 0x7E02_0280, 0x7E04_0301, S_ENDPGM],
        ] {
            let p = build_words(&words);
            let mut blocks = p.blocks.clone();
            for b in &mut blocks {
                b.phis.clear();
            }
            assert_eq!(rename(blocks, p.wave64), p);
        }
    }

    /// An `if` is walked: its branch is gone, the body follows, and the
    /// skip names the body and the EXEC the branch tested (what `v_cmpx`
    /// wrote).
    #[test]
    fn an_if_around_a_wanted_block_is_walked() {
        let p = build_words(&an_if(&[0x7E02_0280])); // v_mov_b32 v1, 0
        assert!(matches!(p.blocks[0].exit, Exit::Branch { taken: 2, not_taken: 1 }));
        let (q, skips) = walked(&p, &all(&p)).expect("walked");
        assert_eq!(q.blocks[0].exit, Exit::Jump(1));
        assert_eq!(q.blocks[0].insts.last().unwrap().name(), "v_cmpx_ne_u32");
        assert_eq!(q.blocks[2].preds, [1]);
        assert!(q.blocks.iter().all(|b| b.phis.is_empty()));
        let [skip] = &skips[..] else {
            panic!("{skips:?}")
        };
        assert_eq!((skip.at, &skip.inside[..]), (0, &[false, true, false][..]));
        assert_eq!(
            Some(skip.exec),
            q.blocks[0].insts[1].write(Reg::S(EXEC)),
            "{q:?}"
        );
        // EXEC is restored at the join before anything reads it.
        assert!(skip.leaves.is_empty());
        // Nothing asked for inside: nothing changes.
        assert!(walked(&p, &[true, false, true]).is_none());
    }

    /// An `else` reads EXEC at the join (`s_andn2_b64 exec, s[2:3], exec`):
    /// the skip says what EXEC the body leaves with.
    #[test]
    fn a_join_that_reads_exec_is_named() {
        let p = build_words(&[
            SAVE,
            CMPX,
            execz(1),
            0x7E02_0280, // v_mov_b32 v1, 0
            0x8AFE_7E02, // s_andn2_b64 exec, s[2:3], exec
            0x7E04_0301, // v_mov_b32 v2, v1
            S_ENDPGM,
        ]);
        let (q, skips) = walked(&p, &all(&p)).expect("walked");
        assert_eq!(skips.len(), 1);
        assert_eq!(skips[0].leaves, [(1, skips[0].exec)], "{q:?}");
    }

    /// A body that sets a scalar the code after the join reads is not
    /// walked: a lane that went round it had the old one.
    #[test]
    fn a_region_that_changes_a_scalar_read_later_stays_skipped() {
        // s4 is 1 before; the body sets it to 0; v2 takes it after the join.
        let p = build_words(&[
            0xBE84_0381, // s_mov_b32 s4, 1
            SAVE,
            CMPX,
            execz(1),
            0xBE84_0380, // s_mov_b32 s4, 0
            RESTORE,
            0x7E04_0204, // v_mov_b32 v2, s4
            S_ENDPGM,
        ]);
        assert!(p.blocks[2].phis.iter().any(|f| f.reg == Reg::S(4)));
        assert!(walked(&p, &all(&p)).is_none());
        // Set and used inside only: walked.
        let p = build_words(&an_if(&[0xBE84_0380, 0x7E02_0204]));
        assert!(walked(&p, &all(&p)).is_some());
    }

    /// A body that temporarily shuffles a live SGPR into another SGPR (32-bit
    /// or 64-bit) or spills it through a VGPR lane and restores the exact
    /// original value before the join is walked.
    #[test]
    fn a_region_that_saves_and_restores_scalars_is_walked() {
        let writelane = |v: u32, s: u32, lane: u32| [0xD761_0000 | v, ((128 + lane) << 9) | s];
        let readlane = |s: u32, v: u32, lane: u32| [0xD760_0000 | s, ((128 + lane) << 9) | (256 + v)];

        // Copy save/restore via s_mov_b32 (s4 -> s6 -> s4) and s_mov_b64 (s[2:3] -> s[8:9] -> s[2:3]).
        let p = build_words(&[
            0xBE84_0381, // s_mov_b32 s4, 1
            SAVE,        // s_mov_b64 s[2:3], exec
            CMPX,
            execz(6),
            0xBE86_0304, // s_mov_b32 s6, s4
            0xBE84_0380, // s_mov_b32 s4, 0
            0xBE84_0306, // s_mov_b32 s4, s6
            0xBE88_0402, // s_mov_b64 s[8:9], s[2:3]
            0xBE82_0480, // s_mov_b64 s[2:3], 0
            0xBE82_0408, // s_mov_b64 s[2:3], s[8:9]
            RESTORE,
            0x7E04_0204, // v_mov_b32 v2, s4
            S_ENDPGM,
        ]);
        assert!(p.blocks[2].phis.iter().any(|f| f.reg == Reg::S(4)));
        assert!(p.blocks[2].phis.iter().any(|f| f.reg == Reg::S(2)));
        assert!(walked(&p, &all(&p)).is_some());

        // SGPR spill/reload through VGPR lanes (v_writelane_b32 / v_readlane_b32).
        let mut words = vec![0xBE84_0381, SAVE, CMPX, execz(5)];
        words.extend(writelane(5, 4, 0));
        words.push(0xBE84_0380); // clobber s4
        words.extend(readlane(4, 5, 0));
        words.extend([RESTORE, 0x7E04_0204, S_ENDPGM]);
        let p = build_words(&words);
        assert!(p.blocks[2].phis.iter().any(|f| f.reg == Reg::S(4)));
        assert!(walked(&p, &all(&p)).is_some());

        // Reloading a *different* spilled SGPR (s6 instead of s4) into s4 must stay skipped.
        let mut bad = vec![0xBE84_0381, 0xBE86_0382, SAVE, CMPX, execz(4)];
        bad.extend(writelane(5, 6, 0));
        bad.extend(readlane(4, 5, 0));
        bad.extend([RESTORE, 0x7E04_0204, S_ENDPGM]);
        let p = build_words(&bad);
        assert!(p.blocks[2].phis.iter().any(|f| f.reg == Reg::S(4)));
        assert!(walked(&p, &all(&p)).is_none());
    }

    /// The early-out: the branch to the end is left out and the lanes that
    /// would have left walk the rest.
    #[test]
    fn an_early_out_is_walked() {
        let p = build_words(&[
            CMPX,
            execz(2),
            0x7E02_0280, // v_mov_b32 v1, 0
            0x7E04_0301, // v_mov_b32 v2, v1
            S_ENDPGM,
        ]);
        assert!(matches!(p.blocks[0].exit, Exit::Branch { taken: 2, not_taken: 1 }));
        let (q, skips) = walked(&p, &all(&p)).expect("walked");
        assert_eq!(q.blocks[0].exit, Exit::Jump(1));
        assert_eq!(skips.len(), 1);
        assert_eq!(skips[0].inside, [false, true, false]);
        assert!(skips[0].leaves.is_empty());
    }

    /// Other branches stay: on VCC, on SCC, and a skip with a second way
    /// out.
    #[test]
    fn other_branches_are_kept() {
        // v_cmp_ne_u32 vcc, 5, v0; s_cbranch_vccz +1
        let p = build_words(&[0x7D8A_0085, 0xBF86_0001, 0x7E02_0280, 0x7E04_0301, S_ENDPGM]);
        assert!(matches!(p.blocks[0].exit, Exit::Branch { .. }));
        assert!(walked(&p, &all(&p)).is_none());
        // An `if` with an early-out inside: its region ends the program.
        let p = build_words(&[
            SAVE,
            CMPX,
            execz(3),
            CMPX,
            execz(3), // to the end
            0x7E02_0280,
            RESTORE,
            0x7E04_0301,
            S_ENDPGM,
        ]);
        let (q, skips) = walked(&p, &all(&p)).expect("the inner early-out");
        assert_eq!(skips.len(), 1, "{q:?}");
        assert_eq!(skips[0].at, 1);
        assert!(matches!(q.blocks[0].exit, Exit::Branch { .. }));
    }
}
