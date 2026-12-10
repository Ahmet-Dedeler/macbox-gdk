//! Where group barriers can go when the host splits a compute group into
//! waves the console's lockstep did not have: the blocks every lane of the
//! group runs together ([`in_step`]), and the barriers a group that is one
//! console wave needs between its lanes' LDS accesses
//! ([`split_wave_barriers`]).

use super::*;

/// Where a compute group that is one console wave needs group barriers
/// when the host splits it into narrower waves: (block, instruction) to
/// sync before, instruction index = the block's length for its end.
///
/// The console runs such a group in lockstep, so its compiler leaves out
/// the barriers between one lane's LDS access and another's. Here a read
/// (or atomic) of LDS that a write or atomic may have changed since the last
/// barrier gets one before it, and so does a write (or atomic) after a read
/// or atomic since then, so that it cannot overwrite what another lane has
/// yet to read. (A write after a write, which the console orders too, gets
/// none.) Barriers need every lane of the group, so they go only in blocks
/// every lane runs together, the same number of times ([`in_step`]): once,
/// or in a loop on a count every host wave computes alike. Such a block that
/// leads into code only some lanes run syncs at its end where that code
/// could otherwise read a write, or overwrite a read, made before it.
///
/// `None`: a read in divergent code may see a write made in divergent code
/// since the last barrier. A write in divergent code after a read there gets
/// no barrier, as before.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn split_wave_barriers(p: &Program, st: &Structured) -> Option<Set<(usize, usize)>> {
    split_wave_barriers_with(p, st, None)
}

pub(crate) fn split_wave_barriers_with(
    p: &Program,
    st: &Structured,
    lockstep: Option<&super::super::lockstep::Plan>,
) -> Option<Set<(usize, usize)>> {
    split_wave_barriers_in(p, &in_step_with(p, st, lockstep), false)
}

/// [`split_wave_barriers`] with the blocks barriers may go in given
/// (`step`: every thread of the group that runs on runs them as often as
/// every other, [`super::lds_rounds`]); `strict`: also `None` where a write
/// in divergent code may overwrite what a read there has yet to see.
pub(crate) fn split_wave_barriers_in(
    p: &Program,
    step: &[bool],
    strict: bool,
) -> Option<Set<(usize, usize)>> {
    /// LDS accesses since the last barrier.
    #[derive(Clone, Copy, Default, PartialEq)]
    struct Since {
        read: bool,
        written: bool,
    }
    impl Since {
        fn or(self, o: Since) -> Since {
            Since {
                read: self.read || o.read,
                written: self.written || o.written,
            }
        }
    }
    // (reads, writes) of an LDS access; an atomic does both.
    let access = |inst: &Inst| {
        let name = inst.name();
        if !matches!(inst.fields, Fields::Ds { .. })
            || name.starts_with("ds_swizzle")
            || name.contains("permute")
        {
            return None;
        }
        Some((
            !name.starts_with("ds_write"),
            !name.starts_with("ds_read"),
        ))
    };
    let n = p.blocks.len();
    let succ = |b: usize| p.blocks[b].exit.successors();
    let divergent_writes = (0..n).any(|b| {
        !step[b]
            && p.blocks[b]
                .insts
                .iter()
                .any(|i| access(i).is_some_and(|(_, w)| w))
    });
    let order = crate::ir::reverse_postorder(&p.blocks);
    let mut out = vec![Since::default(); n];
    loop {
        let mut at = Set::default();
        let mut changed = false;
        for &b in &order {
            let mut since = p.blocks[b]
                .preds
                .iter()
                .fold(Since::default(), |a, &q| a.or(out[q]));
            for (i, inst) in p.blocks[b].insts.iter().enumerate() {
                if inst.name() == "s_barrier" {
                    since = Since::default();
                }
                let Some((reads, writes)) = access(inst) else {
                    continue;
                };
                // A read of what another lane may have written; a write over
                // what another lane may have yet to read.
                let stale = reads && since.written;
                let early = writes && since.read;
                if stale || early {
                    if step[b] {
                        at.insert((b, i));
                        since = Since::default();
                    } else if stale || strict {
                        return None;
                    }
                }
                since = since.or(Since {
                    read: reads,
                    written: writes,
                });
            }
            if step[b]
                && succ(b).iter().any(|&s| !step[s])
                && (since.written || since.read && divergent_writes)
            {
                at.insert((b, p.blocks[b].insts.len()));
                since = Since::default();
            }
            // What reaches a block only grows, so this ends; barriers placed
            // for more than reaches it are still right.
            let since = out[b].or(since);
            changed |= std::mem::replace(&mut out[b], since) != since;
        }
        if !changed {
            return Some(at);
        }
    }
}

/// Per block, whether every lane of the group runs it together, the same
/// number of times, however the host splits the group into waves, so that a
/// group barrier can go there: outside the region of every branch whose
/// condition may differ between waves ([`halves::branch_regions`]). That is
/// a per-lane branch, or one on a scalar not computed alike in every wave.
/// Every block each lane runs once ([`once_per_lane`]) is one; so is a loop
/// whose count every wave computes alike, from the group's inputs,
/// constants and scalar loads through scalar code (not from lane masks,
/// other lanes' values or hardware state). Such a scalar is the same in
/// every console wave of the group too.
///
/// Scalars are assumed alike until shown otherwise (a loop counter needs
/// itself), and the regions and the scalars are narrowed together to a
/// fixed point. With an indirect branch, the blocks each lane runs once.
#[allow(dead_code)]
pub(crate) fn in_step(p: &Program, st: &Structured) -> Vec<bool> {
    in_step_with(p, st, None)
}

pub(crate) fn in_step_with(
    p: &Program,
    st: &Structured,
    lockstep: Option<&super::super::lockstep::Plan>,
) -> Vec<bool> {
    let Some(regions) = halves::branch_regions(st) else {
        return once_per_lane(p);
    };
    let n = p.blocks.len();
    let scalar = |r: Reg| matches!(r, Reg::S(_) | Reg::Scc);
    // Not EXEC or VCC: lane masks.
    let mask = |r: Reg| matches!(r, Reg::S(k) if [EXEC, EXEC + 1, VCC, VCC + 1].contains(&k));
    // Scalar writes no host wave can compute alike: other lanes' values,
    // hardware state, atomics, coherent loads (the group may write them).
    let own = |inst: &Inst| {
        let name = inst.name();
        match &inst.fields {
            Fields::Sop { .. } => {
                name.starts_with("s_getreg")
                    || name.starts_with("s_sendmsg")
                    || name.contains("waveid")
            }
            Fields::Smem { cache, .. } => {
                !(name.starts_with("s_load") || name.starts_with("s_buffer_load")) || cache.glc
            }
            _ => true,
        }
    };
    // Dense value table: avoids per-iteration HashSet allocations and O(chain_len)
    // full-program rescans on large shaders (e.g. unrolled software-BVH walks).
    let mut num_vals: usize = 0;
    let mut bump = |v: Value| {
        let need = v.0 as usize + 1;
        if need > num_vals {
            num_vals = need;
        }
    };
    for &(_, v) in &p.inputs {
        bump(v);
    }
    for block in &p.blocks {
        for phi in &block.phis {
            bump(phi.value);
            for &a in &phi.args {
                bump(a);
            }
        }
        for inst in &block.insts {
            for &(_, v) in &inst.reads {
                bump(v);
            }
            for &(_, v) in &inst.writes {
                bump(v);
            }
        }
    }

    let mut always_divergent = vec![false; n];
    let mut dyn_regions: Vec<(Vec<usize>, Vec<usize>)> = Vec::new();
    for (d, region) in &regions {
        let LaneExit::Branch { when, .. } = st.exits[*d] else {
            continue;
        };
        if lockstep.is_some_and(|l| l.branches.contains_key(d)) {
            continue;
        }
        let support = st.bools.support(when);
        let mut uniforms = Vec::with_capacity(support.len());
        let mut all_uniform = true;
        for a in support {
            match a {
                Atom::Uniform(v) => {
                    bump(v);
                    uniforms.push(v.0 as usize);
                }
                _ => {
                    all_uniform = false;
                    break;
                }
            }
        }
        if !all_uniform {
            for (b, &r) in region.iter().enumerate() {
                always_divergent[b] |= r;
            }
        } else {
            let reg_blocks: Vec<usize> = region
                .iter()
                .enumerate()
                .filter_map(|(b, &r)| r.then_some(b))
                .collect();
            if !reg_blocks.is_empty() {
                dyn_regions.push((uniforms, reg_blocks));
            }
        }
    }

    let mut is_input = vec![false; num_vals];
    let mut alike = vec![false; num_vals];
    for &(r, v) in &p.inputs {
        if scalar(r) {
            is_input[v.0 as usize] = true;
            alike[v.0 as usize] = true;
        }
    }
    let mut cand_insts: Vec<Vec<usize>> = Vec::with_capacity(n);
    for block in &p.blocks {
        for phi in &block.phis {
            if scalar(phi.reg) {
                alike[phi.value.0 as usize] = true;
            }
        }
        let mut cands = Vec::new();
        for (i, inst) in block.insts.iter().enumerate() {
            if !own(inst)
                && inst.reads.iter().all(|&(r, _)| scalar(r) && !mask(r))
                && inst.writes.iter().any(|&(r, _)| scalar(r))
            {
                for &(r, w) in &inst.writes {
                    if scalar(r) {
                        alike[w.0 as usize] = true;
                    }
                }
                cands.push(i);
            }
        }
        cand_insts.push(cands);
    }

    // Visit blocks in reverse postorder (+ any unreachable blocks) so non-alike
    // flags propagate through long straight-line def-use chains in a single pass.
    let mut order = crate::ir::reverse_postorder(&p.blocks);
    if order.len() < n {
        let mut in_order = vec![false; n];
        for &b in &order {
            in_order[b] = true;
        }
        for (b, &seen) in in_order.iter().enumerate() {
            if !seen {
                order.push(b);
            }
        }
    }

    let mut step = vec![true; n];
    loop {
        for b in 0..n {
            step[b] = !always_divergent[b];
        }
        for (uniforms, reg_blocks) in &dyn_regions {
            if !uniforms.iter().all(|&v| alike[v]) {
                for &b in reg_blocks {
                    step[b] = false;
                }
            }
        }
        let mut changed = false;
        for &b in &order {
            let block = &p.blocks[b];
            // Every host wave enters by the same edge.
            let entered = step[b] && block.preds.iter().all(|&q| step[q]);
            for phi in &block.phis {
                let idx = phi.value.0 as usize;
                if alike[idx]
                    && !is_input[idx]
                    && (!entered || !phi.args.iter().all(|a| alike[a.0 as usize]))
                {
                    alike[idx] = false;
                    changed = true;
                }
            }
            for &i in &cand_insts[b] {
                let inst = &block.insts[i];
                if !inst.reads.iter().all(|&(_, v)| alike[v.0 as usize]) {
                    for &(r, w) in &inst.writes {
                        let idx = w.0 as usize;
                        if scalar(r) && !is_input[idx] && alike[idx] {
                            alike[idx] = false;
                            changed = true;
                        }
                    }
                }
            }
        }
        if !changed {
            return step;
        }
    }
}

/// Per block, whether each lane of the group runs it exactly once: no cycle
/// passes through it, and every path from the entry to an end does. A group
/// barrier needs every lane of the group, so it can go only in these.
pub(crate) fn once_per_lane(p: &Program) -> Vec<bool> {
    let n = p.blocks.len();
    let succ = |b: usize| p.blocks[b].exit.successors();
    // Blocks reachable from `from`'s successors (or from `from` itself when
    // `start`), never entering `avoid`.
    let reach = |from: usize, start: bool, avoid: Option<usize>| {
        let mut seen = vec![false; n];
        let mut stack = if start { vec![from] } else { succ(from) };
        while let Some(b) = stack.pop() {
            if Some(b) == avoid || std::mem::replace(&mut seen[b], true) {
                continue;
            }
            stack.extend(succ(b));
        }
        seen
    };
    (0..n)
        .map(|b| {
            let ends_around = b != 0
                && reach(0, true, Some(b))
                    .iter()
                    .enumerate()
                    .any(|(q, &r)| r && succ(q).is_empty());
            !reach(b, false, None)[b] && !ends_around
        })
        .collect()
}

/// Returns the `(block, inst)` sites of `s_barrier` and `s_waitcnt_vscnt`
/// instructions that genuinely require a device UAV memory fence (`dx.op.barrier`
/// bit 2). Pure-LDS barriers before a shader's final UAV store (or after all
/// memory accesses) only need `mem_threadgroup` (`1 | 8`).
pub(super) fn uav_fence_sites(
    p: &Program,
    writes_uavs: bool,
    device_sync: bool,
) -> super::Set<(usize, usize)> {
    let mut sites = super::Set::default();
    if !writes_uavs {
        return sites;
    }
    let is_sync = |inst: &crate::ir::Inst| {
        matches!(inst.fields, Fields::Sopp { .. }) && inst.name() == "s_barrier"
            || matches!(inst.fields, Fields::Sop { .. }) && inst.name() == "s_waitcnt_vscnt"
    };
    if device_sync {
        for (b, block) in p.blocks.iter().enumerate() {
            for (i, inst) in block.insts.iter().enumerate() {
                if is_sync(inst) {
                    sites.insert((b, i));
                }
            }
        }
        return sites;
    }
    let is_uav_write = |inst: &crate::ir::Inst| {
        matches!(
            inst.fields,
            Fields::Image { .. } | Fields::Buffer { .. } | Fields::Flat { .. }
        ) && (inst.name().contains("store") || inst.name().contains("atomic"))
    };
    let is_mem_op = |inst: &crate::ir::Inst| {
        matches!(
            inst.fields,
            Fields::Image { .. }
                | Fields::Buffer { .. }
                | Fields::Flat { .. }
                | Fields::Smem { .. }
        )
    };
    let n = p.blocks.len();
    let block_write: Vec<bool> = p
        .blocks
        .iter()
        .map(|b| b.insts.iter().any(is_uav_write))
        .collect();
    let block_mem: Vec<bool> = p
        .blocks
        .iter()
        .map(|b| b.insts.iter().any(is_mem_op))
        .collect();
    let mut write_in = vec![false; n];
    let mut write_out = block_write.clone();
    loop {
        let mut changed = false;
        for b in 0..n {
            let incoming = p.blocks[b].preds.iter().any(|&pred| write_out[pred]);
            if incoming && !write_in[b] {
                write_in[b] = true;
                changed = true;
            }
            let outgoing = write_in[b] || block_write[b];
            if outgoing && !write_out[b] {
                write_out[b] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let mut mem_out = vec![false; n];
    let mut mem_in = block_mem.clone();
    loop {
        let mut changed = false;
        for b in (0..n).rev() {
            let outgoing = p.blocks[b]
                .exit
                .successors()
                .into_iter()
                .any(|s| mem_in[s]);
            if outgoing && !mem_out[b] {
                mem_out[b] = true;
                changed = true;
            }
            let incoming = mem_out[b] || block_mem[b];
            if incoming && !mem_in[b] {
                mem_in[b] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    for (b, block) in p.blocks.iter().enumerate() {
        let mut seen_write = write_in[b];
        let mut write_before = Vec::with_capacity(block.insts.len());
        for inst in &block.insts {
            write_before.push(seen_write);
            if is_uav_write(inst) {
                seen_write = true;
            }
        }
        let mut seen_mem = mem_out[b];
        for (i, inst) in block.insts.iter().enumerate().rev() {
            if is_sync(inst) && write_before[i] && seen_mem {
                sites.insert((b, i));
            }
            if is_mem_op(inst) {
                seen_mem = true;
            }
        }
    }
    sites
}
