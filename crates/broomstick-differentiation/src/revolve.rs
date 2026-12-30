//! Pure `#![no_std]` Griewank–Walther binomial checkpointing (`Revolve`) and
//! online unknown-horizon checkpointing (`OnlineRevolve`).
//!
//! Computes exact optimal reverse-mode adjoint schedules trading memory
//! ($O(\log T)$ checkpoint slots) for $O(T \log T)$ forward recomputations,
//! following Griewank & Walther (2000), *Algorithm 799: Revolve*.

/// Action emitted by [`RevolveSchedule::next_action`] or
/// [`OnlineReverseSchedule::next_action`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RevolveAction {
    /// Advance the forward simulation from step `from` to step `to` without
    /// recording an adjoint tape (`to > from`).
    Advance {
        /// Starting step index before advancing.
        from: usize,
        /// Target step index after advancing.
        to: usize,
    },
    /// Save the current forward state at `step` into checkpoint slot `slot`.
    TakeSnapshot {
        /// Checkpoint slot index in `0..snaps`.
        slot: usize,
        /// Simulation step index being stored.
        step: usize,
    },
    /// Restore the forward state previously stored in checkpoint slot `slot`.
    Restore {
        /// Checkpoint slot index in `0..snaps`.
        slot: usize,
        /// Simulation step index restored.
        step: usize,
    },
    /// Final forward step (`steps - 1`): record one forward step `step -> step + 1`
    /// on a local tape and perform the first backward adjoint sweep.
    FirstTurn {
        /// Step index (`steps - 1`) to differentiate.
        step: usize,
    },
    /// Subsequent reverse step: record one forward step `step -> step + 1` on a
    /// local tape and propagate adjoints backward from `step + 1` to `step`.
    YouTurn {
        /// Step index to differentiate.
        step: usize,
    },
    /// All reverse steps have been completed.
    Terminate,
    /// Invalid schedule parameters or exhausted checkpoint capacity.
    Error,
}

/// Action emitted during the unknown-horizon forward sweep of [`OnlineRevolve`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnlineForwardAction {
    /// Save the current state at `step` into checkpoint slot `slot`, then advance
    /// one forward step (`step -> step + 1`).
    TakeSnapshot {
        /// Checkpoint slot index in `0..snaps`.
        slot: usize,
        /// Step index being saved before advancing.
        step: usize,
    },
    /// Advance one forward step (`step -> step + 1`) without overwriting any slot.
    Advance {
        /// Step index being advanced.
        step: usize,
    },
    /// Invalid online checkpointing configuration (e.g. `snaps == 0` or `snaps > MAX_SNAPS`).
    Error,
}

#[inline]
const fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }

    a
}

/// Compute the Griewank–Walther binomial checkpointing capacity
/// $\beta(s, r) = \binom{s + r}{r}$, saturating at [`usize::MAX`] on overflow.
///
/// This is the maximum number of time steps that can be reversed using `snaps`
/// checkpoint slots and at most `reps` forward repetitions of any step.
#[must_use]
pub const fn revolve_max_steps(snaps: usize, reps: usize) -> usize {
    let k = if snaps < reps { snaps } else { reps };
    let n = snaps.saturating_add(reps);
    let mut acc: u128 = 1;
    let mut i: u128 = 1;
    let k_u128 = k as u128;
    let n_u128 = n as u128;

    while i <= k_u128 {
        let num = n_u128 - k_u128 + i;
        let g = gcd_u128(acc, i);
        let a = acc / g;
        let b = num / (i / g);

        match a.checked_mul(b) {
            Some(v) if v <= usize::MAX as u128 => acc = v,
            _ => return usize::MAX,
        }

        i += 1;
    }

    acc as usize
}

/// Minimum repetition count $t$ such that $\beta(\text{snaps}, t) \ge \text{steps}$.
///
/// Returns `None` if `steps > 1 && snaps == 0`.
#[must_use]
pub const fn revolve_min_reps(steps: usize, snaps: usize) -> Option<usize> {
    if steps <= 1 {
        return Some(0);
    }

    if snaps == 0 {
        return None;
    }

    let mut reps = 1_usize;

    while revolve_max_steps(snaps, reps) < steps {
        match reps.checked_add(1) {
            Some(next) => reps = next,
            None => return None,
        }
    }

    Some(reps)
}

/// Theoretical minimum number of forward `Advance` steps $p(l, c)$ required to
/// reverse `steps` ($l$) time steps using `snaps` ($c$) checkpoint slots:
///
/// $$p(l, c) = t \cdot l - \beta(c + 1, t - 1)$$
///
/// where $t$ is [`revolve_min_reps`]. Returns `None` if `steps > 1 && snaps == 0`
/// or if the result overflows `usize`.
#[must_use]
pub const fn revolve_min_advances(steps: usize, snaps: usize) -> Option<usize> {
    if steps <= 1 {
        return Some(0);
    }

    let Some(t) = revolve_min_reps(steps, snaps) else {
        return None;
    };

    if t == 0 {
        return Some(0);
    }

    let Some(tl) = t.checked_mul(steps) else {
        return None;
    };

    let sub = revolve_max_steps(snaps.saturating_add(1), t - 1);

    tl.checked_sub(sub)
}

/// Compute the optimal split increment `delta` (`1 <= delta < steps`) for
/// reversing an interval of length `steps >= 2` with `snaps >= 1` available
/// checkpoint slots (including the slot holding the left endpoint).
#[inline]
const fn optimal_delta(steps: usize, snaps: usize) -> usize {
    if snaps <= 1 {
        return steps - 1;
    }

    let Some(t) = revolve_min_reps(steps, snaps) else {
        return 1;
    };

    if t <= 1 {
        return 1;
    }

    let left_min = revolve_max_steps(snaps, t - 2);
    let right_max = revolve_max_steps(snaps - 1, t);
    let right_bound = steps.saturating_sub(right_max);
    let delta = if left_min > right_bound {
        left_min
    } else {
        right_bound
    };

    if delta == 0 {
        1
    } else if delta >= steps {
        steps - 1
    } else {
        delta
    }
}

/// Fixed-horizon Griewank–Walther optimal binomial checkpointing state machine.
///
/// Pure `#![no_std]` with zero heap allocation. The const parameter `MAX_SNAPS`
/// bounds the checkpoint slot stack capacity (default `64`, which suffices for
/// $> 10^{18}$ time steps).
#[derive(Clone, Debug)]
pub struct RevolveSchedule<const MAX_SNAPS: usize = 64> {
    steps: usize,
    snaps: usize,
    capo: usize,
    fine: usize,
    current: usize,
    stack_len: usize,
    slot_steps: [usize; MAX_SNAPS],
    turned: bool,
    terminated: bool,
    errored: bool,
    advances: usize,
    snapshots_taken: usize,
    restores: usize,
    turns: usize,
}

impl<const MAX_SNAPS: usize> RevolveSchedule<MAX_SNAPS> {
    /// Create a binomial checkpointing schedule for `steps` forward steps using
    /// at most `snaps` checkpoint slots (`snaps <= MAX_SNAPS`).
    ///
    /// Invalid configurations (`snaps > MAX_SNAPS`, or `steps > 1 && snaps == 0`)
    /// construct an errored schedule whose [`Self::next_action`] returns
    /// [`RevolveAction::Error`].
    #[must_use]
    pub const fn new(steps: usize, snaps: usize) -> Self {
        let errored = snaps > MAX_SNAPS || (steps > 1 && snaps == 0);

        Self {
            steps,
            snaps,
            capo: 0,
            fine: steps,
            current: 0,
            stack_len: 0,
            slot_steps: [0; MAX_SNAPS],
            turned: false,
            terminated: steps == 0 && !errored,
            errored,
            advances: 0,
            snapshots_taken: 0,
            restores: 0,
            turns: 0,
        }
    }

    /// Create a schedule pre-seeded with checkpoint slot `0` already containing
    /// step `0` (used internally by [`OnlineReverseSchedule`]).
    #[must_use]
    const fn new_preseeded_origin(steps: usize, snaps: usize) -> Self {
        let mut sched = Self::new(steps, snaps);

        if !sched.errored && steps > 1 {
            sched.slot_steps[0] = 0;
            sched.stack_len = 1;
        }

        sched
    }

    /// Whether the schedule parameters are valid.
    #[inline]
    #[must_use]
    pub const fn is_valid(&self) -> bool {
        !self.errored
    }

    /// Total number of time steps scheduled.
    #[inline]
    #[must_use]
    pub const fn steps(&self) -> usize {
        self.steps
    }

    /// Configured checkpoint slot budget.
    #[inline]
    #[must_use]
    pub const fn snaps(&self) -> usize {
        self.snaps
    }

    /// Cumulative individual forward steps executed via [`RevolveAction::Advance`].
    #[inline]
    #[must_use]
    pub const fn advances(&self) -> usize {
        self.advances
    }

    /// Cumulative [`RevolveAction::TakeSnapshot`] actions emitted.
    #[inline]
    #[must_use]
    pub const fn snapshots_taken(&self) -> usize {
        self.snapshots_taken
    }

    /// Cumulative [`RevolveAction::Restore`] actions emitted.
    #[inline]
    #[must_use]
    pub const fn restores(&self) -> usize {
        self.restores
    }

    /// Cumulative [`RevolveAction::FirstTurn`] + [`RevolveAction::YouTurn`] actions emitted.
    #[inline]
    #[must_use]
    pub const fn turns(&self) -> usize {
        self.turns
    }

    /// Yield the next action in the optimal Griewank–Walther schedule.
    pub fn next_action(&mut self) -> RevolveAction {
        if self.errored {
            return RevolveAction::Error;
        }

        if self.terminated || self.fine == 0 {
            self.terminated = true;
            return RevolveAction::Terminate;
        }

        // After a reverse turn, `current == fine + 1 > fine`: pop obsolete checkpoints
        // at or past `fine` and restore the latest surviving checkpoint.
        if self.current > self.fine {
            while self.stack_len > 0 && self.slot_steps[self.stack_len - 1] >= self.fine {
                self.stack_len -= 1;
            }

            if self.stack_len == 0 {
                self.errored = true;
                return RevolveAction::Error;
            }

            let top = self.stack_len - 1;
            let step = self.slot_steps[top];
            self.capo = step;
            self.current = step;
            self.restores += 1;

            return RevolveAction::Restore { slot: top, step };
        }

        let rem = self.fine - self.capo;

        if rem == 1 {
            let step = self.capo;
            self.fine -= 1;
            self.current = step + 1;
            self.turns += 1;

            if !self.turned {
                self.turned = true;
                return RevolveAction::FirstTurn { step };
            }

            return RevolveAction::YouTurn { step };
        }

        // Ensure `capo` is stored at the top of the checkpoint stack before advancing.
        let capo_saved = self.stack_len > 0 && self.slot_steps[self.stack_len - 1] == self.capo;

        if !capo_saved {
            if self.stack_len >= self.snaps {
                self.errored = true;
                return RevolveAction::Error;
            }

            let slot = self.stack_len;
            self.slot_steps[slot] = self.capo;
            self.stack_len += 1;
            self.snapshots_taken += 1;

            return RevolveAction::TakeSnapshot {
                slot,
                step: self.capo,
            };
        }

        // Available slots for `[capo, fine]` include the top slot holding `capo`.
        let avail = self.snaps - (self.stack_len - 1);
        let delta = optimal_delta(rem, avail);
        let from = self.capo;
        let to = from + delta;

        self.capo = to;
        self.current = to;
        self.advances += delta;

        RevolveAction::Advance { from, to }
    }
}

/// Online checkpointing controller for simulations whose total step count $T$
/// is not known ahead of time (e.g. adaptive or event-terminated ODEs).
///
/// Call [`Self::forward_step`] before each forward step $0, 1, \dots, T - 1$;
/// once the stopping criterion triggers at step $T$, call
/// [`Self::finish_forward`] to obtain an [`OnlineReverseSchedule`] that
/// reverses all $T$ steps using optimal Griewank–Walther scheduling between the
/// retained checkpoints.
#[derive(Clone, Debug)]
pub struct OnlineRevolve<const MAX_SNAPS: usize = 64> {
    snaps: usize,
    step: usize,
    used: usize,
    slot_steps: [usize; MAX_SNAPS],
    order: [usize; MAX_SNAPS],
    errored: bool,
}

impl<const MAX_SNAPS: usize> OnlineRevolve<MAX_SNAPS> {
    /// Construct an online checkpointing controller with `snaps` slots
    /// (`1 <= snaps <= MAX_SNAPS`).
    #[must_use]
    pub const fn new(snaps: usize) -> Self {
        let errored = snaps == 0 || snaps > MAX_SNAPS;

        Self {
            snaps,
            step: 0,
            used: 0,
            slot_steps: [0; MAX_SNAPS],
            order: [0; MAX_SNAPS],
            errored,
        }
    }

    /// Number of forward steps processed so far.
    #[inline]
    #[must_use]
    pub const fn steps_taken(&self) -> usize {
        self.step
    }

    /// Number of checkpoint slots currently occupied.
    #[inline]
    #[must_use]
    pub const fn checkpoints_stored(&self) -> usize {
        self.used
    }

    /// Decide whether to snapshot the current state before advancing one step.
    pub fn forward_step(&mut self) -> OnlineForwardAction {
        if self.errored {
            return OnlineForwardAction::Error;
        }

        let current = self.step;
        self.step += 1;

        // Fill empty slots first.
        if self.used < self.snaps {
            let slot = self.used;
            self.slot_steps[slot] = current;
            self.order[slot] = slot;
            self.used += 1;

            return OnlineForwardAction::TakeSnapshot {
                slot,
                step: current,
            };
        }

        // With a single checkpoint slot, keep step 0 permanently pinned.
        if self.snaps == 1 {
            return OnlineForwardAction::Advance { step: current };
        }

        // With two slots, keep slot 0 pinned to step 0 and double slot 1's position.
        if self.snaps == 2 {
            let slot1 = self.order[1];
            let s1 = self.slot_steps[slot1];

            if current >= s1.saturating_mul(2) {
                self.slot_steps[slot1] = current;

                return OnlineForwardAction::TakeSnapshot {
                    slot: slot1,
                    step: current,
                };
            }

            return OnlineForwardAction::Advance { step: current };
        }

        // For `snaps >= 3`, find the interior checkpoint `i in 1..used-1` whose
        // removal creates the smallest merged gap `s_{i+1} - s_{i-1}` while keeping
        // step 0 permanently pinned at `order[0]`.
        let mut best_i = 1_usize;
        let mut best_merged =
            self.slot_steps[self.order[2]].saturating_sub(self.slot_steps[self.order[0]]);

        for i in 2..(self.used - 1) {
            let merged = self.slot_steps[self.order[i + 1]]
                .saturating_sub(self.slot_steps[self.order[i - 1]]);

            if merged < best_merged {
                best_merged = merged;
                best_i = i;
            }
        }

        let last_step = self.slot_steps[self.order[self.used - 1]];
        let tail_gap = current.saturating_sub(last_step);

        if tail_gap.saturating_mul(2) >= best_merged {
            let victim_slot = self.order[best_i];

            for i in best_i..(self.used - 1) {
                self.order[i] = self.order[i + 1];
            }

            self.order[self.used - 1] = victim_slot;
            self.slot_steps[victim_slot] = current;

            return OnlineForwardAction::TakeSnapshot {
                slot: victim_slot,
                step: current,
            };
        }

        OnlineForwardAction::Advance { step: current }
    }

    /// Finish the unknown-horizon forward sweep at total step count `self.steps_taken()`
    /// and construct the corresponding exact reverse schedule.
    #[must_use]
    pub fn finish_forward(self) -> OnlineReverseSchedule<MAX_SNAPS> {
        OnlineReverseSchedule::from_online(self)
    }
}

/// Reverse-mode schedule produced by [`OnlineRevolve::finish_forward`].
///
/// Reverses each inter-checkpoint segment in reverse order using an exact
/// [`RevolveSchedule`] over all currently free physical checkpoint slots.
#[derive(Clone, Debug)]
pub struct OnlineReverseSchedule<const MAX_SNAPS: usize = 64> {
    total_steps: usize,
    snaps: usize,
    used: usize,
    slot_steps: [usize; MAX_SNAPS],
    order: [usize; MAX_SNAPS],
    seg_idx: usize,
    has_active_seg: bool,
    seg_needs_restore: bool,
    seg_start: usize,
    slot_map: [usize; MAX_SNAPS],
    sub: RevolveSchedule<MAX_SNAPS>,
    first_turn_done: bool,
    terminated: bool,
    errored: bool,
    advances: usize,
}

impl<const MAX_SNAPS: usize> OnlineReverseSchedule<MAX_SNAPS> {
    fn from_online(online: OnlineRevolve<MAX_SNAPS>) -> Self {
        let total_steps = online.step;
        let errored = online.errored || (total_steps > 0 && online.used == 0);
        let terminated = !errored && total_steps == 0;

        let mut sched = Self {
            total_steps,
            snaps: online.snaps,
            used: online.used,
            slot_steps: online.slot_steps,
            order: online.order,
            seg_idx: online.used,
            has_active_seg: false,
            seg_needs_restore: false,
            seg_start: 0,
            slot_map: [0; MAX_SNAPS],
            sub: RevolveSchedule::new(0, 0),
            first_turn_done: false,
            terminated,
            errored,
            advances: 0,
        };

        if !errored && !terminated {
            sched.start_next_segment();
        }

        sched
    }

    /// Cumulative individual forward recomputation steps executed during the reverse phase.
    #[inline]
    #[must_use]
    pub const fn advances(&self) -> usize {
        self.advances
    }

    fn start_next_segment(&mut self) {
        if self.seg_idx == 0 {
            self.has_active_seg = false;
            self.terminated = true;
            return;
        }

        self.seg_idx -= 1;
        let seg = self.seg_idx;
        let phys_origin = self.order[seg];
        let seg_start = self.slot_steps[phys_origin];
        let seg_end = if seg + 1 == self.used {
            self.total_steps
        } else {
            self.slot_steps[self.order[seg + 1]]
        };

        let seg_len = seg_end - seg_start;

        // Build logical -> physical slot mapping:
        // logical 0 -> phys_origin (already holds `seg_start`),
        // logical 1.. -> all slots not pinned in `order[0..seg]`.
        let mut map_len = 0_usize;
        self.slot_map[map_len] = phys_origin;
        map_len += 1;

        for slot in 0..self.snaps {
            if slot == phys_origin {
                continue;
            }

            let pinned = self.order.iter().take(seg).any(|&s| s == slot);

            if !pinned {
                self.slot_map[map_len] = slot;
                map_len += 1;
            }
        }

        self.seg_start = seg_start;
        self.seg_needs_restore = true;
        self.has_active_seg = true;
        self.sub = RevolveSchedule::new_preseeded_origin(seg_len, map_len);
    }

    /// Yield the next action in the online reverse schedule.
    pub fn next_action(&mut self) -> RevolveAction {
        if self.errored {
            return RevolveAction::Error;
        }

        if self.terminated {
            return RevolveAction::Terminate;
        }

        loop {
            if !self.has_active_seg {
                self.terminated = true;
                return RevolveAction::Terminate;
            }

            if self.seg_needs_restore {
                self.seg_needs_restore = false;

                return RevolveAction::Restore {
                    slot: self.slot_map[0],
                    step: self.seg_start,
                };
            }

            match self.sub.next_action() {
                RevolveAction::Advance { from, to } => {
                    self.advances += to - from;

                    return RevolveAction::Advance {
                        from: self.seg_start + from,
                        to: self.seg_start + to,
                    };
                }
                RevolveAction::TakeSnapshot { slot, step } => {
                    return RevolveAction::TakeSnapshot {
                        slot: self.slot_map[slot],
                        step: self.seg_start + step,
                    };
                }
                RevolveAction::Restore { slot, step } => {
                    return RevolveAction::Restore {
                        slot: self.slot_map[slot],
                        step: self.seg_start + step,
                    };
                }
                RevolveAction::FirstTurn { step } | RevolveAction::YouTurn { step } => {
                    let abs_step = self.seg_start + step;

                    if !self.first_turn_done {
                        self.first_turn_done = true;
                        return RevolveAction::FirstTurn { step: abs_step };
                    }

                    return RevolveAction::YouTurn { step: abs_step };
                }
                RevolveAction::Terminate => {
                    self.start_next_segment();
                }
                RevolveAction::Error => {
                    self.errored = true;
                    return RevolveAction::Error;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binomial_capacity_and_optimal_advance_table_match_griewank_walther() {
        // Griewank & Walther (2000) Table I: beta(s, r) = C(s + r, r).
        assert_eq!(revolve_max_steps(0, 0), 1);
        assert_eq!(revolve_max_steps(1, 0), 1);
        assert_eq!(revolve_max_steps(1, 1), 2);
        assert_eq!(revolve_max_steps(1, 2), 3);
        assert_eq!(revolve_max_steps(2, 1), 3);
        assert_eq!(revolve_max_steps(2, 2), 6);
        assert_eq!(revolve_max_steps(2, 3), 10);
        assert_eq!(revolve_max_steps(3, 2), 10);
        assert_eq!(revolve_max_steps(3, 3), 20);
        assert_eq!(revolve_max_steps(5, 4), 126);
        assert_eq!(revolve_max_steps(10, 4), 1001);
        assert_eq!(revolve_max_steps(10, 5), 3003);

        // Exact optimal advance counts p(l, c) across a grid of (steps, snaps).
        let cases = [
            (1, 0, 0),
            (2, 1, 1),
            (3, 1, 3),
            (3, 2, 2),
            (6, 2, 8),
            (10, 2, 20),
            (10, 3, 15),
            (20, 3, 45),
            (100, 5, 316),
            (1000, 10, 3636),
        ];

        for (steps, snaps, expected_adv) in cases {
            assert_eq!(revolve_min_advances(steps, snaps), Some(expected_adv));

            let mut sched = RevolveSchedule::<64>::new(steps, snaps);
            let mut state_step = 0_usize;
            let mut slots = [usize::MAX; 64];
            let mut expected_turn = steps;

            loop {
                match sched.next_action() {
                    RevolveAction::Advance { from, to } => {
                        assert_eq!(state_step, from);
                        assert!(to > from);
                        state_step = to;
                    }
                    RevolveAction::TakeSnapshot { slot, step } => {
                        assert!(slot < snaps);
                        assert_eq!(state_step, step);
                        slots[slot] = state_step;
                    }
                    RevolveAction::Restore { slot, step } => {
                        assert!(slot < snaps);
                        assert_eq!(slots[slot], step);
                        state_step = slots[slot];
                    }
                    RevolveAction::FirstTurn { step } => {
                        assert_eq!(expected_turn, steps);
                        expected_turn -= 1;
                        assert_eq!(step, expected_turn);
                        assert_eq!(state_step, step);
                        state_step = step + 1;
                    }
                    RevolveAction::YouTurn { step } => {
                        assert!(expected_turn < steps && expected_turn > 0);
                        expected_turn -= 1;
                        assert_eq!(step, expected_turn);
                        assert_eq!(state_step, step);
                        state_step = step + 1;
                    }
                    RevolveAction::Terminate => break,
                    RevolveAction::Error => panic!("unexpected Error for ({steps}, {snaps})"),
                }
            }

            assert_eq!(expected_turn, 0);
            assert_eq!(sched.turns(), steps);
            assert_eq!(sched.advances(), expected_adv);
        }
    }

    #[test]
    fn online_revolve_reverses_arbitrary_unknown_horizons() {
        for &snaps in &[1_usize, 2, 3, 5, 8] {
            for &steps in &[1_usize, 2, 5, 17, 64, 150] {
                let mut online = OnlineRevolve::<16>::new(snaps);
                let mut slots = [usize::MAX; 16];
                let mut cur = 0_usize;

                for _ in 0..steps {
                    match online.forward_step() {
                        OnlineForwardAction::TakeSnapshot { slot, step } => {
                            assert!(slot < snaps);
                            assert_eq!(step, cur);
                            slots[slot] = cur;
                            cur += 1;
                        }
                        OnlineForwardAction::Advance { step } => {
                            assert_eq!(step, cur);
                            cur += 1;
                        }
                        OnlineForwardAction::Error => panic!("unexpected online error"),
                    }
                }

                assert_eq!(cur, steps);

                let mut rev = online.finish_forward();
                let mut expected_turn = steps;

                loop {
                    match rev.next_action() {
                        RevolveAction::Advance { from, to } => {
                            assert_eq!(cur, from);
                            assert!(to > from);
                            cur = to;
                        }
                        RevolveAction::TakeSnapshot { slot, step } => {
                            assert!(slot < snaps);
                            assert_eq!(cur, step);
                            slots[slot] = cur;
                        }
                        RevolveAction::Restore { slot, step } => {
                            assert!(slot < snaps);
                            assert_eq!(slots[slot], step);
                            cur = slots[slot];
                        }
                        RevolveAction::FirstTurn { step } => {
                            assert_eq!(expected_turn, steps);
                            expected_turn -= 1;
                            assert_eq!(step, expected_turn);
                            assert_eq!(cur, step);
                            cur = step + 1;
                        }
                        RevolveAction::YouTurn { step } => {
                            assert!(expected_turn < steps && expected_turn > 0);
                            expected_turn -= 1;
                            assert_eq!(step, expected_turn);
                            assert_eq!(cur, step);
                            cur = step + 1;
                        }
                        RevolveAction::Terminate => break,
                        RevolveAction::Error => {
                            panic!("unexpected reverse error for snaps={snaps}, steps={steps}")
                        }
                    }
                }

                assert_eq!(expected_turn, 0);
            }
        }
    }
}
