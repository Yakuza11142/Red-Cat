//! Deterministic bare-metal scheduler prototype with epoch-bound capability
//! authentication, fail-closed lockout, Q16 pacing, and volatile key scrubbing.
//!
//! Boundary & Assurance Scope:
//! - Hardware root of trust: Keys are still in-memory capability bytes—no
//!   TPM/Secure Element/TrustZone sealing or attested provisioning.
//! - Operational recovery: No audited out-of-band unlock/recovery path once
//!   `auth_locked` trips.
//! - System & lab scope: Interrupt/timer wiring, multi-core/SMP stress,
//!   DMA/MMIO boundaries, and accredited lab/compliance review remain outside
//!   `deterministic.rs`.

use core::ptr::write_volatile;
use core::sync::atomic::{compiler_fence, Ordering};

pub const MAX_SCHED_SLOTS: usize = 64;
pub const AUTH_KEY_LEN: usize = 32;
pub const Q16_UNIT: u32 = 65_536;
pub const Q16_HALF: u32 = 32_768;
pub const MAX_AUTH_FAILURES_BEFORE_LOCK: u64 = 16;

const _: () = assert!(MAX_SCHED_SLOTS == 64);

#[inline(always)]
const fn lowest_bit(mask: u64) -> u64 {
    mask & mask.wrapping_neg()
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum SchedSlotState {
    Idle = 0,
    Ready = 1,
    Running = 2,
    Blocked = 3,
    Faulted = 4,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum SchedAuditEvent {
    None = 0,
    KeyProvisioned = 1,
    AuthDenied = 2,
    TaskRegistered = 3,
    TaskDispatched = 4,
    ThermalPaced = 5,
    ThermalHold = 6,
    TaskBlocked = 7,
    TaskUnblocked = 8,
    TaskRemoved = 9,
    SlotFault = 10,
    KeyRotated = 11,
    AuthLocked = 12,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SchedError {
    InvalidParameter = 1,
    ZeroAuthKey = 2,
    KeyAlreadyProvisioned = 3,
    KeyNotProvisioned = 4,
    AuthMismatch = 5,
    InvalidSlotState = 6,
    SlotOccupied = 7,
    InvariantViolation = 8,
    AuthLocked = 9,
    StaleEpoch = 10,
}

#[repr(C, align(128))]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SchedSlot {
    task_id: u64,
    base_prio: u8,
    effective_prio: u8,
    state: SchedSlotState,
    _pad0: [u8; 5],
    wait_ticks: u32,
    remaining_ticks: u32,
    default_ticks: u32,
    fault_code: u32,
    paced_accum_q16: u32,
    _pad1: [u8; 92],
}

const _: () = assert!(core::mem::size_of::<SchedSlot>() == 128);
const _: () = assert!(core::mem::align_of::<SchedSlot>() == 128);

impl SchedSlot {
    pub const fn empty() -> Self {
        Self {
            task_id: 0,
            base_prio: 0,
            effective_prio: 0,
            state: SchedSlotState::Idle,
            _pad0: [0; 5],
            wait_ticks: 0,
            remaining_ticks: 0,
            default_ticks: 0,
            fault_code: 0,
            paced_accum_q16: 0,
            _pad1: [0; 92],
        }
    }

    pub const fn task_id(&self) -> u64 {
        self.task_id
    }
    pub const fn base_priority(&self) -> u8 {
        self.base_prio
    }
    pub const fn effective_priority(&self) -> u8 {
        self.effective_prio
    }
    pub const fn state(&self) -> SchedSlotState {
        self.state
    }
    pub const fn wait_ticks(&self) -> u32 {
        self.wait_ticks
    }
    pub const fn remaining_ticks(&self) -> u32 {
        self.remaining_ticks
    }
    pub const fn default_ticks(&self) -> u32 {
        self.default_ticks
    }
    pub const fn fault_code(&self) -> u32 {
        self.fault_code
    }
    pub const fn paced_accumulator_q16(&self) -> u32 {
        self.paced_accum_q16
    }
}

#[inline(always)]
fn is_zero_key(key: &[u8; AUTH_KEY_LEN]) -> bool {
    let mut acc = 0u8;
    let mut i = 0usize;
    while i < AUTH_KEY_LEN {
        acc |= key[i];
        i += 1;
    }
    acc == 0
}

#[inline(never)]
fn constant_time_eq_32(a: &[u8; AUTH_KEY_LEN], b: &[u8; AUTH_KEY_LEN]) -> bool {
    let mut diff = 0u8;
    let mut i = 0usize;
    while i < AUTH_KEY_LEN {
        diff |= a[i] ^ b[i];
        i += 1;
    }
    core::hint::black_box(diff) == 0
}

#[inline(never)]
fn scrub_key(key: &mut [u8; AUTH_KEY_LEN]) {
    let mut i = 0usize;
    while i < AUTH_KEY_LEN {
        // SAFETY: Exclusive mutable reference to `key[i]` for volatile zeroing.
        unsafe {
            write_volatile(&mut key[i], 0);
        }
        i += 1;
    }
    compiler_fence(Ordering::SeqCst);
}

#[repr(C, align(128))]
pub struct DeterministicScheduler {
    slots: [SchedSlot; MAX_SCHED_SLOTS],
    ready_mask: u64,
    cursor: usize,
    current_slot: Option<usize>,
    tick_count: u64,
    age_interval_ticks: u32,
    age_ceiling: u8,
    key_provisioned: bool,
    auth_locked: bool,
    auth_denials: u64,
    consecutive_auth_failures: u64,
    key_epoch: u64,
    last_event: SchedAuditEvent,
    auth_key: [u8; AUTH_KEY_LEN],
}

impl Drop for DeterministicScheduler {
    fn drop(&mut self) {
        scrub_key(&mut self.auth_key);
        self.key_provisioned = false;
        self.key_epoch = 0;
        self.consecutive_auth_failures = 0;
    }
}

impl DeterministicScheduler {
    pub const fn new(age_interval_ticks: u32, age_ceiling: u8) -> Self {
        Self {
            slots: [SchedSlot::empty(); MAX_SCHED_SLOTS],
            ready_mask: 0,
            cursor: 0,
            current_slot: None,
            tick_count: 0,
            age_interval_ticks: if age_interval_ticks == 0 {
                1
            } else {
                age_interval_ticks
            },
            age_ceiling: if age_ceiling == 0 { 1 } else { age_ceiling },
            key_provisioned: false,
            auth_locked: false,
            auth_denials: 0,
            consecutive_auth_failures: 0,
            key_epoch: 0,
            last_event: SchedAuditEvent::None,
            auth_key: [0u8; AUTH_KEY_LEN],
        }
    }

    pub const fn slot(&self, index: usize) -> Option<&SchedSlot> {
        if index < MAX_SCHED_SLOTS {
            Some(&self.slots[index])
        } else {
            None
        }
    }
    pub const fn ready_mask(&self) -> u64 {
        self.ready_mask
    }
    pub const fn cursor(&self) -> usize {
        self.cursor
    }
    pub const fn current_slot(&self) -> Option<usize> {
        self.current_slot
    }
    pub const fn tick_count(&self) -> u64 {
        self.tick_count
    }
    pub const fn age_interval_ticks(&self) -> u32 {
        self.age_interval_ticks
    }
    pub const fn age_ceiling(&self) -> u8 {
        self.age_ceiling
    }
    pub const fn key_provisioned(&self) -> bool {
        self.key_provisioned
    }
    pub const fn is_auth_locked(&self) -> bool {
        self.auth_locked
    }
    pub const fn key_epoch(&self) -> u64 {
        self.key_epoch
    }
    pub const fn auth_denials(&self) -> u64 {
        self.auth_denials
    }
    pub const fn consecutive_auth_failures(&self) -> u64 {
        self.consecutive_auth_failures
    }
    pub const fn last_event(&self) -> SchedAuditEvent {
        self.last_event
    }

    #[inline(always)]
    const fn clamp_to_ceiling(&self, priority: u8) -> u8 {
        if priority > self.age_ceiling {
            self.age_ceiling
        } else {
            priority
        }
    }

    pub const fn scale_ticks_q16(base_ticks: u32, duty_scale_q16: u32) -> u32 {
        if base_ticks == 0 || duty_scale_q16 == 0 {
            return 0;
        }
        let duty = if duty_scale_q16 > Q16_UNIT {
            Q16_UNIT
        } else {
            duty_scale_q16
        };
        let product = (base_ticks as u64) * (duty as u64);
        let rounded = (product + Q16_HALF as u64) >> 16;
        let scaled = if rounded > u32::MAX as u64 {
            u32::MAX
        } else {
            rounded as u32
        };
        if scaled == 0 {
            1
        } else {
            scaled
        }
    }

    fn record_auth_failure(&mut self, error: SchedError) -> SchedError {
        self.auth_denials = self.auth_denials.saturating_add(1);
        self.consecutive_auth_failures = self.consecutive_auth_failures.saturating_add(1);
        if self.consecutive_auth_failures >= MAX_AUTH_FAILURES_BEFORE_LOCK {
            self.auth_locked = true;
            self.last_event = SchedAuditEvent::AuthLocked;
            return SchedError::AuthLocked;
        }
        self.last_event = SchedAuditEvent::AuthDenied;
        error
    }

    fn record_auth_success(&mut self) {
        self.consecutive_auth_failures = 0;
    }

    pub fn provision_auth_key(&mut self, key: &[u8; AUTH_KEY_LEN]) -> Result<(), SchedError> {
        self.provision_auth_key_with_epoch(key, 1)
    }

    pub fn provision_auth_key_with_epoch(
        &mut self,
        key: &[u8; AUTH_KEY_LEN],
        epoch: u64,
    ) -> Result<(), SchedError> {
        if epoch == 0 {
            return Err(SchedError::InvalidParameter);
        }
        if self.auth_locked {
            self.auth_denials = self.auth_denials.saturating_add(1);
            self.last_event = SchedAuditEvent::AuthLocked;
            return Err(SchedError::AuthLocked);
        }
        if is_zero_key(key) {
            return Err(self.record_auth_failure(SchedError::ZeroAuthKey));
        }
        if self.key_provisioned {
            return Err(SchedError::KeyAlreadyProvisioned);
        }
        self.auth_key.copy_from_slice(key);
        self.key_epoch = epoch;
        self.key_provisioned = true;
        self.consecutive_auth_failures = 0;
        self.last_event = SchedAuditEvent::KeyProvisioned;
        Ok(())
    }

    pub fn verify_auth_key(&mut self, candidate: &[u8; AUTH_KEY_LEN]) -> Result<(), SchedError> {
        if self.auth_locked {
            self.auth_denials = self.auth_denials.saturating_add(1);
            self.last_event = SchedAuditEvent::AuthLocked;
            return Err(SchedError::AuthLocked);
        }
        if !self.key_provisioned || is_zero_key(&self.auth_key) {
            return Err(self.record_auth_failure(SchedError::KeyNotProvisioned));
        }
        if is_zero_key(candidate) {
            return Err(self.record_auth_failure(SchedError::ZeroAuthKey));
        }
        if !constant_time_eq_32(&self.auth_key, candidate) {
            return Err(self.record_auth_failure(SchedError::AuthMismatch));
        }
        self.record_auth_success();
        Ok(())
    }

    pub fn verify_auth_key_at_epoch(
        &mut self,
        candidate: &[u8; AUTH_KEY_LEN],
        expected_epoch: u64,
    ) -> Result<(), SchedError> {
        if self.auth_locked {
            self.auth_denials = self.auth_denials.saturating_add(1);
            self.last_event = SchedAuditEvent::AuthLocked;
            return Err(SchedError::AuthLocked);
        }
        if !self.key_provisioned || is_zero_key(&self.auth_key) {
            return Err(self.record_auth_failure(SchedError::KeyNotProvisioned));
        }
        if is_zero_key(candidate) {
            return Err(self.record_auth_failure(SchedError::ZeroAuthKey));
        }
        let key_ok = constant_time_eq_32(&self.auth_key, candidate);
        let epoch_ok = expected_epoch == self.key_epoch;
        if !epoch_ok {
            // Preserve AuthLocked if both fail and cross the threshold, otherwise StaleEpoch.
            let err = self.record_auth_failure(SchedError::StaleEpoch);
            return Err(err);
        }
        if !key_ok {
            return Err(self.record_auth_failure(SchedError::AuthMismatch));
        }
        self.record_auth_success();
        Ok(())
    }

    pub fn rotate_auth_key(
        &mut self,
        current: &[u8; AUTH_KEY_LEN],
        next: &[u8; AUTH_KEY_LEN],
    ) -> Result<(), SchedError> {
        let next_epoch = self.key_epoch.saturating_add(1);
        self.rotate_auth_key_to_epoch(current, self.key_epoch, next, next_epoch)
    }

    pub fn rotate_auth_key_to_epoch(
        &mut self,
        current: &[u8; AUTH_KEY_LEN],
        current_epoch: u64,
        next: &[u8; AUTH_KEY_LEN],
        next_epoch: u64,
    ) -> Result<(), SchedError> {
        // Validate `next` parameters before mutating auth failure counters on `current`.
        if next_epoch <= self.key_epoch {
            return Err(SchedError::StaleEpoch);
        }
        if is_zero_key(next) {
            return Err(SchedError::ZeroAuthKey);
        }
        self.verify_auth_key_at_epoch(current, current_epoch)?;
        if constant_time_eq_32(&self.auth_key, next) {
            return Err(SchedError::InvalidParameter);
        }
        scrub_key(&mut self.auth_key);
        self.auth_key.copy_from_slice(next);
        self.key_epoch = next_epoch;
        self.consecutive_auth_failures = 0;
        self.last_event = SchedAuditEvent::KeyRotated;
        Ok(())
    }

    pub fn register_task_auth(
        &mut self,
        auth: &[u8; AUTH_KEY_LEN],
        slot_idx: usize,
        task_id: u64,
        base_prio: u8,
        default_ticks: u32,
    ) -> Result<(), SchedError> {
        self.verify_auth_key(auth)?;
        if slot_idx >= MAX_SCHED_SLOTS || task_id == 0 || default_ticks == 0 {
            return Err(SchedError::InvalidParameter);
        }
        if self.slots[slot_idx].state != SchedSlotState::Idle {
            return Err(SchedError::SlotOccupied);
        }
        let effective = self.clamp_to_ceiling(base_prio);
        let slot = &mut self.slots[slot_idx];
        slot.task_id = task_id;
        slot.base_prio = base_prio;
        slot.effective_prio = effective;
        slot.state = SchedSlotState::Ready;
        slot.wait_ticks = 0;
        slot.remaining_ticks = default_ticks;
        slot.default_ticks = default_ticks;
        slot.fault_code = 0;
        slot.paced_accum_q16 = 0;
        self.ready_mask |= 1u64 << slot_idx;
        self.last_event = SchedAuditEvent::TaskRegistered;
        Ok(())
    }

    pub fn unregister_task_auth(
        &mut self,
        auth: &[u8; AUTH_KEY_LEN],
        slot_idx: usize,
    ) -> Result<(), SchedError> {
        self.verify_auth_key(auth)?;
        if slot_idx >= MAX_SCHED_SLOTS {
            return Err(SchedError::InvalidParameter);
        }
        if self.slots[slot_idx].state == SchedSlotState::Idle {
            return Err(SchedError::InvalidSlotState);
        }
        self.ready_mask &= !(1u64 << slot_idx);
        if self.current_slot == Some(slot_idx) {
            self.current_slot = None;
        }
        self.slots[slot_idx] = SchedSlot::empty();
        self.last_event = SchedAuditEvent::TaskRemoved;
        Ok(())
    }

    pub fn block_slot_auth(
        &mut self,
        auth: &[u8; AUTH_KEY_LEN],
        slot_idx: usize,
    ) -> Result<(), SchedError> {
        self.verify_auth_key(auth)?;
        self.block_slot(slot_idx)
    }

    pub fn unblock_slot_auth(
        &mut self,
        auth: &[u8; AUTH_KEY_LEN],
        slot_idx: usize,
    ) -> Result<(), SchedError> {
        self.verify_auth_key(auth)?;
        self.unblock_slot(slot_idx)
    }

    pub fn fault_slot_auth(
        &mut self,
        auth: &[u8; AUTH_KEY_LEN],
        slot_idx: usize,
        fault_code: u32,
    ) -> Result<(), SchedError> {
        self.verify_auth_key(auth)?;
        self.fault_slot(slot_idx, fault_code)
    }

    fn block_slot(&mut self, slot_idx: usize) -> Result<(), SchedError> {
        if slot_idx >= MAX_SCHED_SLOTS {
            return Err(SchedError::InvalidParameter);
        }
        let state = self.slots[slot_idx].state;
        if state != SchedSlotState::Ready && state != SchedSlotState::Running {
            return Err(SchedError::InvalidSlotState);
        }
        self.ready_mask &= !(1u64 << slot_idx);
        if self.current_slot == Some(slot_idx) {
            self.current_slot = None;
        }
        self.slots[slot_idx].state = SchedSlotState::Blocked;
        self.last_event = SchedAuditEvent::TaskBlocked;
        Ok(())
    }

    fn unblock_slot(&mut self, slot_idx: usize) -> Result<(), SchedError> {
        if slot_idx >= MAX_SCHED_SLOTS {
            return Err(SchedError::InvalidParameter);
        }
        if self.slots[slot_idx].state != SchedSlotState::Blocked {
            return Err(SchedError::InvalidSlotState);
        }
        let effective = self.clamp_to_ceiling(self.slots[slot_idx].base_prio);
        let slot = &mut self.slots[slot_idx];
        slot.state = SchedSlotState::Ready;
        slot.wait_ticks = 0;
        slot.effective_prio = effective;
        if slot.remaining_ticks == 0 {
            slot.remaining_ticks = slot.default_ticks.max(1);
        }
        self.ready_mask |= 1u64 << slot_idx;
        self.last_event = SchedAuditEvent::TaskUnblocked;
        Ok(())
    }

    fn fault_slot(&mut self, slot_idx: usize, fault_code: u32) -> Result<(), SchedError> {
        if slot_idx >= MAX_SCHED_SLOTS {
            return Err(SchedError::InvalidParameter);
        }
        if self.slots[slot_idx].state == SchedSlotState::Idle {
            return Err(SchedError::InvalidSlotState);
        }
        self.ready_mask &= !(1u64 << slot_idx);
        let slot = &mut self.slots[slot_idx];
        slot.state = SchedSlotState::Faulted;
        slot.fault_code = fault_code;
        slot.paced_accum_q16 = 0;
        if self.current_slot == Some(slot_idx) {
            self.current_slot = None;
        }
        self.last_event = SchedAuditEvent::SlotFault;
        Ok(())
    }

    pub fn pick_next_slot(&self) -> Option<usize> {
        let mut mask = self.ready_mask;
        let mut best: Option<(u8, usize, usize)> = None;
        let base_cur = self.cursor % MAX_SCHED_SLOTS;

        while mask != 0 {
            let bit = lowest_bit(mask);
            let idx = bit.trailing_zeros() as usize;
            mask ^= bit;

            let slot = &self.slots[idx];
            if slot.state != SchedSlotState::Ready && slot.state != SchedSlotState::Running {
                continue;
            }
            let dist = (idx + MAX_SCHED_SLOTS - base_cur) % MAX_SCHED_SLOTS;
            let cand_prio = slot.effective_prio;

            let take = match best {
                None => true,
                Some((bp, bd, bi)) => {
                    cand_prio > bp || (cand_prio == bp && (dist < bd || (dist == bd && idx < bi)))
                }
            };
            if take {
                best = Some((cand_prio, dist, idx));
            }
        }
        best.map(|(_, _, idx)| idx)
    }

    pub fn dispatch_tick(&mut self, duty_scale_q16: u32) -> Option<usize> {
        self.tick_count = self.tick_count.saturating_add(1);
        let ceiling = self.age_ceiling;

        let mut age_mask = self.ready_mask;
        while age_mask != 0 {
            let bit = lowest_bit(age_mask);
            let idx = bit.trailing_zeros() as usize;
            age_mask ^= bit;

            let slot = &mut self.slots[idx];
            if slot.state == SchedSlotState::Ready || slot.state == SchedSlotState::Running {
                slot.wait_ticks = slot.wait_ticks.saturating_add(1);
                let boost = (slot.wait_ticks / self.age_interval_ticks).min(u8::MAX as u32) as u8;
                slot.effective_prio = slot.base_prio.saturating_add(boost).min(ceiling);
            }
        }

        if duty_scale_q16 == 0 {
            self.last_event = SchedAuditEvent::ThermalHold;
            return None;
        }

        if let Some(prev) = self.current_slot {
            if prev < MAX_SCHED_SLOTS && self.slots[prev].state == SchedSlotState::Running {
                self.slots[prev].state = SchedSlotState::Ready;
            }
        }
        self.current_slot = None;

        let next = self.pick_next_slot()?;
        let duty = duty_scale_q16.min(Q16_UNIT);
        let slot = &mut self.slots[next];

        let (consume, accum) = if duty == Q16_UNIT {
            (true, 0)
        } else {
            let budget = slot.paced_accum_q16 + duty;
            if budget >= Q16_UNIT {
                (true, budget - Q16_UNIT)
            } else {
                (false, budget)
            }
        };
        slot.paced_accum_q16 = accum;

        let remaining = if slot.remaining_ticks == 0 {
            slot.default_ticks.max(1)
        } else {
            slot.remaining_ticks
        };
        let after = if consume { remaining - 1 } else { remaining };

        slot.wait_ticks = 0;
        slot.effective_prio = slot.base_prio.min(ceiling);
        self.cursor = (next + 1) % MAX_SCHED_SLOTS;

        if consume && after == 0 {
            slot.state = SchedSlotState::Ready;
            slot.remaining_ticks = slot.default_ticks.max(1);
            self.current_slot = None;
        } else {
            slot.state = SchedSlotState::Running;
            slot.remaining_ticks = after;
            self.current_slot = Some(next);
        }

        self.last_event = if duty < Q16_UNIT {
            SchedAuditEvent::ThermalPaced
        } else {
            SchedAuditEvent::TaskDispatched
        };
        Some(next)
    }

    pub fn validate_invariants(&self) -> Result<(), SchedError> {
        if self.cursor >= MAX_SCHED_SLOTS || self.age_interval_ticks == 0 || self.age_ceiling == 0
        {
            return Err(SchedError::InvariantViolation);
        }
        if self.key_provisioned && self.key_epoch == 0 {
            return Err(SchedError::InvariantViolation);
        }
        if !self.key_provisioned && self.key_epoch != 0 {
            return Err(SchedError::InvariantViolation);
        }
        if self.auth_locked && self.consecutive_auth_failures < MAX_AUTH_FAILURES_BEFORE_LOCK {
            return Err(SchedError::InvariantViolation);
        }
        let mut running_count = 0usize;
        for i in 0..MAX_SCHED_SLOTS {
            let bit = (self.ready_mask & (1u64 << i)) != 0;
            let state = self.slots[i].state;
            let runnable = state == SchedSlotState::Ready || state == SchedSlotState::Running;
            if state == SchedSlotState::Running {
                running_count += 1;
            }
            if bit != runnable || self.slots[i].paced_accum_q16 >= Q16_UNIT {
                return Err(SchedError::InvariantViolation);
            }
            if state == SchedSlotState::Idle
                && (self.slots[i].task_id != 0 || self.slots[i].default_ticks != 0)
            {
                return Err(SchedError::InvariantViolation);
            }
            if state != SchedSlotState::Idle
                && (self.slots[i].task_id == 0 || self.slots[i].default_ticks == 0)
            {
                return Err(SchedError::InvariantViolation);
            }
        }
        match self.current_slot {
            Some(i)
                if i < MAX_SCHED_SLOTS
                    && self.slots[i].state == SchedSlotState::Running
                    && running_count == 1 => {}
            Some(_) => return Err(SchedError::InvariantViolation),
            None if running_count == 0 => {}
            None => return Err(SchedError::InvariantViolation),
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn set_test_counters(&mut self, tick_count: u64, auth_denials: u64, cursor: usize) {
        self.tick_count = tick_count;
        self.auth_denials = auth_denials;
        self.cursor = cursor % MAX_SCHED_SLOTS;
    }

    #[cfg(test)]
    pub(crate) fn set_slot_remaining_ticks_for_test(&mut self, slot_idx: usize, ticks: u32) {
        if slot_idx < MAX_SCHED_SLOTS {
            self.slots[slot_idx].remaining_ticks = ticks;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const KEY_A: [u8; AUTH_KEY_LEN] = [0xA5; AUTH_KEY_LEN];
    const KEY_B: [u8; AUTH_KEY_LEN] = [0x5A; AUTH_KEY_LEN];
    const ZERO_KEY: [u8; AUTH_KEY_LEN] = [0x00; AUTH_KEY_LEN];

    struct Lcg(u64);
    impl Lcg {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
            self.0
        }
        fn gen_range(&mut self, upper: u64) -> u64 {
            self.next_u64() % upper
        }
        fn range_inclusive(&mut self, low: u64, high: u64) -> u64 {
            low + self.gen_range(high - low + 1)
        }
    }

    fn make_sched(interval: u32, ceiling: u8) -> DeterministicScheduler {
        let mut s = DeterministicScheduler::new(interval, ceiling);
        assert_eq!(s.provision_auth_key(&KEY_A), Ok(()));
        s
    }

    fn naive_reference_pick(sched: &DeterministicScheduler) -> Option<usize> {
        let base_cur = sched.cursor() % MAX_SCHED_SLOTS;
        let mut best: Option<(u8, usize, usize)> = None;
        for i in 0..MAX_SCHED_SLOTS {
            let slot = sched.slot(i).unwrap();
            if slot.state() != SchedSlotState::Ready && slot.state() != SchedSlotState::Running {
                continue;
            }
            let dist = (i + MAX_SCHED_SLOTS - base_cur) % MAX_SCHED_SLOTS;
            let prio = slot.effective_priority();
            let take = match best {
                None => true,
                Some((bp, bd, bi)) => {
                    prio > bp || (prio == bp && (dist < bd || (dist == bd && i < bi)))
                }
            };
            if take {
                best = Some((prio, dist, i));
            }
        }
        best.map(|(_, _, i)| i)
    }

    #[test]
    fn test_enum_values_and_key_length_validation() {
        assert_eq!(SchedSlotState::Idle as u8, 0);
        assert_eq!(SchedSlotState::Faulted as u8, 4);
        assert_eq!(SchedAuditEvent::None as u8, 0);
        assert_eq!(SchedAuditEvent::KeyRotated as u8, 11);
        assert_eq!(SchedAuditEvent::AuthLocked as u8, 12);
        assert_eq!(SchedError::InvalidParameter as u8, 1);
        assert_eq!(SchedError::InvariantViolation as u8, 8);
        assert_eq!(SchedError::AuthLocked as u8, 9);
        assert_eq!(SchedError::StaleEpoch as u8, 10);
        assert_eq!(core::mem::size_of::<SchedSlot>(), 128);
        assert_eq!(core::mem::align_of::<SchedSlot>(), 128);
    }

    #[test]
    fn test_auth_provisioning_rotation_denials_and_saturation() {
        let mut s = DeterministicScheduler::new(1, 10);
        assert_eq!(s.verify_auth_key(&KEY_A), Err(SchedError::KeyNotProvisioned));
        assert_eq!(
            s.rotate_auth_key(&KEY_A, &KEY_B),
            Err(SchedError::KeyNotProvisioned)
        );
        assert_eq!(s.provision_auth_key(&ZERO_KEY), Err(SchedError::ZeroAuthKey));
        assert_eq!(s.auth_denials(), 3);

        assert_eq!(s.provision_auth_key(&KEY_A), Ok(()));
        assert_eq!(s.key_epoch(), 1);
        assert_eq!(
            s.provision_auth_key(&KEY_B),
            Err(SchedError::KeyAlreadyProvisioned)
        );
        assert_eq!(s.verify_auth_key(&ZERO_KEY), Err(SchedError::ZeroAuthKey));
        assert_eq!(s.verify_auth_key(&KEY_B), Err(SchedError::AuthMismatch));
        assert_eq!(
            s.rotate_auth_key(&KEY_B, &KEY_B),
            Err(SchedError::AuthMismatch)
        );
        assert_eq!(
            s.rotate_auth_key(&KEY_A, &ZERO_KEY),
            Err(SchedError::ZeroAuthKey)
        );
        assert_eq!(s.auth_denials(), 7);

        assert_eq!(s.rotate_auth_key(&KEY_A, &KEY_B), Ok(()));
        assert_eq!(s.key_epoch(), 2);
        assert_eq!(s.last_event(), SchedAuditEvent::KeyRotated);
        assert_eq!(s.verify_auth_key(&KEY_A), Err(SchedError::AuthMismatch));
        assert_eq!(
            s.rotate_auth_key(&KEY_A, &KEY_A),
            Err(SchedError::AuthMismatch)
        );
        assert_eq!(s.verify_auth_key(&KEY_B), Ok(()));

        let tick = s.tick_count();
        let cur = s.cursor();
        s.set_test_counters(tick, u64::MAX, cur);
        assert_eq!(s.verify_auth_key(&KEY_A), Err(SchedError::AuthMismatch));
        assert_eq!(s.auth_denials(), u64::MAX);
        assert_eq!(s.validate_invariants(), Ok(()));
    }

    #[test]
    fn test_epoch_verification_and_lockout_threshold() {
        let mut s = DeterministicScheduler::new(1, 10);
        assert_eq!(
            s.provision_auth_key_with_epoch(&KEY_A, 0),
            Err(SchedError::InvalidParameter)
        );
        assert_eq!(s.provision_auth_key_with_epoch(&KEY_A, 5), Ok(()));
        assert_eq!(
            s.verify_auth_key_at_epoch(&KEY_A, 4),
            Err(SchedError::StaleEpoch)
        );
        assert_eq!(s.verify_auth_key_at_epoch(&KEY_A, 5), Ok(()));
        assert_eq!(
            s.rotate_auth_key_to_epoch(&KEY_A, 5, &KEY_B, 5),
            Err(SchedError::StaleEpoch)
        );
        assert_eq!(
            s.rotate_auth_key_to_epoch(&KEY_A, 5, &KEY_A, 6),
            Err(SchedError::InvalidParameter)
        );
        assert_eq!(s.rotate_auth_key_to_epoch(&KEY_A, 5, &KEY_B, 9), Ok(()));
        assert_eq!(s.key_epoch(), 9);

        for _ in 0..MAX_AUTH_FAILURES_BEFORE_LOCK {
            let _ = s.verify_auth_key(&KEY_A);
        }
        assert!(s.is_auth_locked());
        assert_eq!(s.last_event(), SchedAuditEvent::AuthLocked);
        assert_eq!(s.verify_auth_key(&KEY_B), Err(SchedError::AuthLocked));
        assert_eq!(
            s.verify_auth_key_at_epoch(&KEY_B, 9),
            Err(SchedError::AuthLocked)
        );
        assert_eq!(
            s.provision_auth_key_with_epoch(&KEY_A, 10),
            Err(SchedError::AuthLocked)
        );
        assert_eq!(s.validate_invariants(), Ok(()));
    }

    #[test]
    fn test_auth_failure_counter_resets_on_success_before_lockout() {
        let mut s = make_sched(2, 20);
        for _ in 0..(MAX_AUTH_FAILURES_BEFORE_LOCK - 1) {
            assert_eq!(s.verify_auth_key(&KEY_B), Err(SchedError::AuthMismatch));
        }
        assert!(!s.is_auth_locked());
        assert_eq!(
            s.consecutive_auth_failures(),
            MAX_AUTH_FAILURES_BEFORE_LOCK - 1
        );

        assert_eq!(s.verify_auth_key(&KEY_A), Ok(()));
        assert_eq!(s.consecutive_auth_failures(), 0);
        assert!(!s.is_auth_locked());
        assert_eq!(s.validate_invariants(), Ok(()));
    }

    #[test]
    fn test_rotate_to_epoch_rejects_stale_and_zero_keys() {
        let mut s = DeterministicScheduler::new(2, 20);
        assert_eq!(s.provision_auth_key_with_epoch(&KEY_A, 3), Ok(()));
        assert_eq!(
            s.rotate_auth_key_to_epoch(&KEY_A, 2, &KEY_B, 4),
            Err(SchedError::StaleEpoch)
        );
        assert_eq!(
            s.rotate_auth_key_to_epoch(&KEY_A, 3, &ZERO_KEY, 4),
            Err(SchedError::ZeroAuthKey)
        );
        assert_eq!(s.key_epoch(), 3);
        assert_eq!(s.validate_invariants(), Ok(()));
    }

    #[test]
    fn test_auth_gated_slot_mutations() {
        let mut s = make_sched(2, 20);
        assert_eq!(s.register_task_auth(&KEY_A, 0, 1, 5, 3), Ok(()));
        assert_eq!(s.block_slot_auth(&KEY_B, 0), Err(SchedError::AuthMismatch));
        assert_eq!(s.block_slot_auth(&KEY_A, 0), Ok(()));
        assert_eq!(s.unblock_slot_auth(&KEY_B, 0), Err(SchedError::AuthMismatch));
        assert_eq!(s.unblock_slot_auth(&KEY_A, 0), Ok(()));
        assert_eq!(
            s.fault_slot_auth(&KEY_B, 0, 0xBAD),
            Err(SchedError::AuthMismatch)
        );
        assert_eq!(s.fault_slot_auth(&KEY_A, 0, 0xBAD), Ok(()));
        assert_eq!(s.validate_invariants(), Ok(()));
    }

    #[test]
    fn test_failed_auth_overwrites_last_audit_event() {
        let mut s = make_sched(2, 20);
        assert_eq!(s.register_task_auth(&KEY_A, 0, 1, 5, 3), Ok(()));
        assert_eq!(s.dispatch_tick(Q16_UNIT / 2), Some(0));
        assert_eq!(s.last_event(), SchedAuditEvent::ThermalPaced);
        assert_eq!(s.verify_auth_key(&KEY_B), Err(SchedError::AuthMismatch));
        assert_eq!(s.last_event(), SchedAuditEvent::AuthDenied);
        assert_eq!(s.validate_invariants(), Ok(()));
    }

    #[test]
    fn test_caller_buffer_mutation_does_not_alias_key() {
        let mut buf = KEY_A;
        let mut s = DeterministicScheduler::new(1, 10);
        assert_eq!(s.provision_auth_key(&buf), Ok(()));
        buf = ZERO_KEY;
        core::hint::black_box(&buf);
        assert_eq!(s.verify_auth_key(&KEY_A), Ok(()));

        let mut next_buf = KEY_B;
        assert_eq!(s.rotate_auth_key(&KEY_A, &next_buf), Ok(()));
        next_buf = [0xFF; AUTH_KEY_LEN];
        core::hint::black_box(&next_buf);
        assert_eq!(s.verify_auth_key(&KEY_B), Ok(()));
        assert_eq!(s.validate_invariants(), Ok(()));
    }

    #[test]
    fn test_empty_scheduler_dispatch_and_hold() {
        let mut s = make_sched(2, 20);
        assert_eq!(s.dispatch_tick(0), None);
        assert_eq!(s.last_event(), SchedAuditEvent::ThermalHold);
        assert_eq!(s.dispatch_tick(Q16_UNIT), None);
        assert_eq!(s.current_slot(), None);
        assert_eq!(s.cursor(), 0);
        assert_eq!(s.validate_invariants(), Ok(()));
    }

    #[test]
    fn test_slot_boundaries_capacity_and_reuse_after_removal() {
        let mut s = make_sched(2, 20);
        for bad in [MAX_SCHED_SLOTS, 10_000] {
            assert_eq!(
                s.register_task_auth(&KEY_A, bad, 1, 1, 1),
                Err(SchedError::InvalidParameter)
            );
            assert_eq!(
                s.unregister_task_auth(&KEY_A, bad),
                Err(SchedError::InvalidParameter)
            );
            assert_eq!(
                s.block_slot_auth(&KEY_A, bad),
                Err(SchedError::InvalidParameter)
            );
            assert_eq!(
                s.unblock_slot_auth(&KEY_A, bad),
                Err(SchedError::InvalidParameter)
            );
            assert_eq!(
                s.fault_slot_auth(&KEY_A, bad, 1),
                Err(SchedError::InvalidParameter)
            );
        }

        for i in 0..MAX_SCHED_SLOTS {
            assert_eq!(
                s.register_task_auth(&KEY_A, i, (i as u64) + 1, ((i % 20) + 1) as u8, 2),
                Ok(())
            );
        }
        assert_eq!(s.ready_mask(), u64::MAX);
        assert_eq!(
            s.register_task_auth(&KEY_A, 63, 999, 1, 1),
            Err(SchedError::SlotOccupied)
        );
        assert_eq!(s.validate_invariants(), Ok(()));

        for i in 0..MAX_SCHED_SLOTS {
            assert_eq!(s.unregister_task_auth(&KEY_A, i), Ok(()));
        }
        assert_eq!(s.ready_mask(), 0);
        assert_eq!(s.register_task_auth(&KEY_A, 63, 4096, 8, 3), Ok(()));
        assert_eq!(s.slot(63).unwrap().task_id(), 4096);
        assert_eq!(s.validate_invariants(), Ok(()));
    }

    #[test]
    fn test_state_transition_matrix_and_audit_trail() {
        let states = [
            SchedSlotState::Idle,
            SchedSlotState::Ready,
            SchedSlotState::Running,
            SchedSlotState::Blocked,
            SchedSlotState::Faulted,
        ];
        for state in states {
            let mut s = make_sched(2, 20);
            if state != SchedSlotState::Idle {
                assert_eq!(s.register_task_auth(&KEY_A, 0, 1, 5, 3), Ok(()));
                assert_eq!(s.last_event(), SchedAuditEvent::TaskRegistered);
            }
            match state {
                SchedSlotState::Running => {
                    assert_eq!(s.dispatch_tick(Q16_UNIT / 2), Some(0));
                    assert_eq!(s.last_event(), SchedAuditEvent::ThermalPaced);
                }
                SchedSlotState::Blocked => {
                    assert_eq!(s.block_slot_auth(&KEY_A, 0), Ok(()));
                    assert_eq!(s.last_event(), SchedAuditEvent::TaskBlocked);
                }
                SchedSlotState::Faulted => {
                    assert_eq!(s.fault_slot_auth(&KEY_A, 0, 0xBAD), Ok(()));
                    assert_eq!(s.last_event(), SchedAuditEvent::SlotFault);
                }
                _ => {}
            }

            assert_eq!(s.slot(0).unwrap().state(), state);
            match state {
                SchedSlotState::Idle => {
                    assert_eq!(
                        s.block_slot_auth(&KEY_A, 0),
                        Err(SchedError::InvalidSlotState)
                    );
                    assert_eq!(
                        s.unblock_slot_auth(&KEY_A, 0),
                        Err(SchedError::InvalidSlotState)
                    );
                    assert_eq!(
                        s.fault_slot_auth(&KEY_A, 0, 1),
                        Err(SchedError::InvalidSlotState)
                    );
                    assert_eq!(
                        s.unregister_task_auth(&KEY_A, 0),
                        Err(SchedError::InvalidSlotState)
                    );
                }
                SchedSlotState::Ready | SchedSlotState::Running => {
                    assert_eq!(
                        s.unblock_slot_auth(&KEY_A, 0),
                        Err(SchedError::InvalidSlotState)
                    );
                    assert_eq!(s.fault_slot_auth(&KEY_A, 0, 0xF001), Ok(()));
                }
                SchedSlotState::Blocked => {
                    assert_eq!(
                        s.block_slot_auth(&KEY_A, 0),
                        Err(SchedError::InvalidSlotState)
                    );
                    assert_eq!(s.fault_slot_auth(&KEY_A, 0, 0xF002), Ok(()));
                }
                SchedSlotState::Faulted => {
                    assert_eq!(
                        s.block_slot_auth(&KEY_A, 0),
                        Err(SchedError::InvalidSlotState)
                    );
                    assert_eq!(
                        s.unblock_slot_auth(&KEY_A, 0),
                        Err(SchedError::InvalidSlotState)
                    );
                    assert_eq!(s.fault_slot_auth(&KEY_A, 0, 0xF003), Ok(()));
                    assert_eq!(s.slot(0).unwrap().fault_code(), 0xF003);
                    assert_eq!(s.unregister_task_auth(&KEY_A, 0), Ok(()));
                    assert_eq!(s.last_event(), SchedAuditEvent::TaskRemoved);
                }
            }
            assert_eq!(s.validate_invariants(), Ok(()));
        }
    }

    #[test]
    fn test_unblock_zero_remaining_replenishes_budget() {
        let mut s = make_sched(2, 20);
        assert_eq!(s.register_task_auth(&KEY_A, 0, 1, 5, 4), Ok(()));
        assert_eq!(s.block_slot_auth(&KEY_A, 0), Ok(()));
        s.set_slot_remaining_ticks_for_test(0, 0);
        assert_eq!(s.unblock_slot_auth(&KEY_A, 0), Ok(()));
        assert_eq!(s.slot(0).unwrap().remaining_ticks(), 4);
        assert_eq!(s.validate_invariants(), Ok(()));
    }

    #[test]
    fn test_cursor_wrap_aging_hold_preemption_and_tick_saturation() {
        let mut s = make_sched(1, 20);
        s.set_test_counters(0, 0, MAX_SCHED_SLOTS - 1);
        assert_eq!(s.register_task_auth(&KEY_A, 0, 10, 5, 4), Ok(()));
        assert_eq!(s.register_task_auth(&KEY_A, 63, 11, 5, 4), Ok(()));
        assert_eq!(s.pick_next_slot(), Some(63));
        assert_eq!(s.dispatch_tick(Q16_UNIT), Some(63));
        assert_eq!(s.cursor(), 0);

        for _ in 0..5 {
            assert_eq!(s.dispatch_tick(0), None);
        }
        assert_eq!(s.last_event(), SchedAuditEvent::ThermalHold);
        assert!(s.slot(0).unwrap().effective_priority() <= 20);

        let denials = s.auth_denials();
        let cur = s.cursor();
        s.set_test_counters(u64::MAX, denials, cur);
        assert_eq!(s.dispatch_tick(0), None);
        assert_eq!(s.tick_count(), u64::MAX);
        assert_eq!(s.dispatch_tick(Q16_UNIT), Some(0));
        assert_eq!(s.tick_count(), u64::MAX);
        assert_eq!(s.validate_invariants(), Ok(()));
    }

    #[test]
    fn test_equal_priority_rotation_no_starvation() {
        let mut s = make_sched(10_000, 255);
        let slots = [1usize, 9, 23, 63];
        for idx in slots {
            assert_eq!(
                s.register_task_auth(&KEY_A, idx, (idx as u64) + 100, 10, 50),
                Ok(())
            );
        }
        let mut seen = [0usize; 4];
        for item in &mut seen {
            let chosen = s.dispatch_tick(Q16_UNIT).unwrap();
            *item = chosen;
            assert_eq!(s.validate_invariants(), Ok(()));
        }
        seen.sort_unstable();
        assert_eq!(seen, slots);
    }

    #[test]
    fn test_preemption_demotes_previous_running_slot() {
        let mut s = make_sched(10_000, 255);
        assert_eq!(s.register_task_auth(&KEY_A, 0, 1, 5, 5), Ok(()));
        assert_eq!(s.dispatch_tick(Q16_UNIT / 2), Some(0));
        assert_eq!(s.current_slot(), Some(0));
        assert_eq!(s.slot(0).unwrap().state(), SchedSlotState::Running);

        assert_eq!(s.register_task_auth(&KEY_A, 1, 2, 20, 5), Ok(()));
        assert_eq!(s.dispatch_tick(Q16_UNIT), Some(1));
        assert_eq!(s.current_slot(), Some(1));
        assert_eq!(s.slot(0).unwrap().state(), SchedSlotState::Ready);
        assert_eq!(s.slot(1).unwrap().state(), SchedSlotState::Running);
        assert_eq!(s.validate_invariants(), Ok(()));
    }

    #[test]
    fn test_q16_pacing_non_dyadic_clamping_and_metamorphic_checks() {
        let mut s = make_sched(10, 20);
        assert_eq!(s.register_task_auth(&KEY_A, 7, 77, 12, 9), Ok(()));
        let third = Q16_UNIT / 3;

        assert_eq!(s.dispatch_tick(third), Some(7));
        assert_eq!(s.slot(7).unwrap().remaining_ticks(), 9);
        assert_eq!(s.slot(7).unwrap().paced_accumulator_q16(), third);

        assert_eq!(s.dispatch_tick(third), Some(7));
        assert_eq!(s.slot(7).unwrap().remaining_ticks(), 9);
        assert_eq!(s.slot(7).unwrap().paced_accumulator_q16(), third * 2);

        assert_eq!(s.dispatch_tick(third), Some(7));
        assert_eq!(s.slot(7).unwrap().remaining_ticks(), 9);
        assert_eq!(s.slot(7).unwrap().paced_accumulator_q16(), third * 3);

        assert_eq!(s.dispatch_tick(third), Some(7));
        assert_eq!(s.slot(7).unwrap().remaining_ticks(), 8);
        assert_eq!(
            s.slot(7).unwrap().paced_accumulator_q16(),
            (third * 4) - Q16_UNIT
        );

        assert_eq!(s.block_slot_auth(&KEY_A, 7), Ok(()));
        assert_eq!(s.unblock_slot_auth(&KEY_A, 7), Ok(()));
        assert_eq!(s.slot(7).unwrap().remaining_ticks(), 8);

        assert_eq!(s.dispatch_tick(u32::MAX), Some(7));
        assert_eq!(s.last_event(), SchedAuditEvent::TaskDispatched);
        assert_eq!(s.slot(7).unwrap().paced_accumulator_q16(), 0);

        assert_eq!(s.fault_slot_auth(&KEY_A, 7, 0xE001), Ok(()));
        assert_eq!(s.slot(7).unwrap().paced_accumulator_q16(), 0);
        assert_eq!(s.current_slot(), None);

        let bases = [0u32, 1, 2, 10, 65_536, u32::MAX];
        let duties = [
            0u32,
            1,
            Q16_UNIT / 4,
            Q16_UNIT / 2,
            Q16_UNIT - 1,
            Q16_UNIT,
            Q16_UNIT + 123,
            u32::MAX,
        ];
        for b in bases {
            let mut prev = 0u32;
            for d in duties {
                let cur = DeterministicScheduler::scale_ticks_q16(b, d);
                assert!(cur >= prev);
                prev = cur;
                if d >= Q16_UNIT {
                    assert_eq!(cur, DeterministicScheduler::scale_ticks_q16(b, Q16_UNIT));
                }
            }
        }
    }

    #[test]
    fn test_internal_slot_mutations_remain_reachable_in_module() {
        let mut s = make_sched(2, 20);
        assert_eq!(s.register_task_auth(&KEY_A, 0, 1, 5, 3), Ok(()));
        assert_eq!(s.block_slot(0), Ok(()));
        assert_eq!(s.unblock_slot(0), Ok(()));
        assert_eq!(s.fault_slot(0, 0x99), Ok(()));
        assert_eq!(s.validate_invariants(), Ok(()));
    }

    #[test]
    fn test_differential_oracle_replay_and_fuzzing() {
        fn run_trace(seed: u64) -> DeterministicScheduler {
            let mut rng = Lcg(seed.wrapping_add(1));
            let interval = rng.range_inclusive(1, 12) as u32;
            let ceiling = rng.range_inclusive(1, 255) as u8;
            let mut s = make_sched(interval, ceiling);

            for _ in 0..500 {
                let op = rng.gen_range(7);
                let idx = rng.gen_range(MAX_SCHED_SLOTS as u64) as usize;
                match op {
                    0 => {
                        let prio = rng.gen_range(256) as u8;
                        let ticks = rng.range_inclusive(1, 30) as u32;
                        let _ = s.register_task_auth(&KEY_A, idx, (idx as u64) + 1, prio, ticks);
                    }
                    1 => {
                        let _ = s.block_slot_auth(&KEY_A, idx);
                    }
                    2 => {
                        let _ = s.unblock_slot_auth(&KEY_A, idx);
                    }
                    3 => {
                        let _ = s.unregister_task_auth(&KEY_A, idx);
                    }
                    4 => {
                        let code = rng.range_inclusive(1, 10_000) as u32;
                        let _ = s.fault_slot_auth(&KEY_A, idx, code);
                    }
                    5 => {
                        let _ = s.dispatch_tick(Q16_UNIT);
                    }
                    _ => {
                        let duty = rng.gen_range((Q16_UNIT as u64) + 1) as u32;
                        let _ = s.dispatch_tick(duty);
                    }
                }
                assert_eq!(s.pick_next_slot(), naive_reference_pick(&s));
                assert_eq!(s.validate_invariants(), Ok(()));
            }
            s
        }

        for seed in 0..50u64 {
            let a = run_trace(seed);
            let b = run_trace(seed);
            assert_eq!(a.tick_count(), b.tick_count());
            assert_eq!(a.ready_mask(), b.ready_mask());
            assert_eq!(a.cursor(), b.cursor());
            assert_eq!(a.current_slot(), b.current_slot());
            assert_eq!(a.auth_denials(), b.auth_denials());
            assert_eq!(a.last_event(), b.last_event());
            for i in 0..MAX_SCHED_SLOTS {
                assert_eq!(a.slot(i), b.slot(i));
            }
        }
    }
}
