//! Architecture-agnostic `#![no_std]` deterministic scheduler, epoch-bound
//! capability auth/lockout state machine, SMP bring-up, and trap/context engine.
//!
//! Designed to compile both as a standalone crate root and as `crate::deterministic`
//! under `rustc`, `clippy -D warnings`, `miri`, `cargo-kani`, and QEMU `aarch64`.

use core::cell::UnsafeCell;
use core::mem::{offset_of, size_of};
#[cfg(all(not(test), not(feature = "std"), target_os = "none"))]
use core::ptr::NonNull;
#[cfg(all(target_arch = "x86_64", target_os = "none"))]
use core::ptr::read_volatile;
use core::ptr::write_volatile;
use core::sync::atomic::{compiler_fence, AtomicBool, AtomicU64, AtomicUsize, Ordering};

pub const MAX_SCHED_SLOTS: usize = 64;
pub const MAX_CORES: usize = 8;
pub const MAX_RAM_REGIONS: usize = 16;
pub const MAX_MMIO_REGIONS: usize = 16;
pub const AUTH_KEY_LEN: usize = 32;
pub const SEALED_KEY_LEN: usize = 64;
pub const CACHE_LINE_BYTES: usize = 128;
pub const Q16_UNIT: u32 = 65_536;
pub const Q16_HALF: u32 = 32_768;
pub const CORE_STACK_BYTES: usize = 16 * 1024;
pub const PSCI_CPU_ON_64: u64 = 0xC400_0003;
pub const MAX_AUTH_FAILURES_BEFORE_LOCK: u64 = 16;

const _: () = assert!(MAX_SCHED_SLOTS == 64);

#[cfg(all(not(test), not(feature = "std"), target_os = "none"))]
unsafe extern "C" {
    static __stack_top: u8;
    static mut __bss_start: u8;
    static mut __bss_end: u8;
}

#[inline(always)]
#[allow(clippy::manual_isolate_lowest_one)]
const fn lowest_bit(mask: u64) -> u64 {
    mask & mask.wrapping_neg()
}

#[inline(always)]
pub fn halt_forever() -> ! {
    arch_hooks::halt_forever()
}

// ---------------------------------------------------------------------------
// 1. Architecture-Agnostic Hook Layer
// ---------------------------------------------------------------------------

pub type CoreIdFn = extern "C" fn() -> u32;
pub type TimerRearmFn = extern "C" fn(irq_id: u32, interval_ticks: u64, eoir_addr: u64, flags: u64);
pub type SmpWakeFn = extern "C" fn(hw_cpu_id: u64, entry_addr: u64, context_id: u64) -> i64;
pub type StackInitFn = extern "C" fn(stack_top: u64, entry_pc: u64, arg0: u64) -> u64;

#[derive(Copy, Clone)]
pub enum CoreIdProvider {
    DeclaredSingleCore,
    ArchNative,
    Custom(CoreIdFn),
}

#[derive(Copy, Clone)]
pub struct ArchHooks {
    pub core_id: CoreIdProvider,
    pub timer_rearm: Option<TimerRearmFn>,
    pub smp_wake: Option<SmpWakeFn>,
    pub stack_init: Option<StackInitFn>,
}

impl ArchHooks {
    pub const fn default_for_target() -> Self {
        Self {
            core_id: CoreIdProvider::ArchNative,
            timer_rearm: Some(arch_hooks::default_timer_rearm),
            smp_wake: Some(arch_hooks::default_smp_wake),
            stack_init: Some(arch_hooks::default_stack_init),
        }
    }
}

static CORE_ID_MODE: AtomicU64 = AtomicU64::new(1);
static CUSTOM_CORE_ID_FN: AtomicUsize = AtomicUsize::new(0);
static TIMER_REARM_FN: AtomicUsize = AtomicUsize::new(0);
static SMP_WAKE_FN: AtomicUsize = AtomicUsize::new(0);
static STACK_INIT_FN: AtomicUsize = AtomicUsize::new(0);
static HOOKS_INITIALIZED: AtomicBool = AtomicBool::new(false);
#[cfg(all(not(test), not(feature = "std"), target_os = "none"))]
static BSS_READY: AtomicBool = AtomicBool::new(false);

fn ensure_default_hooks_installed() {
    if !HOOKS_INITIALIZED.load(Ordering::Acquire) {
        install_arch_hooks(ArchHooks::default_for_target());
    }
}

pub fn install_arch_hooks(hooks: ArchHooks) {
    match hooks.core_id {
        CoreIdProvider::DeclaredSingleCore => {
            CUSTOM_CORE_ID_FN.store(0, Ordering::Release);
            CORE_ID_MODE.store(0, Ordering::Release);
        }
        CoreIdProvider::ArchNative => {
            CUSTOM_CORE_ID_FN.store(0, Ordering::Release);
            CORE_ID_MODE.store(1, Ordering::Release);
        }
        CoreIdProvider::Custom(f) => {
            CUSTOM_CORE_ID_FN.store(f as usize, Ordering::Release);
            CORE_ID_MODE.store(2, Ordering::Release);
        }
    }
    TIMER_REARM_FN.store(hooks.timer_rearm.map_or(0, |f| f as usize), Ordering::Release);
    SMP_WAKE_FN.store(hooks.smp_wake.map_or(0, |f| f as usize), Ordering::Release);
    STACK_INIT_FN.store(hooks.stack_init.map_or(0, |f| f as usize), Ordering::Release);
    HOOKS_INITIALIZED.store(true, Ordering::Release);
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
    QuantumReloaded = 13,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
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
    HardwareProfileInvalid = 13,
    RegionOverlap = 15,
    NotInitialized = 16,
    UnverifiedSocMmio = 17,
    CoreIdProviderMissing = 18,
    RotBackendFailed = 19,
}

pub fn resolve_core_id() -> Result<u32, SchedError> {
    match CORE_ID_MODE.load(Ordering::Acquire) {
        0 => Ok(0),
        1 => arch_hooks::native_core_id(),
        2 => {
            let addr = CUSTOM_CORE_ID_FN.load(Ordering::Acquire);
            if addr == 0 {
                return Err(SchedError::CoreIdProviderMissing);
            }
            let f: CoreIdFn = unsafe { core::mem::transmute(addr) };
            Ok(f())
        }
        _ => Err(SchedError::CoreIdProviderMissing),
    }
}

#[inline(always)]
fn current_core_slot() -> usize {
    resolve_core_id().unwrap_or(0) as usize % MAX_CORES
}

mod arch_hooks {
    use super::*;

    #[inline(always)]
    pub fn halt_forever() -> ! {
        loop {
            #[cfg(all(target_arch = "aarch64", target_os = "none"))]
            unsafe {
                core::arch::asm!("wfi", options(nomem, nostack));
            }
            #[cfg(all(target_arch = "arm", target_os = "none"))]
            unsafe {
                core::arch::asm!("wfi", options(nomem, nostack));
            }
            #[cfg(all(target_arch = "x86_64", target_os = "none"))]
            unsafe {
                core::arch::asm!("cli; hlt", options(nomem, nostack));
            }
            #[cfg(all(target_arch = "riscv64", target_os = "none"))]
            unsafe {
                core::arch::asm!("wfi", options(nomem, nostack));
            }
            #[cfg(not(all(
                target_os = "none",
                any(
                    target_arch = "aarch64",
                    target_arch = "arm",
                    target_arch = "x86_64",
                    target_arch = "riscv64"
                )
            )))]
            core::hint::spin_loop();
        }
    }

    #[inline(always)]
    pub unsafe fn mask_irqs() -> usize {
        #[cfg(all(target_arch = "aarch64", target_os = "none"))]
        {
            let saved: usize;
            core::arch::asm!(
                "mrs {s}, daif",
                "msr daifset, #0xf",
                "isb",
                s = out(reg) saved,
                options(nomem, nostack)
            );
            saved
        }
        #[cfg(all(target_arch = "arm", target_os = "none"))]
        {
            let saved: usize;
            core::arch::asm!(
                "mrs {s}, primask",
                "cpsid i",
                "isb",
                s = out(reg) saved,
                options(nomem, nostack)
            );
            saved
        }
        #[cfg(all(target_arch = "x86_64", target_os = "none"))]
        {
            let flags: usize;
            core::arch::asm!("pushfq; pop {f}; cli", f = out(reg) flags, options(nomem));
            flags
        }
        #[cfg(all(target_arch = "riscv64", target_os = "none"))]
        {
            let status: usize;
            core::arch::asm!("csrrc {s}, sstatus, 2", s = out(reg) status, options(nomem, nostack));
            status
        }
        #[cfg(not(all(
            target_os = "none",
            any(
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "x86_64",
                target_arch = "riscv64"
            )
        )))]
        {
            compiler_fence(Ordering::SeqCst);
            1
        }
    }

    #[inline(always)]
    pub unsafe fn restore_irqs(saved: usize, was_enabled: bool) {
        if !was_enabled {
            return;
        }
        #[cfg(all(target_arch = "aarch64", target_os = "none"))]
        core::arch::asm!("msr daif, {s}", "isb", s = in(reg) saved, options(nomem, nostack));
        #[cfg(all(target_arch = "arm", target_os = "none"))]
        core::arch::asm!("msr primask, {s}", "isb", s = in(reg) saved, options(nomem, nostack));
        #[cfg(all(target_arch = "x86_64", target_os = "none"))]
        {
            let _ = saved;
            core::arch::asm!("sti", options(nomem, nostack));
        }
        #[cfg(all(target_arch = "riscv64", target_os = "none"))]
        {
            let _ = saved;
            core::arch::asm!("csrrs zero, sstatus, 2", options(nomem, nostack));
        }
        #[cfg(not(all(
            target_os = "none",
            any(
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "x86_64",
                target_arch = "riscv64"
            )
        )))]
        {
            let _ = saved;
            compiler_fence(Ordering::SeqCst);
        }
    }

    #[inline(always)]
    pub fn irq_was_enabled(saved: usize) -> bool {
        #[cfg(all(target_arch = "aarch64", target_os = "none"))]
        {
            (saved & (1 << 7)) == 0
        }
        #[cfg(all(target_arch = "arm", target_os = "none"))]
        {
            (saved & 1) == 0
        }
        #[cfg(all(target_arch = "x86_64", target_os = "none"))]
        {
            (saved & (1 << 9)) != 0
        }
        #[cfg(all(target_arch = "riscv64", target_os = "none"))]
        {
            (saved & (1 << 1)) != 0
        }
        #[cfg(not(all(
            target_os = "none",
            any(
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "x86_64",
                target_arch = "riscv64"
            )
        )))]
        {
            saved != 0
        }
    }

    #[inline(always)]
    pub unsafe fn unmask_platform_irqs() {
        #[cfg(all(target_arch = "aarch64", target_os = "none"))]
        core::arch::asm!("msr daifclr, #0x2", "isb", options(nomem, nostack));
        #[cfg(all(target_arch = "arm", target_os = "none"))]
        core::arch::asm!("cpsie i", "isb", options(nomem, nostack));
        #[cfg(all(target_arch = "x86_64", target_os = "none"))]
        core::arch::asm!("sti", options(nomem, nostack));
        #[cfg(all(target_arch = "riscv64", target_os = "none"))]
        core::arch::asm!("csrrs zero, sstatus, 2", options(nomem, nostack));
    }

    pub fn native_core_id() -> Result<u32, SchedError> {
        #[cfg(all(target_arch = "aarch64", target_os = "none"))]
        unsafe {
            let mpidr: u64;
            core::arch::asm!("mrs {x}, mpidr_el1", x = out(reg) mpidr, options(nomem, nostack));
            Ok(((mpidr & 0xFF) | ((mpidr >> 8) & 0xFF00)) as u32)
        }
        #[cfg(all(target_arch = "x86_64", target_os = "none"))]
        unsafe {
            let apic_base = 0xFEE0_0020u64 as *const u32;
            Ok(read_volatile(apic_base) >> 24)
        }
        #[cfg(all(target_arch = "riscv64", target_os = "none"))]
        unsafe {
            let hartid: usize;
            core::arch::asm!("csrr {x}, mhartid", x = out(reg) hartid, options(nomem, nostack));
            Ok(hartid as u32)
        }
        #[cfg(not(all(
            target_os = "none",
            any(target_arch = "aarch64", target_arch = "x86_64", target_arch = "riscv64")
        )))]
        {
            Ok(0)
        }
    }

    pub extern "C" fn default_timer_rearm(
        irq_id: u32,
        interval_ticks: u64,
        eoir_addr: u64,
        flags: u64,
    ) {
        let is_gicv3 = (flags & 1) != 0;
        #[cfg(all(target_arch = "aarch64", target_os = "none"))]
        unsafe {
            core::arch::asm!(
                "msr cntv_tval_el0, {ticks}",
                "mov x9, #1",
                "msr cntv_ctl_el0, x9",
                "isb",
                ticks = in(reg) interval_ticks,
                out("x9") _,
                options(nostack)
            );
            if is_gicv3 {
                core::arch::asm!(
                    "msr icc_eoir1_el1, {id}",
                    "isb",
                    id = in(reg) irq_id as u64,
                    options(nostack)
                );
            }
        }
        #[cfg(not(all(target_arch = "aarch64", target_os = "none")))]
        let _ = interval_ticks;

        if !is_gicv3 && eoir_addr != 0 {
            unsafe {
                write_volatile(eoir_addr as *mut u32, irq_id);
            }
        }
    }

    pub extern "C" fn default_smp_wake(hw_cpu_id: u64, entry_addr: u64, context_id: u64) -> i64 {
        #[cfg(all(target_arch = "aarch64", target_os = "none"))]
        unsafe {
            let mut ret: u64 = PSCI_CPU_ON_64;
            let mut out1 = hw_cpu_id;
            let mut out2 = entry_addr;
            let mut out3 = context_id;
            core::arch::asm!(
                "smc #0",
                inout("x0") ret,
                inout("x1") out1,
                inout("x2") out2,
                inout("x3") out3,
                options(nostack)
            );
            let _ = (out1, out2, out3);
            ret as i64
        }
        #[cfg(not(all(target_arch = "aarch64", target_os = "none")))]
        {
            let _ = (hw_cpu_id, entry_addr, context_id);
            -1
        }
    }

    pub extern "C" fn default_stack_init(stack_top: u64, entry_pc: u64, arg0: u64) -> u64 {
        let aligned = stack_top & !0xFu64;
        #[cfg(all(target_arch = "aarch64", target_os = "none"))]
        unsafe {
            let frame_addr = aligned.saturating_sub(size_of::<TrapFrame>() as u64);
            let tf = &mut *(frame_addr as *mut TrapFrame);
            core::ptr::write_bytes(tf, 0, 1);
            tf.gpr[0] = arg0;
            tf.sp_el0 = aligned;
            tf.elr_el1 = entry_pc;
            tf.spsr_el1 = 0x3C5;
            frame_addr
        }
        #[cfg(not(all(target_arch = "aarch64", target_os = "none")))]
        {
            let _ = (entry_pc, arg0);
            aligned
        }
    }

    #[cfg(all(not(test), not(feature = "std"), target_os = "none"))]
    #[inline(always)]
    pub unsafe fn set_stack_pointer(stack_top: usize) {
        #[cfg(all(target_arch = "aarch64", target_os = "none"))]
        core::arch::asm!("mov sp, {sp}", "isb", sp = in(reg) stack_top, options(nostack));
        #[cfg(all(target_arch = "arm", target_os = "none"))]
        core::arch::asm!("mov sp, {sp}", "isb", sp = in(reg) stack_top, options(nostack));
        #[cfg(all(target_arch = "x86_64", target_os = "none"))]
        core::arch::asm!("mov rsp, {sp}", sp = in(reg) stack_top, options(nostack));
        #[cfg(all(target_arch = "riscv64", target_os = "none"))]
        core::arch::asm!("mv sp, {sp}", sp = in(reg) stack_top, options(nomem, nostack));
    }
}

// ---------------------------------------------------------------------------
// 2. TrapFrame, Vector Table & Per-Core SMP State
// ---------------------------------------------------------------------------

#[repr(C, align(16))]
#[derive(Copy, Clone)]
pub struct TrapFrame {
    pub gpr: [u64; 31],
    pub sp_el0: u64,
    pub elr_el1: u64,
    pub spsr_el1: u64,
    pub fpsr: u64,
    pub fpcr: u64,
    pub _pad_q: u64,
    pub _pad_q2: u64,
    pub q: [u128; 32],
}

const _: () = assert!(offset_of!(TrapFrame, q) == 304);
const _: () = assert!(size_of::<TrapFrame>() == 816);

#[cfg(all(target_arch = "aarch64", target_os = "none"))]
#[unsafe(naked)]
unsafe extern "C" fn aarch64_trap_common() {
    core::arch::naked_asm!(
        "sub sp, sp, #816",
        "stp x0,  x1,  [sp, #0]",
        "stp x2,  x3,  [sp, #16]",
        "stp x4,  x5,  [sp, #32]",
        "stp x6,  x7,  [sp, #48]",
        "stp x8,  x9,  [sp, #64]",
        "stp x10, x11, [sp, #80]",
        "stp x12, x13, [sp, #96]",
        "stp x14, x15, [sp, #112]",
        "stp x16, x17, [sp, #128]",
        "stp x18, x19, [sp, #144]",
        "stp x20, x21, [sp, #160]",
        "stp x22, x23, [sp, #176]",
        "stp x24, x25, [sp, #192]",
        "stp x26, x27, [sp, #208]",
        "stp x28, x29, [sp, #224]",
        "str x30, [sp, #240]",
        "mrs x9,  sp_el0",
        "mrs x10, elr_el1",
        "mrs x11, spsr_el1",
        "mrs x12, fpsr",
        "mrs x13, fpcr",
        "str x9,  [sp, #248]",
        "str x10, [sp, #256]",
        "str x11, [sp, #264]",
        "str x12, [sp, #272]",
        "str x13, [sp, #280]",
        "add x14, sp, #304",
        "stp q0,  q1,  [x14, #0]",
        "stp q2,  q3,  [x14, #32]",
        "stp q4,  q5,  [x14, #64]",
        "stp q6,  q7,  [x14, #96]",
        "stp q8,  q9,  [x14, #128]",
        "stp q10, q11, [x14, #160]",
        "stp q12, q13, [x14, #192]",
        "stp q14, q15, [x14, #224]",
        "stp q16, q17, [x14, #256]",
        "stp q18, q19, [x14, #288]",
        "stp q20, q21, [x14, #320]",
        "stp q22, q23, [x14, #352]",
        "stp q24, q25, [x14, #384]",
        "stp q26, q27, [x14, #416]",
        "stp q28, q29, [x14, #448]",
        "stp q30, q31, [x14, #480]",
        "mov x0, sp",
        "blr x19",
        "mov sp, x0",
        "add x14, sp, #304",
        "ldp q0,  q1,  [x14, #0]",
        "ldp q2,  q3,  [x14, #32]",
        "ldp q4,  q5,  [x14, #64]",
        "ldp q6,  q7,  [x14, #96]",
        "ldp q8,  q9,  [x14, #128]",
        "ldp q10, q11, [x14, #160]",
        "ldp q12, q13, [x14, #192]",
        "ldp q14, q15, [x14, #224]",
        "ldp q16, q17, [x14, #256]",
        "ldp q18, q19, [x14, #288]",
        "ldp q20, q21, [x14, #320]",
        "ldp q22, q23, [x14, #352]",
        "ldp q24, q25, [x14, #384]",
        "ldp q26, q27, [x14, #416]",
        "ldp q28, q29, [x14, #448]",
        "ldp q30, q31, [x14, #480]",
        "ldr x9,  [sp, #248]",
        "ldr x10, [sp, #256]",
        "ldr x11, [sp, #264]",
        "ldr x12, [sp, #272]",
        "ldr x13, [sp, #280]",
        "msr sp_el0,  x9",
        "msr elr_el1, x10",
        "msr spsr_el1, x11",
        "msr fpsr, x12",
        "msr fpcr, x13",
        "ldr x30, [sp, #240]",
        "ldp x28, x29, [sp, #224]",
        "ldp x26, x27, [sp, #208]",
        "ldp x24, x25, [sp, #192]",
        "ldp x22, x23, [sp, #176]",
        "ldp x20, x21, [sp, #160]",
        "ldp x18, x19, [sp, #144]",
        "ldp x16, x17, [sp, #128]",
        "ldp x14, x15, [sp, #112]",
        "ldp x12, x13, [sp, #96]",
        "ldp x10, x11, [sp, #80]",
        "ldp x8,  x9,  [sp, #64]",
        "ldp x6,  x7,  [sp, #48]",
        "ldp x4,  x5,  [sp, #32]",
        "ldp x2,  x3,  [sp, #16]",
        "ldp x0,  x1,  [sp, #0]",
        "add sp, sp, #816",
        "eret",
    );
}

/// AArch64 EL1 exception vector table (2 KiB aligned).
///
/// # Safety
/// Must only be installed into `VBAR_EL1` after the stack pointer and trap handlers
/// (`rust_sync_entry`, `rust_irq_entry`, `rust_serror_entry`) are valid for this core.
#[cfg(all(target_arch = "aarch64", target_os = "none"))]
#[unsafe(naked)]
#[unsafe(link_section = ".text.vectors")]
pub unsafe extern "C" fn aarch64_vector_table() {
    core::arch::naked_asm!(
        ".balign 2048",
        "ldr x19, ={sync}; b {common}; .balign 128",
        "ldr x19, ={irq};  b {common}; .balign 128",
        "ldr x19, ={irq};  b {common}; .balign 128",
        "ldr x19, ={serr}; b {common}; .balign 128",
        "ldr x19, ={sync}; b {common}; .balign 128",
        "ldr x19, ={irq};  b {common}; .balign 128",
        "ldr x19, ={irq};  b {common}; .balign 128",
        "ldr x19, ={serr}; b {common}; .balign 128",
        "ldr x19, ={sync}; b {common}; .balign 128",
        "ldr x19, ={irq};  b {common}; .balign 128",
        "ldr x19, ={irq};  b {common}; .balign 128",
        "ldr x19, ={serr}; b {common}; .balign 128",
        "ldr x19, ={sync}; b {common}; .balign 128",
        "ldr x19, ={irq};  b {common}; .balign 128",
        "ldr x19, ={irq};  b {common}; .balign 128",
        "ldr x19, ={serr}; b {common}; .balign 128",
        sync = sym rust_sync_entry,
        irq = sym rust_irq_entry,
        serr = sym rust_serror_entry,
        common = sym aarch64_trap_common,
    );
}

#[repr(C, align(4096))]
struct CoreStack([u8; CORE_STACK_BYTES]);

static CORE_BOOT_STACKS: [CoreStack; MAX_CORES] =
    [const { CoreStack([0; CORE_STACK_BYTES]) }; MAX_CORES];

static CORE_ONLINE: [AtomicBool; MAX_CORES] = [const { AtomicBool::new(false) }; MAX_CORES];

static CORE_SLOT_FRAMES: [[AtomicUsize; MAX_SCHED_SLOTS]; MAX_CORES] =
    [const { [const { AtomicUsize::new(0) }; MAX_SCHED_SLOTS] }; MAX_CORES];

static CORE_ACTIVE_SLOT: [AtomicUsize; MAX_CORES] = [const { AtomicUsize::new(0) }; MAX_CORES];

pub fn secondary_stack_top(core_slot: usize) -> usize {
    let slot = core_slot % MAX_CORES;
    let base = core::ptr::addr_of!(CORE_BOOT_STACKS[slot].0) as usize;
    (base + CORE_STACK_BYTES) & !0xF
}

pub fn register_slot_trap_frame(
    core_slot: usize,
    slot_idx: usize,
    stack_top: u64,
    entry_pc: u64,
    arg0: u64,
) -> Result<u64, SchedError> {
    ensure_default_hooks_installed();
    if core_slot >= MAX_CORES || slot_idx >= MAX_SCHED_SLOTS || entry_pc == 0 {
        return Err(SchedError::InvalidParameter);
    }
    let init_addr = STACK_INIT_FN.load(Ordering::Acquire);
    if init_addr == 0 {
        return Err(SchedError::NotInitialized);
    }
    let init_fn: StackInitFn = unsafe { core::mem::transmute(init_addr) };
    let frame_addr = init_fn(stack_top, entry_pc, arg0);
    if frame_addr == 0 {
        return Err(SchedError::InvalidParameter);
    }
    CORE_SLOT_FRAMES[core_slot][slot_idx].store(frame_addr as usize, Ordering::Release);
    Ok(frame_addr)
}

pub fn bring_up_secondary_cores_with_ids(entry_addr: u64, hw_cpu_ids: &[u64]) {
    ensure_default_hooks_installed();
    let wake_addr = SMP_WAKE_FN.load(Ordering::Acquire);
    if wake_addr == 0 {
        return;
    }
    let wake: SmpWakeFn = unsafe { core::mem::transmute(wake_addr) };
    let count = hw_cpu_ids.len().min(MAX_CORES);
    for core_slot in 1..count {
        let rc = wake(hw_cpu_ids[core_slot], entry_addr, core_slot as u64);
        if rc == 0 {
            CORE_ONLINE[core_slot].store(true, Ordering::Release);
        }
    }
}

pub fn is_core_online(core_slot: usize) -> bool {
    CORE_ONLINE[core_slot % MAX_CORES].load(Ordering::Acquire)
}

// ---------------------------------------------------------------------------
// 3. Memory Map & SoC Allowlist Validation
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum RamKind {
    Usable = 1,
    ReservedFirmware = 2,
    DmaCoherentPool = 3,
    SecureWorldRam = 4,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct RamRegion {
    pub base_addr: u64,
    pub size_bytes: u64,
    pub kind: RamKind,
    pub cacheable: bool,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum MmioDeviceKind {
    InterruptController = 1,
    Timer = 2,
    Uart = 3,
    DmaEngine = 4,
    RootOfTrust = 5,
    Other = 6,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct MmioRegion {
    pub base_addr: u64,
    pub size_bytes: u64,
    pub kind: MmioDeviceKind,
    #[allow(non_snake_case)]
    pub device_nGnRnE: bool,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SocMmioSpec {
    pub board_id: &'static str,
    pub base_addr: u64,
    pub size_bytes: u64,
    pub kind: MmioDeviceKind,
    pub require_device_ngnrne: bool,
    pub verified_on_silicon: bool,
}

fn ranges_overlap(a_start: u64, a_len: u64, b_start: u64, b_len: u64) -> Option<bool> {
    let a_end = a_start.checked_add(a_len)?;
    let b_end = b_start.checked_add(b_len)?;
    Some(a_start < b_end && b_start < a_end)
}

pub fn validate_memory_maps(
    ram: &[RamRegion],
    mmio: &[MmioRegion],
    soc_allowlist: &[SocMmioSpec],
    require_silicon_verified: bool,
) -> Result<(), SchedError> {
    if ram.is_empty() || ram.len() > MAX_RAM_REGIONS || mmio.len() > MAX_MMIO_REGIONS {
        return Err(SchedError::HardwareProfileInvalid);
    }
    for (i, r) in ram.iter().enumerate() {
        if r.size_bytes == 0 || (r.base_addr & 0xFFF) != 0 {
            return Err(SchedError::HardwareProfileInvalid);
        }
        r.base_addr
            .checked_add(r.size_bytes)
            .ok_or(SchedError::HardwareProfileInvalid)?;
        for other in &ram[i + 1..] {
            if ranges_overlap(r.base_addr, r.size_bytes, other.base_addr, other.size_bytes)
                .unwrap_or(true)
            {
                return Err(SchedError::RegionOverlap);
            }
        }
        for m in mmio {
            if ranges_overlap(r.base_addr, r.size_bytes, m.base_addr, m.size_bytes)
                .unwrap_or(true)
            {
                return Err(SchedError::RegionOverlap);
            }
        }
    }
    for (i, m) in mmio.iter().enumerate() {
        if m.size_bytes == 0 || (m.base_addr & 0xFFF) != 0 {
            return Err(SchedError::HardwareProfileInvalid);
        }
        m.base_addr
            .checked_add(m.size_bytes)
            .ok_or(SchedError::HardwareProfileInvalid)?;
        for other in &mmio[i + 1..] {
            if ranges_overlap(m.base_addr, m.size_bytes, other.base_addr, other.size_bytes)
                .unwrap_or(true)
            {
                return Err(SchedError::RegionOverlap);
            }
        }
        if !soc_allowlist.is_empty() {
            let matched = soc_allowlist.iter().find(|s| {
                s.base_addr == m.base_addr && s.size_bytes >= m.size_bytes && s.kind == m.kind
            });
            match matched {
                None => return Err(SchedError::UnverifiedSocMmio),
                Some(spec) => {
                    if spec.require_device_ngnrne && !m.device_nGnRnE {
                        return Err(SchedError::HardwareProfileInvalid);
                    }
                    if require_silicon_verified && !spec.verified_on_silicon {
                        return Err(SchedError::UnverifiedSocMmio);
                    }
                }
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 4. Standalone SHA-256, HMAC-SHA256, Constant-Time Compare & Scrubbing
// ---------------------------------------------------------------------------

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

fn sha256_compress(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut w = [0u32; 64];
    for i in 0..16 {
        w[i] = u32::from_be_bytes([block[4 * i], block[4 * i + 1], block[4 * i + 2], block[4 * i + 3]]);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let t1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(SHA256_K[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let t2 = s0.wrapping_add(maj);
        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(t1);
        d = c;
        c = b;
        b = a;
        a = t1.wrapping_add(t2);
    }
    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

fn sha256_bytes(chunks: &[&[u8]]) -> [u8; 32] {
    let mut state = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let mut buf = [0u8; 64];
    let mut buf_len = 0usize;
    let mut total_bits = 0u64;
    for chunk in chunks {
        total_bits = total_bits.wrapping_add((chunk.len() as u64).wrapping_mul(8));
        for &b in *chunk {
            buf[buf_len] = b;
            buf_len += 1;
            if buf_len == 64 {
                sha256_compress(&mut state, &buf);
                buf_len = 0;
            }
        }
    }
    buf[buf_len] = 0x80;
    buf_len += 1;
    if buf_len > 56 {
        buf[buf_len..].fill(0);
        sha256_compress(&mut state, &buf);
        buf_len = 0;
    }
    buf[buf_len..56].fill(0);
    buf[56..64].copy_from_slice(&total_bits.to_be_bytes());
    sha256_compress(&mut state, &buf);
    let mut out = [0u8; 32];
    for (i, word) in state.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

pub fn hmac_sha256_32(key: &[u8; 32], domain: &[u8], msg: &[u8]) -> [u8; 32] {
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..32 {
        ipad[i] ^= key[i];
        opad[i] ^= key[i];
    }
    let inner = sha256_bytes(&[&ipad, domain, msg]);
    let out = sha256_bytes(&[&opad, &inner]);
    scrub_slice_volatile(&mut ipad);
    scrub_slice_volatile(&mut opad);
    out
}

#[inline(never)]
pub fn constant_time_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    core::hint::black_box(diff) == 0
}

fn scrub_slice_volatile(buf: &mut [u8]) {
    for b in buf.iter_mut() {
        unsafe {
            write_volatile(b, 0);
        }
    }
    compiler_fence(Ordering::SeqCst);
}

fn is_zero_32(buf: &[u8; 32]) -> bool {
    let mut acc = 0u8;
    for &b in buf {
        acc |= b;
    }
    acc == 0
}

// ---------------------------------------------------------------------------
// 5. Per-Core IRQ Guard & Deterministic Scheduler (with Auth + Epoch + Lockout)
// ---------------------------------------------------------------------------

#[repr(C, align(128))]
struct CoreIrqState {
    depth: usize,
    outer_enabled: bool,
    saved_mask: usize,
    _pad: [u8; 112],
}
struct CoreIrqTable([UnsafeCell<CoreIrqState>; MAX_CORES]);
unsafe impl Sync for CoreIrqTable {}

static CORE_IRQ_TABLE: CoreIrqTable = CoreIrqTable([
    UnsafeCell::new(CoreIrqState { depth: 0, outer_enabled: false, saved_mask: 0, _pad: [0; 112] }),
    UnsafeCell::new(CoreIrqState { depth: 0, outer_enabled: false, saved_mask: 0, _pad: [0; 112] }),
    UnsafeCell::new(CoreIrqState { depth: 0, outer_enabled: false, saved_mask: 0, _pad: [0; 112] }),
    UnsafeCell::new(CoreIrqState { depth: 0, outer_enabled: false, saved_mask: 0, _pad: [0; 112] }),
    UnsafeCell::new(CoreIrqState { depth: 0, outer_enabled: false, saved_mask: 0, _pad: [0; 112] }),
    UnsafeCell::new(CoreIrqState { depth: 0, outer_enabled: false, saved_mask: 0, _pad: [0; 112] }),
    UnsafeCell::new(CoreIrqState { depth: 0, outer_enabled: false, saved_mask: 0, _pad: [0; 112] }),
    UnsafeCell::new(CoreIrqState { depth: 0, outer_enabled: false, saved_mask: 0, _pad: [0; 112] }),
]);

pub struct IrqGuard {
    core_slot: usize,
}

impl IrqGuard {
    #[inline(always)]
    pub fn enter() -> Self {
        let core_slot = current_core_slot();
        unsafe {
            let saved = arch_hooks::mask_irqs();
            let st = &mut *CORE_IRQ_TABLE.0[core_slot].get();
            if st.depth == 0 {
                st.saved_mask = saved;
                st.outer_enabled = arch_hooks::irq_was_enabled(saved);
            }
            st.depth = st.depth.saturating_add(1);
        }
        Self { core_slot }
    }
}

impl Drop for IrqGuard {
    #[inline(always)]
    fn drop(&mut self) {
        unsafe {
            let st = &mut *CORE_IRQ_TABLE.0[self.core_slot].get();
            st.depth = st.depth.saturating_sub(1);
            if st.depth == 0 {
                let saved = st.saved_mask;
                let was_enabled = st.outer_enabled;
                st.outer_enabled = false;
                arch_hooks::restore_irqs(saved, was_enabled);
            }
        }
    }
}

#[repr(C, align(128))]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SchedSlot {
    task_id: u64,
    base_prio: u8,
    effective_prio: u8,
    state: SchedSlotState,
    wait_ticks: u32,
    remaining_ticks: u32,
    default_ticks: u32,
    fault_code: u32,
    paced_accum_q16: u32,
}

impl SchedSlot {
    pub const fn empty() -> Self {
        Self {
            task_id: 0,
            base_prio: 0,
            effective_prio: 0,
            state: SchedSlotState::Idle,
            wait_ticks: 0,
            remaining_ticks: 0,
            default_ticks: 0,
            fault_code: 0,
            paced_accum_q16: 0,
        }
    }
    pub const fn task_id(&self) -> u64 { self.task_id }
    pub const fn state(&self) -> SchedSlotState { self.state }
    pub const fn fault_code(&self) -> u32 { self.fault_code }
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
    key_epoch: u64,
    auth_denials: u64,
    consecutive_auth_failures: u64,
    auth_digest: [u8; AUTH_KEY_LEN],
    last_event: SchedAuditEvent,
}

impl Drop for DeterministicScheduler {
    fn drop(&mut self) {
        scrub_slice_volatile(&mut self.auth_digest);
        self.key_provisioned = false;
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
            age_interval_ticks: if age_interval_ticks == 0 { 1 } else { age_interval_ticks },
            age_ceiling: if age_ceiling == 0 { 1 } else { age_ceiling },
            key_provisioned: false,
            auth_locked: false,
            key_epoch: 0,
            auth_denials: 0,
            consecutive_auth_failures: 0,
            auth_digest: [0u8; AUTH_KEY_LEN],
            last_event: SchedAuditEvent::None,
        }
    }

    pub const fn scale_ticks_q16(base: u32, duty_q16: u32) -> u32 {
        if base == 0 || duty_q16 == 0 {
            return 0;
        }
        let duty = if duty_q16 > Q16_UNIT { Q16_UNIT } else { duty_q16 };
        let rounded = ((base as u64 * duty as u64) + Q16_HALF as u64) / Q16_UNIT as u64;
        let clamped = if rounded > u32::MAX as u64 { u32::MAX as u64 } else { rounded };
        if clamped == 0 { 1 } else { clamped as u32 }
    }

    pub const fn slot(&self, index: usize) -> Option<&SchedSlot> {
        if index < MAX_SCHED_SLOTS { Some(&self.slots[index]) } else { None }
    }
    pub const fn ready_mask(&self) -> u64 { self.ready_mask }
    pub const fn tick_count(&self) -> u64 { self.tick_count }
    pub const fn key_epoch(&self) -> u64 { self.key_epoch }
    pub const fn auth_denials(&self) -> u64 { self.auth_denials }
    pub const fn is_auth_locked(&self) -> bool { self.auth_locked }
    pub const fn last_event(&self) -> SchedAuditEvent { self.last_event }

    fn digest_key(key: &[u8; AUTH_KEY_LEN], epoch: u64) -> [u8; AUTH_KEY_LEN] {
        hmac_sha256_32(key, b"sched-auth-epoch-v1", &epoch.to_le_bytes())
    }

    fn record_auth_failure(&mut self) -> SchedError {
        self.auth_denials = self.auth_denials.saturating_add(1);
        self.consecutive_auth_failures = self.consecutive_auth_failures.saturating_add(1);
        if self.consecutive_auth_failures >= MAX_AUTH_FAILURES_BEFORE_LOCK {
            self.auth_locked = true;
            self.last_event = SchedAuditEvent::AuthLocked;
            SchedError::AuthLocked
        } else {
            self.last_event = SchedAuditEvent::AuthDenied;
            SchedError::AuthMismatch
        }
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
        if is_zero_32(key) {
            let err = self.record_auth_failure();
            return Err(if err == SchedError::AuthLocked { err } else { SchedError::ZeroAuthKey });
        }
        if self.key_provisioned {
            return Err(SchedError::KeyAlreadyProvisioned);
        }
        self.auth_digest = Self::digest_key(key, epoch);
        self.key_epoch = epoch;
        self.key_provisioned = true;
        self.consecutive_auth_failures = 0;
        self.last_event = SchedAuditEvent::KeyProvisioned;
        Ok(())
    }

    pub fn verify_auth_key(&mut self, candidate: &[u8; AUTH_KEY_LEN]) -> Result<(), SchedError> {
        if !self.key_provisioned {
            return Err(SchedError::KeyNotProvisioned);
        }
        let ep = self.key_epoch;
        self.verify_auth_key_at_epoch(candidate, ep)
    }

    pub fn verify_auth_key_at_epoch(
        &mut self,
        candidate: &[u8; AUTH_KEY_LEN],
        epoch: u64,
    ) -> Result<(), SchedError> {
        if self.auth_locked {
            self.auth_denials = self.auth_denials.saturating_add(1);
            self.last_event = SchedAuditEvent::AuthLocked;
            return Err(SchedError::AuthLocked);
        }
        if !self.key_provisioned {
            return Err(SchedError::KeyNotProvisioned);
        }
        if epoch == 0 {
            return Err(SchedError::InvalidParameter);
        }
        if epoch != self.key_epoch {
            self.auth_denials = self.auth_denials.saturating_add(1);
            self.last_event = SchedAuditEvent::AuthDenied;
            return Err(SchedError::StaleEpoch);
        }
        let expected = Self::digest_key(candidate, epoch);
        if !constant_time_eq_32(&expected, &self.auth_digest) {
            return Err(self.record_auth_failure());
        }
        self.consecutive_auth_failures = 0;
        Ok(())
    }

    pub fn rotate_auth_key(
        &mut self,
        old_key: &[u8; AUTH_KEY_LEN],
        new_key: &[u8; AUTH_KEY_LEN],
    ) -> Result<(), SchedError> {
        let next_epoch = self
            .key_epoch
            .checked_add(1)
            .ok_or(SchedError::InvalidParameter)?;
        self.rotate_auth_key_to_epoch(old_key, self.key_epoch, new_key, next_epoch)
    }

    pub fn rotate_auth_key_to_epoch(
        &mut self,
        old_key: &[u8; AUTH_KEY_LEN],
        old_epoch: u64,
        new_key: &[u8; AUTH_KEY_LEN],
        new_epoch: u64,
    ) -> Result<(), SchedError> {
        if new_epoch == 0 || old_epoch == 0 {
            return Err(SchedError::InvalidParameter);
        }
        self.verify_auth_key_at_epoch(old_key, old_epoch)?;
        if is_zero_32(new_key) {
            return Err(SchedError::ZeroAuthKey);
        }
        if new_epoch <= old_epoch {
            return Err(SchedError::StaleEpoch);
        }
        if constant_time_eq_32(old_key, new_key) {
            return Err(SchedError::InvalidParameter);
        }
        self.auth_digest = Self::digest_key(new_key, new_epoch);
        self.key_epoch = new_epoch;
        self.consecutive_auth_failures = 0;
        self.last_event = SchedAuditEvent::KeyRotated;
        Ok(())
    }

    pub fn register_task_auth(
        &mut self,
        key: &[u8; AUTH_KEY_LEN],
        slot_idx: usize,
        task_id: u64,
        base_prio: u8,
        default_ticks: u32,
    ) -> Result<(), SchedError> {
        self.verify_auth_key(key)?;
        if slot_idx >= MAX_SCHED_SLOTS || task_id == 0 {
            return Err(SchedError::InvalidParameter);
        }
        if self.slots[slot_idx].state != SchedSlotState::Idle {
            return Err(SchedError::SlotOccupied);
        }
        let ticks = default_ticks.max(1);
        self.slots[slot_idx] = SchedSlot {
            task_id,
            base_prio,
            effective_prio: base_prio.min(self.age_ceiling),
            state: SchedSlotState::Ready,
            wait_ticks: 0,
            remaining_ticks: ticks,
            default_ticks: ticks,
            fault_code: 0,
            paced_accum_q16: 0,
        };
        self.ready_mask |= 1u64 << slot_idx;
        self.last_event = SchedAuditEvent::TaskRegistered;
        Ok(())
    }

    pub fn block_slot_auth(&mut self, key: &[u8; AUTH_KEY_LEN], slot_idx: usize) -> Result<(), SchedError> {
        self.verify_auth_key(key)?;
        if slot_idx >= MAX_SCHED_SLOTS {
            return Err(SchedError::InvalidParameter);
        }
        let s = &mut self.slots[slot_idx];
        if s.state != SchedSlotState::Ready && s.state != SchedSlotState::Running {
            return Err(SchedError::InvalidSlotState);
        }
        s.state = SchedSlotState::Blocked;
        self.ready_mask &= !(1u64 << slot_idx);
        if self.current_slot == Some(slot_idx) {
            self.current_slot = None;
        }
        self.last_event = SchedAuditEvent::TaskBlocked;
        Ok(())
    }

    pub fn unblock_slot_auth(&mut self, key: &[u8; AUTH_KEY_LEN], slot_idx: usize) -> Result<(), SchedError> {
        self.verify_auth_key(key)?;
        if slot_idx >= MAX_SCHED_SLOTS {
            return Err(SchedError::InvalidParameter);
        }
        let s = &mut self.slots[slot_idx];
        if s.state != SchedSlotState::Blocked {
            return Err(SchedError::InvalidSlotState);
        }
        s.state = SchedSlotState::Ready;
        s.wait_ticks = 0;
        self.ready_mask |= 1u64 << slot_idx;
        self.last_event = SchedAuditEvent::TaskUnblocked;
        Ok(())
    }

    pub fn fault_slot_auth(
        &mut self,
        key: &[u8; AUTH_KEY_LEN],
        slot_idx: usize,
        fault_code: u32,
    ) -> Result<(), SchedError> {
        self.verify_auth_key(key)?;
        if slot_idx >= MAX_SCHED_SLOTS {
            return Err(SchedError::InvalidParameter);
        }
        let s = &mut self.slots[slot_idx];
        if s.state == SchedSlotState::Idle {
            return Err(SchedError::InvalidSlotState);
        }
        s.state = SchedSlotState::Faulted;
        s.fault_code = fault_code;
        self.ready_mask &= !(1u64 << slot_idx);
        if self.current_slot == Some(slot_idx) {
            self.current_slot = None;
        }
        self.last_event = SchedAuditEvent::SlotFault;
        Ok(())
    }

    pub fn unregister_task_auth(
        &mut self,
        key: &[u8; AUTH_KEY_LEN],
        slot_idx: usize,
    ) -> Result<(), SchedError> {
        self.verify_auth_key(key)?;
        if slot_idx >= MAX_SCHED_SLOTS {
            return Err(SchedError::InvalidParameter);
        }
        if self.slots[slot_idx].state == SchedSlotState::Idle {
            return Err(SchedError::InvalidSlotState);
        }
        self.slots[slot_idx] = SchedSlot::empty();
        self.ready_mask &= !(1u64 << slot_idx);
        if self.current_slot == Some(slot_idx) {
            self.current_slot = None;
        }
        self.last_event = SchedAuditEvent::TaskRemoved;
        Ok(())
    }

    pub fn validate_invariants(&self) -> Result<(), SchedError> {
        let mut expected_mask = 0u64;
        for (i, s) in self.slots.iter().enumerate() {
            match s.state {
                SchedSlotState::Idle => {
                    if s.task_id != 0 {
                        return Err(SchedError::InvariantViolation);
                    }
                }
                SchedSlotState::Ready => {
                    if s.task_id == 0 {
                        return Err(SchedError::InvariantViolation);
                    }
                    expected_mask |= 1u64 << i;
                }
                SchedSlotState::Running => {
                    if s.task_id == 0 || self.current_slot != Some(i) {
                        return Err(SchedError::InvariantViolation);
                    }
                    expected_mask |= 1u64 << i;
                }
                SchedSlotState::Blocked | SchedSlotState::Faulted => {
                    if s.task_id == 0 {
                        return Err(SchedError::InvariantViolation);
                    }
                }
            }
        }
        if self.ready_mask != expected_mask {
            return Err(SchedError::InvariantViolation);
        }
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
            let budget = slot.paced_accum_q16.saturating_add(duty);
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
            self.last_event = SchedAuditEvent::QuantumReloaded;
        } else {
            slot.state = SchedSlotState::Running;
            slot.remaining_ticks = after;
            self.current_slot = Some(next);
            self.last_event = if duty < Q16_UNIT {
                SchedAuditEvent::ThermalPaced
            } else {
                SchedAuditEvent::TaskDispatched
            };
        }
        Some(next)
    }
}

#[repr(C, align(128))]
pub struct PerCoreSchedCell {
    core_id: u32,
    inner: UnsafeCell<DeterministicScheduler>,
}
unsafe impl Sync for PerCoreSchedCell {}

impl PerCoreSchedCell {
    pub const fn new(core_id: u32, scheduler: DeterministicScheduler) -> Self {
        Self { core_id, inner: UnsafeCell::new(scheduler) }
    }
    pub const fn core_id(&self) -> u32 { self.core_id }
    pub fn with_irq_locked<R>(&self, f: impl FnOnce(&mut DeterministicScheduler) -> R) -> R {
        let _guard = IrqGuard::enter();
        unsafe { f(&mut *self.inner.get()) }
    }
    /// Advances the scheduler by one tick on this core.
    ///
    /// # Safety
    /// Caller MUST hold `IrqGuard` for this core, ensuring exclusive access to `self.inner`.
    pub unsafe fn dispatch_tick_locked(&self, duty_scale_q16: u32) -> Option<usize> {
        (*self.inner.get()).dispatch_tick(duty_scale_q16)
    }
}

static CORE_SCHEDULERS: [PerCoreSchedCell; MAX_CORES] = [
    PerCoreSchedCell::new(0, DeterministicScheduler::new(2, 20)),
    PerCoreSchedCell::new(1, DeterministicScheduler::new(2, 20)),
    PerCoreSchedCell::new(2, DeterministicScheduler::new(2, 20)),
    PerCoreSchedCell::new(3, DeterministicScheduler::new(2, 20)),
    PerCoreSchedCell::new(4, DeterministicScheduler::new(2, 20)),
    PerCoreSchedCell::new(5, DeterministicScheduler::new(2, 20)),
    PerCoreSchedCell::new(6, DeterministicScheduler::new(2, 20)),
    PerCoreSchedCell::new(7, DeterministicScheduler::new(2, 20)),
];

pub fn core_scheduler(core_slot: usize) -> &'static PerCoreSchedCell {
    &CORE_SCHEDULERS[core_slot % MAX_CORES]
}

// ---------------------------------------------------------------------------
// 6. Generation-Guarded IRQ Binding & Preemptive Trap Dispatch
// ---------------------------------------------------------------------------

pub struct IrqBindingLease {
    core_slot: usize,
    generation: u64,
}

struct BindingSlot {
    active: AtomicBool,
    generation: AtomicU64,
    ctx_addr: AtomicUsize,
    thunk_addr: AtomicUsize,
}

static BINDING_SLOTS: [BindingSlot; MAX_CORES] = [const {
    BindingSlot {
        active: AtomicBool::new(false),
        generation: AtomicU64::new(0),
        ctx_addr: AtomicUsize::new(0),
        thunk_addr: AtomicUsize::new(0),
    }
}; MAX_CORES];

pub type IrqThunk = extern "C" fn(ctx_addr: usize, trap_frame_addr: usize) -> usize;

pub fn bind_irq_handler<T>(core_id: usize, ctx: &T, thunk: IrqThunk) -> IrqBindingLease {
    let slot = core_id % MAX_CORES;
    let gen = BINDING_SLOTS[slot].generation.fetch_add(1, Ordering::AcqRel) + 1;
    BINDING_SLOTS[slot].ctx_addr.store(ctx as *const T as usize, Ordering::Release);
    BINDING_SLOTS[slot].thunk_addr.store(thunk as usize, Ordering::Release);
    BINDING_SLOTS[slot].active.store(true, Ordering::Release);
    IrqBindingLease { core_slot: slot, generation: gen }
}

impl Drop for IrqBindingLease {
    fn drop(&mut self) {
        let slot = &BINDING_SLOTS[self.core_slot];
        if slot.generation.load(Ordering::Acquire) == self.generation {
            slot.active.store(false, Ordering::Release);
            slot.thunk_addr.store(0, Ordering::Release);
            slot.ctx_addr.store(0, Ordering::Release);
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rust_irq_entry(tf: *mut TrapFrame) -> *mut TrapFrame {
    let tf_addr = tf as usize;
    let slot = &BINDING_SLOTS[current_core_slot()];
    if slot.active.load(Ordering::Acquire) {
        let thunk_addr = slot.thunk_addr.load(Ordering::Acquire);
        let ctx_addr = slot.ctx_addr.load(Ordering::Acquire);
        if thunk_addr != 0 && ctx_addr != 0 {
            let thunk: IrqThunk = unsafe { core::mem::transmute(thunk_addr) };
            let next_tf = thunk(ctx_addr, tf_addr);
            if next_tf != 0 {
                return next_tf as *mut TrapFrame;
            }
        }
    }
    tf
}

#[unsafe(no_mangle)]
pub extern "C" fn rust_sync_entry(tf: *mut TrapFrame) -> *mut TrapFrame {
    let _ = tf;
    arch_hooks::halt_forever()
}

#[unsafe(no_mangle)]
pub extern "C" fn rust_serror_entry(tf: *mut TrapFrame) -> *mut TrapFrame {
    let _ = tf;
    arch_hooks::halt_forever()
}

// ---------------------------------------------------------------------------
// 7. Timer Domain & Synchronized Multi-Core Boot Entry
// ---------------------------------------------------------------------------

pub struct TimerDomainConfig {
    pub duty_scale_q16: u32,
    pub timer_irq_id: u32,
    pub interval_ticks: u64,
    pub eoir_addr: u64,
    pub flags: u64,
}

struct SyncTimerDomain {
    duty_scale_q16: AtomicU64,
    timer_irq_id: AtomicU64,
    interval_ticks: AtomicU64,
    eoir_addr: AtomicU64,
    flags: AtomicU64,
    irq_count: AtomicU64,
}

static TIMER_DOMAIN: SyncTimerDomain = SyncTimerDomain {
    duty_scale_q16: AtomicU64::new(Q16_UNIT as u64),
    timer_irq_id: AtomicU64::new(27),
    interval_ticks: AtomicU64::new(100_000),
    eoir_addr: AtomicU64::new(0),
    flags: AtomicU64::new(1),
    irq_count: AtomicU64::new(0),
};

pub fn configure_timer_domain(cfg: TimerDomainConfig) {
    TIMER_DOMAIN.duty_scale_q16.store(cfg.duty_scale_q16 as u64, Ordering::Release);
    TIMER_DOMAIN.timer_irq_id.store(cfg.timer_irq_id as u64, Ordering::Release);
    TIMER_DOMAIN.interval_ticks.store(cfg.interval_ticks, Ordering::Release);
    TIMER_DOMAIN.eoir_addr.store(cfg.eoir_addr, Ordering::Release);
    TIMER_DOMAIN.flags.store(cfg.flags, Ordering::Release);
}

pub fn timer_irq_count() -> u64 {
    TIMER_DOMAIN.irq_count.load(Ordering::Acquire)
}

extern "C" fn preemptive_timer_thunk(ctx_addr: usize, tf_addr: usize) -> usize {
    ensure_default_hooks_installed();
    if ctx_addr == 0 {
        return tf_addr;
    }
    let domain = unsafe { &*(ctx_addr as *const SyncTimerDomain) };
    let core_slot = current_core_slot();
    let duty = domain.duty_scale_q16.load(Ordering::Acquire) as u32;
    let irq_id = domain.timer_irq_id.load(Ordering::Acquire) as u32;
    let interval = domain.interval_ticks.load(Ordering::Acquire);
    let eoir_addr = domain.eoir_addr.load(Ordering::Acquire);
    let flags = domain.flags.load(Ordering::Acquire);

    let next_tf = {
        let _guard = IrqGuard::enter();
        domain.irq_count.fetch_add(1, Ordering::Relaxed);
        let prev_slot = CORE_ACTIVE_SLOT[core_slot].load(Ordering::Acquire);
        if tf_addr != 0 {
            CORE_SLOT_FRAMES[core_slot][prev_slot % MAX_SCHED_SLOTS].store(tf_addr, Ordering::Release);
        }
        let next_slot = unsafe { CORE_SCHEDULERS[core_slot].dispatch_tick_locked(duty) };
        if let Some(ns) = next_slot {
            let slot_idx = ns % MAX_SCHED_SLOTS;
            CORE_ACTIVE_SLOT[core_slot].store(slot_idx, Ordering::Release);
            let candidate = CORE_SLOT_FRAMES[core_slot][slot_idx].load(Ordering::Acquire);
            if candidate != 0 { candidate } else { tf_addr }
        } else {
            tf_addr
        }
    };

    let rearm_addr = TIMER_REARM_FN.load(Ordering::Acquire);
    if rearm_addr != 0 {
        let rearm: TimerRearmFn = unsafe { core::mem::transmute(rearm_addr) };
        rearm(irq_id, interval, eoir_addr, flags);
    }

    next_tf
}

#[cfg(all(not(test), not(feature = "std"), target_os = "none"))]
unsafe fn zero_bss_checked() {
    let start = NonNull::new_unchecked(core::ptr::addr_of_mut!(__bss_start));
    let end = core::ptr::addr_of_mut!(__bss_end) as usize;
    let mut p = start.as_ptr();
    while (p as usize) < end {
        write_volatile(p, 0);
        p = p.add(1);
    }
    compiler_fence(Ordering::SeqCst);
}

pub fn boot_core_entry(
    entry_pa: u64,
    hw_cpu_ids: &[u64],
    ram: &[RamRegion],
    mmio: &[MmioRegion],
    soc_allowlist: &[SocMmioSpec],
    require_silicon_verified: bool,
) -> ! {
    ensure_default_hooks_installed();
    if validate_memory_maps(ram, mmio, soc_allowlist, require_silicon_verified).is_err() {
        arch_hooks::halt_forever();
    }

    let core_id = resolve_core_id().unwrap_or(0) as usize % MAX_CORES;

    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    unsafe {
        let vbar = aarch64_vector_table as *const () as usize as u64;
        core::arch::asm!("msr vbar_el1, {vbar}", "isb", vbar = in(reg) vbar, options(nostack));
    }

    let _lease = bind_irq_handler(core_id, &TIMER_DOMAIN, preemptive_timer_thunk);

    if core_id == 0 && hw_cpu_ids.len() > 1 && entry_pa != 0 {
        bring_up_secondary_cores_with_ids(entry_pa, hw_cpu_ids);
    }

    unsafe {
        arch_hooks::unmask_platform_irqs();
    }
    arch_hooks::halt_forever();
}

/// Bare-metal entry point for primary and secondary cores.
///
/// # Safety
/// Must be called once per core at reset with valid linker symbols (`__stack_top`,
/// `__bss_start`, `__bss_end`), MMU/caches in a consistent boot state, and before any
/// Rust code accesses uninitialized statics.
#[cfg(all(not(test), not(feature = "std"), target_os = "none"))]
pub unsafe fn bare_metal_boot_start() -> ! {
    install_arch_hooks(ArchHooks::default_for_target());
    let core_slot = current_core_slot();
    let stack_top = if core_slot == 0 {
        core::ptr::addr_of!(__stack_top) as usize
    } else {
        secondary_stack_top(core_slot)
    };
    arch_hooks::mask_irqs();
    arch_hooks::set_stack_pointer(stack_top);
    if core_slot == 0 {
        zero_bss_checked();
        BSS_READY.store(true, Ordering::Release);
    } else {
        while !BSS_READY.load(Ordering::Acquire) {
            core::hint::spin_loop();
        }
    }

    let ram = [RamRegion {
        base_addr: 0x4000_0000,
        size_bytes: 0x0400_0000,
        kind: RamKind::Usable,
        cacheable: true,
    }];
    let mmio = [MmioRegion {
        base_addr: 0x0800_0000,
        size_bytes: 0x0010_0000,
        kind: MmioDeviceKind::InterruptController,
        device_nGnRnE: true,
    }];
    let soc_table = [SocMmioSpec {
        board_id: "board-gicv3",
        base_addr: 0x0800_0000,
        size_bytes: 0x0010_0000,
        kind: MmioDeviceKind::InterruptController,
        require_device_ngnrne: true,
        verified_on_silicon: false,
    }];
    let hw_ids = [0u64];
    let entry_pa = bare_metal_boot_start as *const () as usize as u64;
    boot_core_entry(entry_pa, &hw_ids, &ram, &mmio, &soc_table, false);
}

// ---------------------------------------------------------------------------
// 8. Kani Bounded Model-Checking Harnesses
// ---------------------------------------------------------------------------

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    fn prove_lowest_bit() {
        let mask: u64 = kani::any();
        let bit = lowest_bit(mask);
        if mask == 0 {
            assert_eq!(bit, 0);
        } else {
            assert_eq!(bit.count_ones(), 1);
            assert_ne!(mask & bit, 0);
            assert_eq!(mask & bit.wrapping_sub(1), 0);
        }
    }

    #[kani::proof]
    fn prove_scale_ticks_q16_bounds() {
        let base: u32 = kani::any();
        let duty: u32 = kani::any();
        let scaled = DeterministicScheduler::scale_ticks_q16(base, duty);
        if base == 0 || duty == 0 {
            assert_eq!(scaled, 0);
        } else {
            assert!(scaled >= 1);
            assert!(scaled <= base);
        }
    }

    #[kani::proof]
    fn prove_constant_time_eq_32() {
        let a: [u8; 32] = kani::any();
        let b: [u8; 32] = kani::any();
        assert_eq!(constant_time_eq_32(&a, &b), a == b);
    }

    #[kani::proof]
    #[kani::unwind(3)]
    fn prove_validate_memory_maps_no_panic() {
        let ram = [RamRegion {
            base_addr: kani::any(),
            size_bytes: kani::any(),
            kind: RamKind::Usable,
            cacheable: true,
        }];
        let mmio = [MmioRegion {
            base_addr: kani::any(),
            size_bytes: kani::any(),
            kind: MmioDeviceKind::InterruptController,
            device_nGnRnE: kani::any(),
        }];
        let allow = [SocMmioSpec {
            board_id: "kani-board",
            base_addr: 0x0800_0000,
            size_bytes: 0x0010_0000,
            kind: MmioDeviceKind::InterruptController,
            require_device_ngnrne: true,
            verified_on_silicon: true,
        }];
        let _ = validate_memory_maps(&ram, &mmio, &allow, kani::any());
    }

    #[kani::proof]
    #[kani::unwind(66)]
    fn prove_scheduler_dispatch_preserves_invariants() {
        let mut sched = DeterministicScheduler::new(2, 20);
        let key: [u8; 32] = [0xA5; 32];
        assert!(sched.provision_auth_key(&key).is_ok());

        let slot_a: usize = kani::any();
        let slot_b: usize = kani::any();
        kani::assume(slot_a < MAX_SCHED_SLOTS && slot_b < MAX_SCHED_SLOTS && slot_a != slot_b);

        let prio_a: u8 = kani::any();
        let prio_b: u8 = kani::any();
        let ticks_a: u32 = kani::any();
        let ticks_b: u32 = kani::any();
        let duty: u32 = kani::any();

        assert!(sched.register_task_auth(&key, slot_a, 1, prio_a, ticks_a).is_ok());
        assert!(sched.register_task_auth(&key, slot_b, 2, prio_b, ticks_b).is_ok());
        assert!(sched.validate_invariants().is_ok());

        let _ = sched.dispatch_tick(duty);
        assert!(sched.validate_invariants().is_ok());
    }

    #[kani::proof]
    #[kani::unwind(18)]
    fn prove_auth_lockout_after_max_failures() {
        let mut sched = DeterministicScheduler::new(2, 20);
        let key: [u8; 32] = [0x11; 32];
        let bad: [u8; 32] = [0x22; 32];
        assert!(sched.provision_auth_key(&key).is_ok());

        for _ in 0..MAX_AUTH_FAILURES_BEFORE_LOCK - 1 {
            assert_eq!(sched.verify_auth_key(&bad), Err(SchedError::AuthMismatch));
            assert!(!sched.is_auth_locked());
        }
        assert_eq!(sched.verify_auth_key(&bad), Err(SchedError::AuthLocked));
        assert!(sched.is_auth_locked());
        assert_eq!(sched.verify_auth_key(&key), Err(SchedError::AuthLocked));
    }
}
