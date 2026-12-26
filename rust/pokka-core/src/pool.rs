//! Ultra-low-latency spin-before-park P-core thread pool with dynamic work-stealing.
//!
//! Rayon's work-stealing pool has ~30–50 µs dispatch/wake overhead on small matrices
//! (640×640, 768×768) and defaults to spawning threads onto slow Efficiency cores on
//! Apple Silicon. This pool sizes to Performance cores, uses `QOS_CLASS_USER_INITIATED`
//! on macOS to prefer P-cores without starving OS/Accelerate threads, uses atomic chunk
//! stealing so any transient preemption or E-core placement never causes straggler stalls,
//! spins briefly between back-to-back layer calls, and parks cleanly when idle.

#[cfg(feature = "parallel")]
mod imp {
    use std::any::Any;
    use std::cell::UnsafeCell;
    use std::panic::{self, AssertUnwindSafe};
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Arc, Condvar, Mutex, OnceLock, TryLockError};

    struct Job {
        data: *const (),
        trampoline: unsafe fn(*const (), &AtomicUsize),
    }

    struct PoolState {
        /// Packed `(epoch << 16) | active_workers` so workers observe `epoch` and
        /// `active_workers` atomically together.
        epoch_and_n: AtomicU64,
        next_chunk: AtomicUsize,
        done: AtomicUsize,
        parked: AtomicUsize,
        has_panic: AtomicBool,
        worker_panic: Mutex<Option<Box<dyn Any + Send>>>,
        job: UnsafeCell<Option<Job>>,
        park_mu: Mutex<()>,
        park_cv: Condvar,
    }

    // SAFETY: `job` is written only by the caller holding `SpinPool::call_lock` before
    // advancing `epoch_and_n` (SeqCst) and read only by workers with `id < active_workers`
    // for that exact epoch before incrementing `done` (Release); caller waits until
    // `done == active_workers` before returning and releasing `call_lock`.
    unsafe impl Sync for PoolState {}
    unsafe impl Send for PoolState {}

    struct SpinPool {
        workers: usize,
        call_lock: Mutex<()>,
        state: Arc<PoolState>,
    }

    /// Parse a Linux kernel cpulist string such as `"0-3,8,10-11"` into sorted unique CPU IDs.
    #[cfg(any(target_os = "linux", test))]
    pub(super) fn parse_cpulist(spec: &str) -> Vec<usize> {
        let mut cpus = Vec::new();
        for part in spec.trim().split(',') {
            let part = part.trim();
            if part.is_empty() {
                continue;
            }
            if let Some((a, b)) = part.split_once('-') {
                if let (Ok(start), Ok(end)) = (a.trim().parse::<usize>(), b.trim().parse::<usize>())
                {
                    if start <= end && end - start < 4096 {
                        cpus.extend(start..=end);
                    }
                }
            } else if let Ok(id) = part.parse::<usize>() {
                cpus.push(id);
            }
        }
        cpus.sort_unstable();
        cpus.dedup();
        cpus
    }

    /// Given `(cpu_id, score)` pairs (capacity or max frequency), return the P-core CPU IDs if
    /// the machine is genuinely heterogeneous (`min < 85% of max`), or `None` if homogeneous.
    #[cfg(any(target_os = "linux", test))]
    pub(super) fn select_hybrid_p_cpus(scored: &[(usize, u64)]) -> Option<Vec<usize>> {
        if scored.len() < 2 {
            return None;
        }
        let max_score = scored.iter().map(|&(_, s)| s).max().unwrap_or(0);
        let min_score = scored.iter().map(|&(_, s)| s).min().unwrap_or(0);
        if max_score == 0 || min_score.saturating_mul(100) >= max_score.saturating_mul(85) {
            return None;
        }
        let mut p_cpus: Vec<usize> = scored
            .iter()
            .filter(|&&(_, s)| s.saturating_mul(100) >= max_score.saturating_mul(85))
            .map(|&(id, _)| id)
            .collect();
        p_cpus.sort_unstable();
        p_cpus.dedup();
        if p_cpus.is_empty() || p_cpus.len() == scored.len() {
            None
        } else {
            Some(p_cpus)
        }
    }

    /// Count unique physical cores represented in `cpus`, collapsing SMT sibling pairs.
    #[cfg(any(target_os = "linux", test))]
    pub(super) fn count_physical_cores(cpus: &[usize], sibling_groups: &[Vec<usize>]) -> usize {
        if cpus.is_empty() {
            return 0;
        }
        let mut seen = Vec::with_capacity(cpus.len());
        let mut count = 0usize;
        for &cpu in cpus {
            if seen.contains(&cpu) {
                continue;
            }
            count += 1;
            if let Some(group) = sibling_groups.iter().find(|g| g.contains(&cpu)) {
                seen.extend_from_slice(group);
            } else {
                seen.push(cpu);
            }
        }
        count
    }

    #[cfg(target_os = "macos")]
    fn detect_p_cores() -> Option<usize> {
        extern "C" {
            fn sysctlbyname(
                name: *const std::ffi::c_char,
                oldp: *mut std::ffi::c_void,
                oldlenp: *mut usize,
                newp: *const std::ffi::c_void,
                newlen: usize,
            ) -> i32;
        }
        let mut val: u32 = 0;
        let mut len = std::mem::size_of::<u32>();
        let key = b"hw.perflevel0.physicalcpu\0";
        let rc = unsafe {
            sysctlbyname(
                key.as_ptr().cast(),
                (&mut val as *mut u32).cast(),
                &mut len,
                std::ptr::null(),
                0,
            )
        };
        if rc == 0 && val > 0 {
            Some(val as usize)
        } else {
            None
        }
    }

    #[cfg(target_os = "linux")]
    struct LinuxPCores {
        physical_count: usize,
        logical_cpus: Vec<usize>,
    }

    #[cfg(target_os = "linux")]
    fn linux_allowed_cpus() -> Option<Vec<usize>> {
        extern "C" {
            fn sched_getaffinity(pid: i32, cpusetsize: usize, mask: *mut u8) -> i32;
        }
        let mut mask = [0u8; 128];
        let rc = unsafe { sched_getaffinity(0, mask.len(), mask.as_mut_ptr()) };
        if rc != 0 {
            return None;
        }
        let mut cpus = Vec::new();
        for (byte_idx, &byte) in mask.iter().enumerate() {
            if byte == 0 {
                continue;
            }
            for bit in 0..8 {
                if (byte & (1 << bit)) != 0 {
                    cpus.push(byte_idx * 8 + bit);
                }
            }
        }
        if cpus.is_empty() {
            None
        } else {
            Some(cpus)
        }
    }

    #[cfg(target_os = "linux")]
    fn linux_p_cores() -> Option<&'static LinuxPCores> {
        static P_CORES: OnceLock<Option<LinuxPCores>> = OnceLock::new();
        P_CORES
            .get_or_init(|| {
                let allowed = linux_allowed_cpus()?;
                if allowed.len() < 2 {
                    return None;
                }

                // 1. Intel hybrid PMU (`cpu_core` + `cpu_atom`, e.g., Alder/Raptor/Panther Lake).
                let candidate_p = if std::path::Path::new("/sys/devices/cpu_atom/cpus").exists() {
                    std::fs::read_to_string("/sys/devices/cpu_core/cpus")
                        .ok()
                        .map(|s| parse_cpulist(&s))
                        .filter(|v| !v.is_empty())
                } else {
                    None
                };

                // 2. ARM64 / Asahi / big.LITTLE scheduler `cpu_capacity`.
                let candidate_p = candidate_p.or_else(|| {
                    let scored: Vec<(usize, u64)> = allowed
                        .iter()
                        .filter_map(|&id| {
                            let path = format!("/sys/devices/system/cpu/cpu{id}/cpu_capacity");
                            let v = std::fs::read_to_string(path).ok()?.trim().parse::<u64>().ok()?;
                            Some((id, v))
                        })
                        .collect();
                    if scored.len() == allowed.len() {
                        select_hybrid_p_cpus(&scored)
                    } else {
                        None
                    }
                });

                // 3. Fallback: heterogeneous `cpufreq/cpuinfo_max_freq`.
                let candidate_p = candidate_p.or_else(|| {
                    let scored: Vec<(usize, u64)> = allowed
                        .iter()
                        .filter_map(|&id| {
                            let path =
                                format!("/sys/devices/system/cpu/cpu{id}/cpufreq/cpuinfo_max_freq");
                            let v = std::fs::read_to_string(path).ok()?.trim().parse::<u64>().ok()?;
                            Some((id, v))
                        })
                        .collect();
                    if scored.len() == allowed.len() {
                        select_hybrid_p_cpus(&scored)
                    } else {
                        None
                    }
                });

                let p_cpus = candidate_p?;
                let logical_cpus: Vec<usize> = p_cpus
                    .into_iter()
                    .filter(|id| allowed.binary_search(id).is_ok())
                    .collect();
                // Only apply when we have a strict, non-empty P-core subset of allowed CPUs.
                if logical_cpus.is_empty() || logical_cpus.len() >= allowed.len() {
                    return None;
                }

                let sibling_groups: Vec<Vec<usize>> = logical_cpus
                    .iter()
                    .filter_map(|&id| {
                        let path =
                            format!("/sys/devices/system/cpu/cpu{id}/topology/thread_siblings_list");
                        let s = std::fs::read_to_string(path).ok()?;
                        let group = parse_cpulist(&s);
                        if group.is_empty() {
                            None
                        } else {
                            Some(group)
                        }
                    })
                    .collect();
                let physical_count = count_physical_cores(&logical_cpus, &sibling_groups).max(1);
                Some(LinuxPCores {
                    physical_count,
                    logical_cpus,
                })
            })
            .as_ref()
    }

    #[cfg(target_os = "linux")]
    fn detect_p_cores() -> Option<usize> {
        linux_p_cores().map(|p| p.physical_count.min(8))
    }

    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    fn detect_p_cores() -> Option<usize> {
        None
    }

    #[cfg(target_os = "macos")]
    fn set_worker_qos(_n_workers: usize) {
        extern "C" {
            fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
        }
        // QOS_CLASS_USER_INITIATED = 0x19: schedules on P-cores without starving system tasks.
        unsafe {
            let _ = pthread_set_qos_class_self_np(0x19, 0);
        }
    }

    #[cfg(target_os = "linux")]
    fn set_worker_qos(n_workers: usize) {
        extern "C" {
            fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const u8) -> i32;
        }
        // Pin pool worker threads to the P-core set on hybrid CPUs (unless the user explicitly
        // requested more threads via RAYON_NUM_THREADS than available P-cores).
        if let Some(p) = linux_p_cores() {
            if n_workers <= p.logical_cpus.len() {
                let mut mask = [0u8; 128];
                let mut any = false;
                for &cpu in &p.logical_cpus {
                    if cpu < mask.len() * 8 {
                        mask[cpu / 8] |= 1 << (cpu % 8);
                        any = true;
                    }
                }
                if any {
                    unsafe {
                        let _ = sched_setaffinity(0, mask.len(), mask.as_ptr());
                    }
                }
            }
        }
    }

    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    fn set_worker_qos(_n_workers: usize) {}

    fn desired_workers() -> usize {
        if let Ok(s) = std::env::var("RAYON_NUM_THREADS") {
            if let Ok(n) = s.trim().parse::<usize>() {
                if n >= 1 {
                    return n.min(64);
                }
            }
        }
        if let Some(p) = detect_p_cores() {
            return if p >= 8 { p - 1 } else { p.max(1) };
        }
        std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 8))
            .unwrap_or(4)
    }

    fn worker_loop(id: usize, desired_workers: usize, state: Arc<PoolState>) {
        set_worker_qos(desired_workers);
        let mut seen_epoch = 0u64;
        const SPIN_ITERS: usize = 32000;
        loop {
            let mut packed = state.epoch_and_n.load(Ordering::Acquire);
            if (packed >> 16) == seen_epoch {
                for _ in 0..SPIN_ITERS {
                    std::hint::spin_loop();
                    packed = state.epoch_and_n.load(Ordering::Acquire);
                    if (packed >> 16) != seen_epoch {
                        break;
                    }
                }
            }
            if (packed >> 16) == seen_epoch {
                let mut guard = state.park_mu.lock().unwrap_or_else(|e| e.into_inner());
                state.parked.fetch_add(1, Ordering::SeqCst);
                loop {
                    packed = state.epoch_and_n.load(Ordering::SeqCst);
                    if (packed >> 16) != seen_epoch {
                        break;
                    }
                    guard = state.park_cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                }
                state.parked.fetch_sub(1, Ordering::SeqCst);
                drop(guard);
            }
            seen_epoch = packed >> 16;
            let n = (packed & 0xFFFF) as usize;
            if id < n {
                // SAFETY: caller holds `call_lock` and keeps `job` valid until `done == n`
                // (enforced by `JobGuard` even if the caller unwinds).
                let res = panic::catch_unwind(AssertUnwindSafe(|| unsafe {
                    if let Some(ref j) = *state.job.get() {
                        (j.trampoline)(j.data, &state.next_chunk);
                    }
                }));
                if let Err(payload) = res {
                    let mut slot = state.worker_panic.lock().unwrap_or_else(|e| e.into_inner());
                    if slot.is_none() {
                        *slot = Some(payload);
                        state.has_panic.store(true, Ordering::Release);
                    }
                }
                state.done.fetch_add(1, Ordering::Release);
            }
        }
    }

    fn global_pool() -> &'static SpinPool {
        static POOL: OnceLock<SpinPool> = OnceLock::new();
        POOL.get_or_init(|| {
            let desired = desired_workers();
            let state = Arc::new(PoolState {
                epoch_and_n: AtomicU64::new(0),
                next_chunk: AtomicUsize::new(0),
                done: AtomicUsize::new(0),
                parked: AtomicUsize::new(0),
                has_panic: AtomicBool::new(false),
                worker_panic: Mutex::new(None),
                job: UnsafeCell::new(None),
                park_mu: Mutex::new(()),
                park_cv: Condvar::new(),
            });
            let mut spawned = 0usize;
            for id in 1..desired {
                let st = Arc::clone(&state);
                if std::thread::Builder::new()
                    .name(format!("pokka-cpu-{id}"))
                    .spawn(move || worker_loop(id, desired, st))
                    .is_ok()
                {
                    spawned += 1;
                } else {
                    break;
                }
            }
            SpinPool {
                workers: 1 + spawned,
                call_lock: Mutex::new(()),
                state,
            }
        })
    }

    #[inline]
    pub fn max_workers() -> usize {
        global_pool().workers
    }

    #[inline]
    pub fn parallel_for<F>(n_items: usize, min_per_worker: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        if n_items == 0 {
            return;
        }
        let pool = global_pool();
        let n_workers = (n_items / min_per_worker.max(1)).clamp(1, pool.workers);
        if n_workers <= 1 {
            f(0, n_items);
            return;
        }
        let _guard = match pool.call_lock.try_lock() {
            Ok(g) => g,
            Err(TryLockError::Poisoned(e)) => e.into_inner(),
            Err(TryLockError::WouldBlock) => {
                f(0, n_items);
                return;
            }
        };

        // Partition into ~3*n_workers dynamic chunks for low-contention load balancing.
        let target_chunks = (n_workers * 3).min(n_items);
        let chunk_size = n_items.div_ceil(target_chunks).max(1);
        let n_chunks = n_items.div_ceil(chunk_size);

        struct Ctx<'a, F> {
            n_items: usize,
            chunk_size: usize,
            n_chunks: usize,
            f: &'a F,
        }
        unsafe fn trampoline<F: Fn(usize, usize) + Sync>(
            data: *const (),
            next_chunk: &AtomicUsize,
        ) {
            let ctx = &*(data as *const Ctx<'_, F>);
            loop {
                let c = next_chunk.fetch_add(1, Ordering::Relaxed);
                if c >= ctx.n_chunks {
                    break;
                }
                let start = c * ctx.chunk_size;
                let end = (start + ctx.chunk_size).min(ctx.n_items);
                (ctx.f)(start, end);
            }
        }

        // Declared after `ctx` so `Drop` always joins participating workers and clears
        // `state.job` BEFORE `ctx` is destroyed, even if the caller panics inside `f`.
        struct JobGuard<'a> {
            st: &'a PoolState,
            n_workers: usize,
            published: bool,
        }
        impl Drop for JobGuard<'_> {
            fn drop(&mut self) {
                if self.published {
                    self.st.done.fetch_add(1, Ordering::Release);
                    let mut spins = 0u32;
                    while self.st.done.load(Ordering::Acquire) < self.n_workers {
                        if spins < 32000 {
                            std::hint::spin_loop();
                            spins += 1;
                        } else {
                            std::thread::yield_now();
                        }
                    }
                }
                unsafe {
                    *self.st.job.get() = None;
                }
            }
        }

        let ctx = Ctx {
            n_items,
            chunk_size,
            n_chunks,
            f: &f,
        };
        let st = &pool.state;
        if st.has_panic.swap(false, Ordering::Relaxed) {
            let _ = st.worker_panic.lock().unwrap_or_else(|e| e.into_inner()).take();
        }
        // SAFETY: we hold `call_lock`, all participating workers from previous jobs have finished.
        unsafe {
            *st.job.get() = Some(Job {
                data: (&ctx as *const Ctx<'_, F>).cast(),
                trampoline: trampoline::<F>,
            });
        }
        let mut job_guard = JobGuard {
            st,
            n_workers,
            published: false,
        };
        st.next_chunk.store(0, Ordering::Relaxed);
        st.done.store(0, Ordering::Relaxed);
        let next_epoch = (st.epoch_and_n.load(Ordering::Relaxed) >> 16).wrapping_add(1);
        let packed = (next_epoch << 16) | (n_workers as u64);
        st.epoch_and_n.store(packed, Ordering::SeqCst);
        job_guard.published = true;
        if st.parked.load(Ordering::SeqCst) > 0 {
            let _pg = st.park_mu.lock().unwrap_or_else(|e| e.into_inner());
            st.park_cv.notify_all();
        }

        // Caller executes as worker 0 inline.
        unsafe {
            trampoline::<F>((&ctx as *const Ctx<'_, F>).cast(), &st.next_chunk);
        }
        drop(job_guard);

        if st.has_panic.swap(false, Ordering::Relaxed) {
            if let Some(payload) = st.worker_panic.lock().unwrap_or_else(|e| e.into_inner()).take() {
                panic::resume_unwind(payload);
            }
        }
    }
}

#[cfg(not(feature = "parallel"))]
mod imp {
    #[inline]
    pub fn max_workers() -> usize {
        1
    }
    #[inline]
    pub fn parallel_for<F>(n_items: usize, _min_per_worker: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        if n_items > 0 {
            f(0, n_items);
        }
    }
}

pub(crate) use imp::{max_workers, parallel_for};

/// Parallelize over disjoint mutable slices of `slice`, rounded to multiples of `granularity`.
#[inline]
pub(crate) fn parallel_chunks_mut<T: Send, F>(
    slice: &mut [T],
    granularity: usize,
    min_elems_per_worker: usize,
    f: F,
) where
    F: Fn(usize, &mut [T]) + Sync,
{
    let total = slice.len();
    if total == 0 {
        return;
    }
    let g = granularity.max(1);
    let n_blocks = total / g;
    if n_blocks == 0 || total < min_elems_per_worker * 2 || max_workers() <= 1 {
        f(0, slice);
        return;
    }
    let ptr = slice.as_mut_ptr() as usize;
    let min_blocks = (min_elems_per_worker / g).max(1);
    parallel_for(n_blocks, min_blocks, |b0, b1| {
        let start = b0 * g;
        let end = if b1 == n_blocks { total } else { b1 * g };
        // SAFETY: workers receive strictly disjoint `[start..end)` ranges within `slice`.
        let sub = unsafe { std::slice::from_raw_parts_mut((ptr as *mut T).add(start), end - start) };
        f(start, sub);
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::panic::{self, AssertUnwindSafe};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;
    use std::time::Duration;

    // Serialize panic-recovery tests so `call_lock.try_lock()` does not skip the pool.
    static TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn parallel_for_sums_all_items() {
        let _lk = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let total = AtomicUsize::new(0);
        parallel_for(256, 1, |s, e| {
            total.fetch_add((s..e).sum::<usize>(), Ordering::Relaxed);
        });
        assert_eq!(total.load(Ordering::Relaxed), (0..256).sum::<usize>());
    }

    #[test]
    fn caller_panic_joins_workers_before_unwinding_stack() {
        let _lk = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let main_tid = std::thread::current().id();
        let local_value = 0x55AA_1234usize;
        let completed = AtomicUsize::new(0);
        let res = panic::catch_unwind(AssertUnwindSafe(|| {
            let local_ref = &local_value;
            parallel_for(max_workers() * 8, 1, |s, e| {
                if std::thread::current().id() == main_tid {
                    panic!("caller chunk boom");
                }
                std::thread::sleep(Duration::from_millis(5));
                assert_eq!(*local_ref, 0x55AA_1234);
                completed.fetch_add(e - s, Ordering::Relaxed);
            });
        }));
        assert!(res.is_err());
        // Pool must remain usable without hanging after a caller panic.
        let sum = AtomicUsize::new(0);
        parallel_for(64, 1, |s, e| {
            sum.fetch_add(e - s, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), 64);
    }

    #[test]
    fn worker_panic_propagates_without_deadlock() {
        let _lk = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if max_workers() <= 1 {
            return;
        }
        let main_tid = std::thread::current().id();
        let res = panic::catch_unwind(AssertUnwindSafe(|| {
            parallel_for(max_workers() * 16, 1, |_s, _e| {
                if std::thread::current().id() == main_tid {
                    std::thread::sleep(Duration::from_millis(2));
                } else {
                    panic!("worker chunk boom");
                }
            });
        }));
        assert!(res.is_err());
        let sum = AtomicUsize::new(0);
        parallel_for(64, 1, |s, e| {
            sum.fetch_add(e - s, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), 64);
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn parse_cpulist_handles_ranges_singles_and_dupes() {
        assert_eq!(imp::parse_cpulist("0-3,8,10-11\n"), vec![0, 1, 2, 3, 8, 10, 11]);
        assert_eq!(imp::parse_cpulist("4, 4, 5-6, 0"), vec![0, 4, 5, 6]);
        assert!(imp::parse_cpulist("").is_empty());
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn select_hybrid_p_cpus_separates_p_and_e_cores() {
        // Apple M2 on Asahi Linux: 4 E-cores (522) + 4 P-cores (1024).
        let m2 = vec![
            (0, 522),
            (1, 522),
            (2, 522),
            (3, 522),
            (4, 1024),
            (5, 1024),
            (6, 1024),
            (7, 1024),
        ];
        assert_eq!(imp::select_hybrid_p_cpus(&m2), Some(vec![4, 5, 6, 7]));

        // Homogeneous server CPU (all equal capacity/freq) returns None.
        let homogeneous: Vec<(usize, u64)> = (0..8).map(|i| (i, 1024)).collect();
        assert_eq!(imp::select_hybrid_p_cpus(&homogeneous), None);

        // 3-tier ARM big.LITTLE (prime 1024 + big 900 + LITTLE 400): keeps prime + big.
        let tri = vec![(0, 400), (1, 400), (2, 900), (3, 900), (4, 1024)];
        assert_eq!(imp::select_hybrid_p_cpus(&tri), Some(vec![2, 3, 4]));
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn count_physical_cores_collapses_smt_siblings() {
        // Intel hybrid P-cores with HT: CPUs 0..8 are 4 physical cores (0,1), (2,3), (4,5), (6,7).
        let siblings = vec![vec![0, 1], vec![2, 3], vec![4, 5], vec![6, 7]];
        assert_eq!(imp::count_physical_cores(&[0, 1, 2, 3, 4, 5, 6, 7], &siblings), 4);
        // Non-SMT ARM64 P-cores: CPUs 4..8 are 4 distinct physical cores.
        let arm_siblings = vec![vec![4], vec![5], vec![6], vec![7]];
        assert_eq!(imp::count_physical_cores(&[4, 5, 6, 7], &arm_siblings), 4);
    }
}
