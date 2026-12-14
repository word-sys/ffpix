//! Deterministic tile/strip scheduler and bounded row-major sink coordinator.

use std::collections::BTreeMap;
use std::sync::{Arc, Condvar, Mutex};

use ffpix_core::{
    Budget, FfpError, FfpResult, Rect, Size, TileBuffer, TilePool, TileView, tile_grid,
};

use crate::eval::PullSession;
use crate::graph::DagGraph;
use crate::op::{AccessPattern, EvalContext, NodeId};
use crate::pool::WorkerPool;

pub const DEFAULT_TILE_WIDTH: u32 = 128;
pub const DEFAULT_TILE_HEIGHT: u32 = 128;
pub const DEFAULT_STRIP_HEIGHT: u32 = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScheduleMode {
    Tiled { tile_w: u32, tile_h: u32 },
    Strip { strip_h: u32 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScheduleConfig {
    pub tile_size: Size,
    pub strip_height: u32,
    pub threads: usize,
    pub max_in_flight: Option<usize>,
}

impl ScheduleConfig {
    #[must_use]
    pub const fn with_threads(threads: usize) -> Self {
        Self {
            tile_size: Size::new(DEFAULT_TILE_WIDTH, DEFAULT_TILE_HEIGHT),
            strip_height: DEFAULT_STRIP_HEIGHT,
            threads,
            max_in_flight: None,
        }
    }

    #[must_use]
    pub fn resolved_max_in_flight(&self) -> usize {
        self.max_in_flight
            .unwrap_or_else(|| self.threads.saturating_mul(2))
            .max(1)
    }

    pub fn validate(&self) -> FfpResult<()> {
        if self.threads == 0 {
            return Err(FfpError::invalid_argument(
                "scheduler thread count must be at least 1",
            ));
        }
        if self.tile_size.is_empty() {
            return Err(FfpError::invalid_argument(
                "scheduler tile_size must be non-zero",
            ));
        }
        if self.strip_height == 0 {
            return Err(FfpError::invalid_argument(
                "scheduler strip_height must be at least 1",
            ));
        }
        if let Some(cap) = self.max_in_flight
            && cap == 0
        {
            return Err(FfpError::invalid_argument(
                "scheduler max_in_flight must be at least 1",
            ));
        }
        Ok(())
    }
}

impl Default for ScheduleConfig {
    fn default() -> Self {
        Self::with_threads(1)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScheduledTile {
    pub index: usize,
    pub rect: Rect,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SchedulePlan {
    pub mode: ScheduleMode,
    pub bounds: Size,
    pub tiles: Vec<ScheduledTile>,
}

impl SchedulePlan {
    #[must_use]
    pub fn total_tiles(&self) -> usize {
        self.tiles.len()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ReorderStats {
    pub tiles_delivered: usize,
    pub max_buffered: usize,
    pub max_in_flight: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScheduleStats {
    pub mode: ScheduleMode,
    pub tiles_processed: usize,
    pub max_reorder_buffered: usize,
    pub peak_memory_bytes: u64,
}

#[derive(Debug)]
struct ReorderInner {
    total_tiles: usize,
    max_in_flight: usize,
    next_emit: usize,
    pending: BTreeMap<usize, TileBuffer>,
    max_buffered: usize,
    aborted: bool,
    error: Option<FfpError>,
}

/// Bounded reorder buffer accepting tiles from concurrent workers in any order
/// and yielding them strictly in deterministic row-major `(y, x)` index order.
#[derive(Debug)]
pub struct OrderedSinkCoordinator {
    inner: Mutex<ReorderInner>,
    space_cv: Condvar,
    ready_cv: Condvar,
}

impl OrderedSinkCoordinator {
    pub fn new(total_tiles: usize, max_in_flight: usize) -> FfpResult<Self> {
        if max_in_flight == 0 {
            return Err(FfpError::invalid_argument(
                "OrderedSinkCoordinator max_in_flight must be at least 1",
            ));
        }
        Ok(Self {
            inner: Mutex::new(ReorderInner {
                total_tiles,
                max_in_flight,
                next_emit: 0,
                pending: BTreeMap::new(),
                max_buffered: 0,
                aborted: false,
                error: None,
            }),
            space_cv: Condvar::new(),
            ready_cv: Condvar::new(),
        })
    }

    pub fn push(&self, index: usize, tile: TileBuffer) -> FfpResult<()> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| FfpError::internal("reorder coordinator mutex poisoned"))?;

        if index >= guard.total_tiles {
            return Err(FfpError::invalid_argument(format!(
                "tile index {index} out of range for total_tiles {}",
                guard.total_tiles
            )));
        }

        // Bound window to [next_emit, next_emit + max_in_flight) so fast workers
        // wait rather than buffering unbounded out-of-order tiles.
        while !guard.aborted && index >= guard.next_emit.saturating_add(guard.max_in_flight) {
            guard = self
                .space_cv
                .wait(guard)
                .map_err(|_| FfpError::internal("reorder coordinator wait poisoned"))?;
        }

        if guard.aborted {
            return Ok(());
        }

        if guard.pending.insert(index, tile).is_some() {
            return Err(FfpError::internal(format!(
                "duplicate tile submission for index {index}"
            )));
        }
        if guard.pending.len() > guard.max_buffered {
            guard.max_buffered = guard.pending.len();
        }
        if index == guard.next_emit {
            self.ready_cv.notify_all();
        }
        Ok(())
    }

    pub fn next_ordered(&self) -> FfpResult<Option<(usize, TileBuffer)>> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| FfpError::internal("reorder coordinator mutex poisoned"))?;

        loop {
            if let Some(err) = guard.error.take() {
                return Err(err);
            }
            if guard.aborted || guard.next_emit >= guard.total_tiles {
                return Ok(None);
            }

            let target = guard.next_emit;
            if let Some(tile) = guard.pending.remove(&target) {
                guard.next_emit += 1;
                self.space_cv.notify_all();
                return Ok(Some((target, tile)));
            }

            guard = self
                .ready_cv
                .wait(guard)
                .map_err(|_| FfpError::internal("reorder coordinator wait poisoned"))?;
        }
    }

    pub fn abort_with_error(&self, err: FfpError) {
        if let Ok(mut guard) = self.inner.lock() {
            if guard.error.is_none() {
                guard.error = Some(err);
            }
            guard.aborted = true;
            guard.pending.clear();
            self.space_cv.notify_all();
            self.ready_cv.notify_all();
        }
    }

    pub fn abort(&self) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.aborted = true;
            guard.pending.clear();
            self.space_cv.notify_all();
            self.ready_cv.notify_all();
        }
    }

    #[must_use]
    pub fn stats(&self) -> ReorderStats {
        match self.inner.lock() {
            Ok(g) => ReorderStats {
                tiles_delivered: g.next_emit,
                max_buffered: g.max_buffered,
                max_in_flight: g.max_in_flight,
            },
            Err(_) => ReorderStats::default(),
        }
    }
}

#[derive(Debug, Default)]
pub struct TileScheduler;

impl TileScheduler {
    pub fn plan(
        graph: &DagGraph,
        root: NodeId,
        config: &ScheduleConfig,
    ) -> FfpResult<SchedulePlan> {
        config.validate()?;
        let node = graph.node(root)?;
        let bounds = node.descriptor().size();
        if bounds.is_empty() {
            return Err(FfpError::invalid_input(format!(
                "cannot schedule empty bounds {bounds} for {root}"
            )));
        }

        let access = graph.effective_access_pattern(root)?;
        let (mode, chunk_w, chunk_h) = match access {
            AccessPattern::Random => (
                ScheduleMode::Tiled {
                    tile_w: config.tile_size.w,
                    tile_h: config.tile_size.h,
                },
                config.tile_size.w,
                config.tile_size.h,
            ),
            AccessPattern::Sequential | AccessPattern::SequentialUnbuffered => (
                ScheduleMode::Strip {
                    strip_h: config.strip_height,
                },
                bounds.w,
                config.strip_height,
            ),
        };

        let rects = tile_grid(bounds, chunk_w, chunk_h)?;
        let mut tiles = Vec::with_capacity(
            usize::try_from(rects.remaining_tiles())
                .map_err(|_| FfpError::overflow("scheduled tile count exceeds usize"))?,
        );
        for (index, rect) in rects.enumerate() {
            tiles.push(ScheduledTile { index, rect });
        }

        Ok(SchedulePlan {
            mode,
            bounds,
            tiles,
        })
    }

    /// Executes `graph` ending at `root` in either inline sequential mode
    /// (`threads == 1` or `Sequential`) or concurrent tiled mode (`threads > 1`)
    /// delivering tiles strictly in row-major `(y, x)` order to `sink`.
    pub fn execute<S>(
        graph: &Arc<DagGraph>,
        root: NodeId,
        budget: &Budget,
        config: &ScheduleConfig,
        mut sink: S,
    ) -> FfpResult<ScheduleStats>
    where
        S: FnMut(Rect, &TileView<'_>) -> FfpResult<()>,
    {
        let plan = Self::plan(graph, root, config)?;
        let effective_threads = if matches!(plan.mode, ScheduleMode::Strip { .. }) {
            // Sequential graphs must pull strips strictly top-to-bottom without concurrent reorder inversion.
            1
        } else {
            config.threads
        };

        if effective_threads == 1 || plan.tiles.len() <= 1 {
            return execute_inline(graph, root, budget, &plan, &mut sink);
        }

        let pool = WorkerPool::new(effective_threads)?;
        Self::execute_with_pool(graph, root, budget, config, &pool, &plan, sink)
    }

    pub fn execute_with_pool<S>(
        graph: &Arc<DagGraph>,
        root: NodeId,
        budget: &Budget,
        config: &ScheduleConfig,
        pool: &WorkerPool,
        plan: &SchedulePlan,
        mut sink: S,
    ) -> FfpResult<ScheduleStats>
    where
        S: FnMut(Rect, &TileView<'_>) -> FfpResult<()>,
    {
        config.validate()?;
        if matches!(plan.mode, ScheduleMode::Strip { .. })
            || pool.threads() == 1
            || plan.tiles.len() <= 1
        {
            return execute_inline(graph, root, budget, plan, &mut sink);
        }

        let max_in_flight = config.resolved_max_in_flight();
        let coordinator = Arc::new(OrderedSinkCoordinator::new(
            plan.tiles.len(),
            max_in_flight,
        )?);
        let shared_pool = TilePool::with_defaults(budget.clone());

        run_pool_drivers(
            graph,
            root,
            budget,
            pool,
            &plan.tiles,
            &coordinator,
            &shared_pool,
            &mut sink,
        )?;

        let rstats = coordinator.stats();
        shared_pool.clear();
        Ok(ScheduleStats {
            mode: plan.mode,
            tiles_processed: rstats.tiles_delivered,
            max_reorder_buffered: rstats.max_buffered,
            peak_memory_bytes: budget.peak_memory_bytes(),
        })
    }
}

fn execute_inline<S>(
    graph: &DagGraph,
    root: NodeId,
    budget: &Budget,
    plan: &SchedulePlan,
    sink: &mut S,
) -> FfpResult<ScheduleStats>
where
    S: FnMut(Rect, &TileView<'_>) -> FfpResult<()>,
{
    let pool = TilePool::with_defaults(budget.clone());
    let ctx = EvalContext::new(budget.clone(), pool.clone(), 0);
    let mut session = PullSession::start_subgraph(graph, root, ctx)?;

    for st in &plan.tiles {
        let tile = session.pull_tile(root, st.rect)?;
        let res = sink(st.rect, &tile.as_view());
        pool.release(tile);
        res?;
    }

    session.finish()?;
    pool.clear();

    Ok(ScheduleStats {
        mode: plan.mode,
        tiles_processed: plan.tiles.len(),
        max_reorder_buffered: 0,
        peak_memory_bytes: budget.peak_memory_bytes(),
    })
}

#[allow(clippy::too_many_arguments)]
fn run_pool_drivers<S>(
    graph: &Arc<DagGraph>,
    root: NodeId,
    budget: &Budget,
    pool: &WorkerPool,
    tiles: &[ScheduledTile],
    coordinator: &Arc<OrderedSinkCoordinator>,
    tile_pool: &TilePool,
    sink: &mut S,
) -> FfpResult<()>
where
    S: FnMut(Rect, &TileView<'_>) -> FfpResult<()>,
{
    use std::sync::atomic::{AtomicUsize, Ordering};

    let active_workers = pool.threads().min(tiles.len());
    let cursor = Arc::new(AtomicUsize::new(0));
    let shared_tiles: Arc<[ScheduledTile]> = Arc::from(tiles);

    // Each pool driver owns `Arc<DagGraph>` on its stack so `PullSession` starts
    // strictly once per worker thread across all tiles claimed from `cursor`.
    let worker_ids: Vec<usize> = (0..active_workers).collect();
    let g_init = Arc::clone(graph);
    let b_init = budget.clone();
    let tp_init = tile_pool.clone();
    let c_work = Arc::clone(coordinator);
    let tiles_work = Arc::clone(&shared_tiles);
    let cur_work = Arc::clone(&cursor);

    let batch = pool.start_batch_with_state(
        worker_ids,
        move |worker_idx| {
            Ok((
                Arc::clone(&g_init),
                b_init.clone(),
                tp_init.clone(),
                worker_idx,
            ))
        },
        move |state, worker_idx, _slot| {
            let (g, b, tp, _) = state;
            let ctx = EvalContext::new(b.clone(), tp.clone(), worker_idx);
            let mut session = PullSession::start_subgraph(g.as_ref(), root, ctx)?;
            let run_res = (|| -> FfpResult<()> {
                loop {
                    let idx = cur_work.fetch_add(1, Ordering::AcqRel);
                    let Some(&st) = tiles_work.get(idx) else {
                        break;
                    };
                    let tile = session.pull_tile(root, st.rect)?;
                    c_work.push(st.index, tile)?;
                }
                Ok(())
            })();
            if run_res.is_err() {
                c_work.abort();
            }
            let fin_res = session.finish();
            run_res?;
            fin_res
        },
        |_| Ok(()),
    )?;

    let drain_res = (|| -> FfpResult<()> {
        while let Some((idx, tile)) = coordinator.next_ordered()? {
            let rect = tiles[idx].rect;
            let res = sink(rect, &tile.as_view());
            tile_pool.release(tile);
            if let Err(err) = res {
                coordinator.abort();
                batch.cancel();
                return Err(err);
            }
        }
        Ok(())
    })();

    let batch_res = batch.join();
    drain_res?;
    batch_res
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::DagBuilder;
    use crate::op::{OpKind, PullOp, UpstreamPuller};
    use ffpix_core::{
        ImageDescriptor, PixelFormat, Sha256, StatusCode, SynthPattern, TileViewMut,
        eval_pattern_rgba8, fill_tile_pattern,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread;
    use std::time::Duration;

    #[derive(Debug)]
    struct DelayedPatternSource {
        desc: ImageDescriptor,
        pattern: SynthPattern,
        access: AccessPattern,
        delay_mode: bool,
        starts: Arc<AtomicUsize>,
        stops: Arc<AtomicUsize>,
    }

    impl PullOp for DelayedPatternSource {
        type ThreadState = ();

        fn descriptor(&self) -> &ImageDescriptor {
            &self.desc
        }

        fn access_pattern(&self) -> AccessPattern {
            self.access
        }

        fn start(&self, _ctx: &EvalContext) -> FfpResult<()> {
            self.starts.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }

        fn generate(
            &self,
            _state: &mut (),
            _puller: &mut dyn UpstreamPuller,
            req: Rect,
            out: &mut TileViewMut<'_>,
        ) -> FfpResult<()> {
            if self.delay_mode {
                // Deliberately invert completion timing so later tiles finish earlier.
                let ms = (((req.x / 32) * 7 + (req.y / 32) * 13) % 5) as u64;
                thread::sleep(Duration::from_millis(ms));
            }
            fill_tile_pattern(out, self.desc.size(), self.pattern)
        }

        fn stop(&self, _state: ()) {
            self.stops.fetch_add(1, Ordering::SeqCst);
        }

        fn op_kind(&self) -> OpKind {
            OpKind::Source
        }

        fn name(&self) -> &'static str {
            "delayed_pattern"
        }

        fn fingerprint(&self, hasher: &mut Sha256) {
            hasher.update(b"delayed_pattern");
        }
    }

    #[test]
    fn selects_tiled_for_random_and_strip_for_sequential() -> FfpResult<()> {
        let mut b = DagBuilder::new();
        let r = b.add_op(DelayedPatternSource {
            desc: ImageDescriptor::new(300, 100, PixelFormat::RGBA8),
            pattern: SynthPattern::HorizontalGradient,
            access: AccessPattern::Random,
            delay_mode: false,
            starts: Arc::new(AtomicUsize::new(0)),
            stops: Arc::new(AtomicUsize::new(0)),
        })?;
        let s = b.add_op(DelayedPatternSource {
            desc: ImageDescriptor::new(300, 100, PixelFormat::RGBA8),
            pattern: SynthPattern::HorizontalGradient,
            access: AccessPattern::Sequential,
            delay_mode: false,
            starts: Arc::new(AtomicUsize::new(0)),
            stops: Arc::new(AtomicUsize::new(0)),
        })?;
        let graph = b.build();

        let cfg = ScheduleConfig::default();
        let tiled = TileScheduler::plan(&graph, r, &cfg)?;
        assert_eq!(
            tiled.mode,
            ScheduleMode::Tiled {
                tile_w: 128,
                tile_h: 128
            }
        );
        assert_eq!(tiled.total_tiles(), 3); // 300x100 -> 128x100, 128x100, 44x100

        let strip = TileScheduler::plan(&graph, s, &cfg)?;
        assert_eq!(strip.mode, ScheduleMode::Strip { strip_h: 16 });
        assert_eq!(strip.total_tiles(), 7); // ceil(100 / 16) = 7
        assert_eq!(strip.tiles[0].rect, Rect::new(0, 0, 300, 16));
        assert_eq!(strip.tiles[6].rect, Rect::new(0, 96, 300, 4));
        Ok(())
    }

    #[test]
    fn randomized_8_thread_delays_deliver_strict_row_major_and_match_1_thread_sha256()
    -> FfpResult<()> {
        let width = 270u32;
        let height = 195u32;
        let starts = Arc::new(AtomicUsize::new(0));
        let stops = Arc::new(AtomicUsize::new(0));

        let mut b = DagBuilder::new();
        let root = b.add_op(DelayedPatternSource {
            desc: ImageDescriptor::new(width, height, PixelFormat::RGBA8),
            pattern: SynthPattern::ZonePlate,
            access: AccessPattern::Random,
            delay_mode: true,
            starts: Arc::clone(&starts),
            stops: Arc::clone(&stops),
        })?;
        let graph = Arc::new(b.build());

        // Reference run with 1 thread.
        let budget1 = Budget::preset_default();
        let cfg1 = ScheduleConfig {
            tile_size: Size::new(64, 64),
            strip_height: 16,
            threads: 1,
            max_in_flight: None,
        };
        let mut ref_rects = Vec::new();
        let mut sha1 = Sha256::new();
        let stats1 = TileScheduler::execute(&graph, root, &budget1, &cfg1, |rect, view| {
            ref_rects.push(rect);
            for y in 0..rect.h {
                sha1.update(view.row(y)?);
            }
            Ok(())
        })?;
        let digest1 = sha1.finalize();
        assert_eq!(budget1.current_memory_bytes(), 0);

        // Concurrent 8-thread run with artificial randomized delays.
        let budget8 = Budget::preset_default();
        let cfg8 = ScheduleConfig {
            tile_size: Size::new(64, 64),
            strip_height: 16,
            threads: 8,
            max_in_flight: Some(16),
        };
        let mut rects8 = Vec::new();
        let mut sha8 = Sha256::new();
        let stats8 = TileScheduler::execute(&graph, root, &budget8, &cfg8, |rect, view| {
            rects8.push(rect);
            for y in 0..rect.h {
                sha8.update(view.row(y)?);
            }
            // Spot check edge pixel accuracy.
            let p = eval_pattern_rgba8(SynthPattern::ZonePlate, rect.x, rect.y, width, height);
            assert_eq!(&view.row(0)?[0..4], &p);
            Ok(())
        })?;
        let digest8 = sha8.finalize();

        assert_eq!(rects8, ref_rects);
        assert_eq!(digest8, digest1);
        assert_eq!(stats8.tiles_processed, stats1.tiles_processed);
        assert!(stats8.max_reorder_buffered <= 16);
        assert_eq!(starts.load(Ordering::SeqCst), stops.load(Ordering::SeqCst));
        assert_eq!(budget8.current_memory_bytes(), 0);
        Ok(())
    }

    #[test]
    fn ordered_sink_coordinator_strictly_bounds_in_flight_reorder_window() -> FfpResult<()> {
        let budget = Budget::preset_default();
        let total = 48usize;
        let max_in_flight = 6usize;
        let coord = Arc::new(OrderedSinkCoordinator::new(total, max_in_flight)?);
        let cursor = Arc::new(AtomicUsize::new(0));

        // 8 producers pull sequential indices and invert short latencies so higher
        // indices complete before lower ones, exercising the bounded reorder window.
        let mut handles = Vec::new();
        for tid in 0..8usize {
            let c = Arc::clone(&coord);
            let b = budget.clone();
            let cur = Arc::clone(&cursor);
            handles.push(thread::spawn(move || -> FfpResult<()> {
                loop {
                    let idx = cur.fetch_add(1, Ordering::AcqRel);
                    if idx >= total {
                        break;
                    }
                    if idx % 8 == 0 {
                        thread::sleep(Duration::from_millis(4));
                    }
                    let tile = TileBuffer::new_zeroed(
                        Rect::new(idx as u32, tid as u32, 4, 4),
                        PixelFormat::RGBA8,
                        &b,
                    )?;
                    c.push(idx, tile)?;
                }
                Ok(())
            }));
        }

        let mut delivered = Vec::new();
        while let Some((idx, tile)) = coord.next_ordered()? {
            assert_eq!(tile.rect().x, idx as u32);
            delivered.push(idx);
            if delivered.len() % 5 == 0 {
                thread::sleep(Duration::from_millis(2));
            }
        }

        for h in handles {
            assert!(h.join().is_ok());
        }

        let expected: Vec<usize> = (0..total).collect();
        assert_eq!(delivered, expected);
        let stats = coord.stats();
        assert_eq!(stats.tiles_delivered, total);
        assert!(stats.max_buffered <= max_in_flight);
        assert_eq!(budget.current_memory_bytes(), 0);
        Ok(())
    }

    #[test]
    fn sink_error_aborts_parallel_workers_cleanly_with_zero_leak() -> FfpResult<()> {
        let budget = Budget::preset_default();
        let starts = Arc::new(AtomicUsize::new(0));
        let stops = Arc::new(AtomicUsize::new(0));

        let mut b = DagBuilder::new();
        let root = b.add_op(DelayedPatternSource {
            desc: ImageDescriptor::new(512, 512, PixelFormat::RGBA8),
            pattern: SynthPattern::ColorBars,
            access: AccessPattern::Random,
            delay_mode: false,
            starts: Arc::clone(&starts),
            stops: Arc::clone(&stops),
        })?;
        let graph = Arc::new(b.build());

        let cfg = ScheduleConfig {
            tile_size: Size::new(64, 64),
            strip_height: 16,
            threads: 4,
            max_in_flight: Some(4),
        };
        let mut seen = 0usize;
        let res = TileScheduler::execute(&graph, root, &budget, &cfg, |_, _| {
            seen += 1;
            if seen == 5 {
                return Err(FfpError::corrupt_data("sink aborted mid-stream"));
            }
            Ok(())
        });

        assert_eq!(
            res.err().map(|e| e.status_code()),
            Some(StatusCode::CorruptData)
        );
        assert_eq!(starts.load(Ordering::SeqCst), stops.load(Ordering::SeqCst));
        assert_eq!(budget.current_memory_bytes(), 0);
        Ok(())
    }
}
