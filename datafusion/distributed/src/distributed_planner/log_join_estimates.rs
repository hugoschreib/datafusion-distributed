use std::sync::Arc;

use datafusion::common::config::ConfigOptions;
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::common::{Result, Statistics};
use datafusion::physical_optimizer::{
    ConfigOnlyContext, PhysicalOptimizerContext, PhysicalOptimizerRule,
};
use datafusion::physical_plan::joins::HashJoinExec;
use datafusion::physical_plan::operator_statistics::StatisticsRegistry;
use datafusion::physical_plan::{ExecutionPlan, StatisticsArgs, StatisticsContext};

#[derive(Debug)]
pub(super) struct LogJoinEstimates(pub(super) Arc<dyn PhysicalOptimizerRule + Send + Sync>);

impl PhysicalOptimizerRule for LogJoinEstimates {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        config: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.optimize_with_context(plan, &ConfigOnlyContext::new(config))
    }

    fn optimize_with_context(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        context: &dyn PhysicalOptimizerContext,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        // Report the selected inputs before later rules reshape the plan.
        let plan = self.0.optimize_with_context(plan, context)?;
        let config = &context.config_options().optimizer;
        let default_registry;
        let registry = if config.use_statistics_registry {
            Some(match context.statistics_registry() {
                Some(registry) => registry,
                None => {
                    default_registry = StatisticsRegistry::default_with_builtin_providers();
                    &default_registry
                }
            })
        } else {
            None
        };
        plan.apply(|node| {
            if let Some(join) = node.downcast_ref::<HashJoinExec>() {
                let build = estimate(join.left().as_ref(), registry)
                    .map(|stats| (stats.num_rows, stats.total_byte_size));
                let probe = estimate(join.right().as_ref(), registry)
                    .map(|stats| (stats.num_rows, stats.total_byte_size));
                eprintln!(
                    "DFX_JOIN_ESTIMATE mode={:?} keys={:?} build_rows_bytes={build:?} probe_rows_bytes={probe:?} collect_byte_threshold={} collect_row_threshold={} statistics_registry={}",
                    join.mode,
                    join.on(),
                    config.hash_join_single_partition_threshold,
                    config.hash_join_single_partition_threshold_rows,
                    registry.is_some(),
                );
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        Ok(plan)
    }

    fn name(&self) -> &str {
        self.0.name()
    }

    fn schema_check(&self) -> bool {
        self.0.schema_check()
    }
}

fn estimate(
    plan: &dyn ExecutionPlan,
    registry: Option<&StatisticsRegistry>,
) -> Result<Arc<Statistics>> {
    match registry {
        Some(registry) => registry
            .compute(plan)
            .map(|stats| Arc::clone(stats.base_arc())),
        None => StatisticsContext::new().compute(plan, &StatisticsArgs::new()),
    }
}
