export interface HumanRecord {
  intervention_id: string;
  status: 'PENDING' | 'COMPLETE' | 'CENSORED';
  snapshot: {symbol: string; strategy: string; style: string; book: string; entry_regime: string; decision_time_utc: number; position_id: string; [key: string]: unknown};
  manual: {net_money: number; net_r: number};
  outcome: {net_money?: number; net_r?: number | null; human_advantage_r?: number; comparison?: string; reason?: string} | null;
}
export interface HumanSupervision {
  status: string; manual_closes: number; completed_comparisons: number; pending_counterfactuals: number; censored_counterfactuals: number;
  human_better: number; robot_better: number; equivalent: number; average_human_advantage_r: number | null;
  manual_net_money: number; compared_manual_net_money: number; original_policy_net_money: number | null;
  eligible_original_policy_experiences: number; original_policy_experiences_consumed: number;
  eligible_exit_training_experiences: number; exit_experiences_consumed: number; exit_training_gate: string;
  last_human_dataset_watermark: number | null; last_human_model_training_ms: number | null;
  rejected_exit_training: Record<string, number>; records: HumanRecord[];
  training_consumption: {intervention_id: string; dataset_id: string; model_version: string; phase: string; trained_at_ms: number}[];
  training: {status: string; phase?: string | null; last_successful_training_ms?: number | null; next_scheduled_training_ms?: number | null};
}
