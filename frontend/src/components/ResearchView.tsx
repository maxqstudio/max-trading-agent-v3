import { HumanSupervisionView } from './HumanSupervisionView';
import React, { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Copy,
  Database,
  FileCode2,
  FlaskConical,
  Play,
  RefreshCw,
  Upload,
} from 'lucide-react';
import { api } from '../api/client';
import { human } from '../labels';

interface Props {
  onToast: (msg: string) => void;
}

interface CoverageRow {
  symbol: string;
  bars: number;
  from_utc: string;
  to_utc: string;
  duration_days: number;
  pct_of_window: number;
  historical_status?: string;
  timezone_status?: string;
  quality?: {observed_gap_intervals: number; max_interval_seconds: number; invalid_spread_bars: number; zero_spread_bars: number; min_spread_points: number | null; max_spread_points: number | null; mean_spread_points: number | null} | null;
}

interface SharedReturnMetrics {
  pairs: number;
  by_style: Record<string, { samples: number; mae_r: number; rmse_r: number; baseline_rmse_r: number; mean_predicted_r: number; mean_realized_r: number }>;
  policy: { normal: number; hitrun: number; no_trade: number; mean_net_money_per_opportunity: number; normal_baseline_mean_money: number; hitrun_baseline_mean_money: number } | null;
}

interface DimensionMetrics {
  symbol: string;
  strategy_id: string;
  regime: string;
  style: string;
  samples?: number;
  total_trades?: number;
  net_money?: number;
  profit_factor?: number | null;
  win_rate?: number;
  sharpe_ratio?: number | null;
  max_drawdown_pct?: number;
  mean_predicted_r?: number | null;
  mean_realized_r?: number | null;
  expected_r?: number | null;
  realized_r?: number | null;
  mae_r?: number | null;
  rmse_r?: number | null;
  baseline_rmse_r?: number | null;
  prediction_mae_r?: number | null;
  transaction_costs?: { commission: number; spread: number; slippage: number };
}

interface PortfolioBookMetrics {
  net_money: number;
  realized_money?: number;
  closed_trades: number;
  open_positions: number;
  max_drawdown_pct: number;
  profit_factor?: number | null;
  win_rate?: number;
  sharpe_ratio?: number | null;
  expected_r?: number | null;
  realized_r?: number | null;
  prediction_mae_r?: number | null;
  max_positions?: number;
  max_margin_proxy_money?: number;
  data_gaps_with_exposure?: number;
  transaction_costs?: { commission: number; spread: number; slippage: number };
  equity_curve?: Array<{ day_utc: number; equity: number }>;
  by_dimension?: DimensionMetrics[];
}

interface PortfolioMetrics {
  status: string;
  report_id?: string;
  persisted?: boolean;
  checks?: Record<string, boolean>;
  books: Record<string, PortfolioBookMetrics>;
  limitations?: string[];
}

interface AuditPayload {
  walk_forward?: {
    status: string;
    configuration?: Record<string, number>;
    eligible_symbols?: string[];
    excluded_symbols?: Record<string, { reason: string; bars: number; start_utc: number; end_utc: number; duplicate_timestamps?: number; off_minute_grid?: number; gaps_over_60_seconds?: number; max_gap_seconds?: number }>;
    data_quality?: Record<string, { duplicate_timestamps: number; off_minute_grid: number; gaps_over_60_seconds: number; max_gap_seconds: number; invalid_bar_identity: number }>;
    fold_count?: number;
    folds?: Array<{ fold: number; status: string; train_pairs: number; validation_pairs: number; oos_pairs: number }>;
    combined_oos?: {
      predictions: number;
      unique_opportunities: number;
      by_dimension?: DimensionMetrics[];
      policy_by_symbol?: Record<string, { opportunities: number; normal: number; hitrun: number; no_trade: number; net_money: number }>;
      by_style: Record<string, { samples: number; mae_r: number | null; rmse_r: number | null; baseline_rmse_r: number | null }>;
      policy: { normal: number; hitrun: number; no_trade: number; mean_net_money_per_opportunity: number | null };
    };
    portfolio?: PortfolioMetrics | null;
  };
  shared_return?: {
    status: string;
    train_pairs: number;
    validation_pairs: number;
    gate_pairs: number;
    artifact_saved: boolean;
    validation: SharedReturnMetrics | null;
    gate: SharedReturnMetrics | null;
    portfolio?: PortfolioMetrics | null;
  } | null;
  generated_utc: string;
  window_bars?: number;
  server_offset_sec: number;
  dry_run: boolean;
  force: boolean;
  mode_label: string;
  coverage: CoverageRow[];
  paired_dataset?: {
    dataset_id: string;
    feature_schema: string;
    cutoff: number;
    persisted: boolean;
    setups: number;
    complete_pairs: number;
    infeasible: number;
    censored: number;
    status: string;
  } | null;
  warnings: string[];
  markdown_report?: string;
}

const phaseLabels: Record<string, string> = {
  loading_bars: 'Loading closed bars...',
  loading_experiences: 'Reading completed Paper experiences...',
  historical_paired_replay: 'Replaying historical Normal / Hit & Run outcomes...',
  rolling_walk_forward: 'Running rolling walk-forward folds...',
  rolling_portfolio_replay: 'Replaying the combined OOS portfolio...',
  final_untouched_holdout_training: 'Evaluating the untouched holdout...',
  final_holdout_portfolio_replay: 'Replaying the final holdout portfolio...',
  saving_results: 'Saving training evidence...',
};

interface ResearchStatus {
  running: boolean;
  phase?: string | null;
  last_job?: {
    status: string;
    dry_run?: boolean;
    message?: string;
    challenger_status?: string;
  } | null;
  server_offset_sec: number;
  coverage: CoverageRow[];
  shared_champion: { trained: boolean; train_pairs: number; model_version: string | null; availability_reason: string; registry_error: string | null };
  experiences?: { total: number; with_features: number; sources: Array<{ source: string; weight: number; total: number; with_features: number }> };
  paired_experiences?: {
    collected_paper_rows: number;
    eligible_style_rows: number;
    valid_paired_experiences: number;
    incomplete_pairs: number;
    duplicate_pairs: number;
    rejected: Record<string, number>;
    composition_by_source: Record<string, number>;
    composition_by_symbol: Record<string, number>;
  };
  training_status?: {
    status: string;
    phase?: string | null;
    running: boolean;
    last_error?: string | null;
    last_attempt_ms?: number | null;
    last_successful_training_ms?: number | null;
    next_scheduled_training_ms?: number | null;
    dataset_watermark?: number;
    last_dataset_id?: string | null;
    last_trained_model_version?: string | null;
    last_dataset_composition?: {
      training_sources?: Record<string, number>;
      training_symbols?: Record<string, number>;
      paper_pairs_in_final_fit?: number;
      paper_pairs_collected?: number;
      valid_pairs_in_final_fit?: number;
      model_fit_completed?: boolean;
    };
    walk_forward_progress?: { completed_folds: number; total_folds: number; current_fold?: number | null; trained_folds?: number };
    last_result?: { status?: string; research_status?: string };
    model?: { model_version?: string | null; availability_reason?: string };
  };
  training_configuration?: { schedule_interval_minutes: number; minimum_new_paired_experiences: number; source_weights: Record<string, number> };
  last_shared_evolution?: { status: string; walk_forward?: { status: string; fold_count?: number; oos_predictions?: number; unique_oos_opportunities?: number }; portfolio_status?: string | null } | null;
  champion?: { version_id: string; status: string; oos_metrics: Record<string, number>; note: string };
  challenger?: { version_id: string; status: string; oos_metrics: Record<string, number>; shadow_trades: number; shadow_pf: number; shadow_max_dd_pct: number; rejection_reason: string } | null;
  last_audit: AuditPayload | null;
}

const fmt = (v: number | null | undefined, d = 4) =>
  v == null || !Number.isFinite(v) ? 'N/A' : v.toFixed(d);

const EquityCurve: React.FC<{ points?: Array<{ day_utc: number; equity: number }> }> = ({ points = [] }) => {
  if (points.length < 2) return <p className="text-[#8A9BB5]">At least two daily marks are needed to draw an equity curve.</p>;
  const values = points.map((point) => point.equity);
  const low = Math.min(...values);
  const span = Math.max(...values) - low || 1;
  const line = points.map((point, index) => {
    const x = (index / (points.length - 1)) * 600;
    const y = 120 - ((point.equity - low) / span) * 108;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(' ');
  const first = new Date(points[0].day_utc * 86_400_000).toLocaleDateString();
  const last = new Date(points[points.length - 1].day_utc * 86_400_000).toLocaleDateString();
  return (
    <div className="space-y-1">
      <svg role="img" aria-label={`Daily marked equity from ${first} to ${last}`} viewBox="0 0 600 132" className="w-full h-28 rounded bg-[#070B12]">
        <title>Daily marked equity</title>
        <line x1="0" y1="120" x2="600" y2="120" stroke="#1F2D45" strokeWidth="1" />
        <polyline points={line} fill="none" stroke="#06B6D4" strokeWidth="2" vectorEffect="non-scaling-stroke" />
      </svg>
      <div className="flex justify-between mono text-[10px] text-[#8A9BB5]"><span>{first} · {fmt(low, 2)}</span><span>{last} · {fmt(values[values.length - 1], 2)}</span></div>
    </div>
  );
};

const PortfolioBookTable: React.FC<{ books: Record<string, PortfolioBookMetrics> }> = ({ books }) => (
  <div className="overflow-x-auto">
    <table className="w-full text-left mono">
      <thead className="text-[#8A9BB5]"><tr><th className="py-1">Book</th><th>Net</th><th>PF</th><th>Win %</th><th>Daily Sharpe</th><th>Max DD</th><th>Closed / Open</th><th>Expected / realized R</th><th>MAE</th><th>Costs C/S/Sl</th><th>Margin proxy</th></tr></thead>
      <tbody className="divide-y divide-[#1F2D45]">
        {Object.entries(books).map(([name, book]) => (
          <tr key={name}>
            <td className="py-1.5">{human(name)}</td><td>{fmt(book.net_money, 2)}</td>
            <td>{fmt(book.profit_factor, 2)}</td><td>{fmt((book.win_rate ?? 0) * 100, 1)}%</td>
            <td>{fmt(book.sharpe_ratio, 2)}</td><td>{fmt(book.max_drawdown_pct, 2)}%</td>
            <td>{book.closed_trades} / {book.open_positions}</td>
            <td>{fmt(book.expected_r)} / {fmt(book.realized_r)}R</td><td>{fmt(book.prediction_mae_r)}R</td>
            <td>{fmt(book.transaction_costs?.commission, 2)} / {fmt(book.transaction_costs?.spread, 2)} / {fmt(book.transaction_costs?.slippage, 2)}</td>
            <td>{fmt(book.max_margin_proxy_money, 2)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  </div>
);

const DimensionTable: React.FC<{ rows?: DimensionMetrics[]; portfolio?: boolean }> = ({ rows = [], portfolio = false }) => (
  rows.length ? (
    <div className="overflow-x-auto">
      <table className="w-full text-left mono">
        <thead className="text-[#8A9BB5]"><tr><th className="py-1">Symbol</th><th>Strategy</th><th>Regime</th><th>Exit</th><th>Samples</th>{portfolio ? <><th>Net</th><th>PF</th><th>Win %</th><th>Sharpe</th><th>Max DD</th><th>Costs C/S/Sl</th></> : <><th>Expected / realized R</th><th>MAE</th><th>RMSE / baseline</th></>}</tr></thead>
        <tbody className="divide-y divide-[#1F2D45]">
          {rows.map((row, index) => (
            <tr key={`${row.symbol}-${row.strategy_id}-${row.regime}-${row.style}-${index}`}>
              <td className="py-1.5">{row.symbol}</td><td>{human(row.strategy_id)}</td><td>{human(row.regime)}</td><td>{human(row.style)}</td>
              <td>{(row.samples ?? row.total_trades ?? 0).toLocaleString()}</td>
              {portfolio ? <>
                <td>{fmt(row.net_money, 2)}</td><td>{fmt(row.profit_factor, 2)}</td><td>{fmt((row.win_rate ?? 0) * 100, 1)}%</td>
                <td>{fmt(row.sharpe_ratio, 2)}</td><td>{fmt(row.max_drawdown_pct, 2)}%</td>
                <td>{fmt(row.transaction_costs?.commission, 2)} / {fmt(row.transaction_costs?.spread, 2)} / {fmt(row.transaction_costs?.slippage, 2)}</td>
              </> : <>
                <td>{fmt(row.mean_predicted_r ?? row.expected_r)} / {fmt(row.mean_realized_r ?? row.realized_r)}R</td>
                <td>{fmt(row.mae_r)}R</td><td>{fmt(row.rmse_r)} / {fmt(row.baseline_rmse_r)}R</td>
              </>}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  ) : <p className="text-[#8A9BB5]">No closed opportunities in this report.</p>
);

export const ResearchView: React.FC<Props> = ({ onToast }) => {
  const [status, setStatus] = useState<ResearchStatus | null>(null);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState('');
  const [dryRun, setDryRun] = useState<boolean>(false);
  const [busy, setBusy] = useState<boolean>(false);
  const [uploading, setUploading] = useState<boolean>(false);
  const [showMarkdown, setShowMarkdown] = useState<boolean>(false);
  const fileRef = useRef<HTMLInputElement | null>(null);

  const load = async () => {
    try {
      const res = (await api.getResearch()) as ResearchStatus;
      setStatus(res);
      setLoadError('');
    } catch (error) {
      setLoadError(error instanceof Error ? error.message : String(error));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
    const timer = window.setInterval(load, 6000);
    return () => window.clearInterval(timer);
  }, []);

  const runTraining = async () => {
    setBusy(true);
    try {
      const res = await api.runResearch({
        dry_run: dryRun,
        background: true,
      });
      if (res.status === 'started') {
        onToast('Training will continue while you use the dashboard.');
      } else {
        onToast(res.message || `Training Ground: ${res.status}`);
      }
      await load();
    } catch (err) {
      onToast(`Training failed: ${(err as Error).message}`);
    } finally {
      setBusy(false);
    }
  };

  const handleFileImport = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = e.target.files;
    if (!files || files.length === 0) return;
    setUploading(true);
    let totalBars = 0;
    const importedSyms: string[] = [];
    try {
      for (const file of Array.from(files)) {
        const text = await file.text();
        const res = await api.importResearchCsv(file.name, text);
        totalBars += Number(res.imported || 0);
        if (res.symbol && !importedSyms.includes(res.symbol)) {
          importedSyms.push(res.symbol);
        }
      }
      onToast(`Imported ${totalBars.toLocaleString()} M1 bars (${importedSyms.join(', ')})`);
      await load();
    } catch (err) {
      onToast(`CSV import failed: ${(err as Error).message}`);
    } finally {
      setUploading(false);
      if (fileRef.current) fileRef.current.value = '';
    }
  };

  const copyMarkdown = async () => {
    const md = status?.last_audit?.markdown_report;
    if (!md) return;
    try {
      await navigator.clipboard.writeText(md);
      onToast('Audit report copied to clipboard');
    } catch {
      onToast('Could not copy report to clipboard');
    }
  };

  const audit = status?.last_audit ?? null;
  const coverage = status?.coverage ?? [];
  const totalBars = coverage.reduce((acc, r) => acc + r.bars, 0);
  const running = busy || Boolean(status?.running);
  const rawPhase = status?.training_status?.phase || status?.phase || '';
  const foldMatch = rawPhase.match(/^wfo_fold_(\d+)_training$/);
  const phaseLabel = foldMatch
    ? `Training walk-forward fold ${foldMatch[1]}...`
    : phaseLabels[rawPhase] ?? (running ? 'Training & auditing...' : 'IDLE');
  const jobResult = status?.last_job;
  const activeJob = jobResult?.status === 'running' ? jobResult : null;
  const displayedDryRun = activeJob?.dry_run ?? dryRun;
  const jobMessage = jobResult?.message ?? (jobResult?.status === 'completed'
    ? 'Training Ground audit complete'
    : null);
  const trainStatus = status?.training_status;
  const paired = status?.paired_experiences;
  const foldProgress = trainStatus?.walk_forward_progress;
  const lastEvolution = status?.last_shared_evolution;
  const sourceComposition = trainStatus?.last_dataset_composition?.training_sources ?? {};
  const symbolComposition = trainStatus?.last_dataset_composition?.training_symbols ?? {};
  const showTime = (ms?: number | null) => ms ? new Date(ms).toLocaleString() : 'Unavailable';

  return (
    <div className="space-y-3 audited-data-view">
      {loading ? <p role="status">Loading historical coverage and training status...</p> : null}
      {loadError ? <p role="alert" className="text-[#F59E0B]">Could not refresh training data: {loadError}. Retrying automatically.</p> : null}
      {/* Header & Training Controls */}
      <div className="cockpit-card rounded-lg p-3.5 space-y-3">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="space-y-0.5">
            <div className="flex items-center gap-2">
              <FlaskConical className="w-4 h-4 text-[#06B6D4]" />
            <h2 className="text-sm font-bold">Training Ground: Shared ML research</h2>
            </div>
            <p className="text-xs text-[#8A9BB5]">
              Train paired Normal / Fixed Hit &amp; Run net R outcomes with rolling walk-forward validation and an untouched final holdout.
              Research cannot dispatch MT5 orders.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <span className="mono text-[11px] text-[#8A9BB5] px-2">60d IS · 7d validation · 7d OOS · 7d step</span>

            <label className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-md cockpit-sub text-xs cursor-pointer" title="Run the audit without staging a Challenger">
              <input
                type="checkbox"
                checked={displayedDryRun}
                onChange={(e) => setDryRun(e.target.checked)}
                disabled={running}
                className="accent-[#06B6D4]"
              />
              <span className="font-semibold">Dry Run</span>
            </label>

            <input
              ref={fileRef}
              type="file"
              accept=".csv,.tsv,.txt"
              multiple
              onChange={handleFileImport}
              className="hidden"
            />
            <button
              onClick={() => fileRef.current?.click()}
              disabled={uploading || running}
              className="px-2.5 py-1.5 rounded-md cockpit-sub hover:bg-[#162236] border border-[#1F2D45] text-xs font-semibold flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
              title="Import M1 bar CSV/TSV exported from MT5 History Center (e.g. XAUUSD_M1.csv)"
            >
              <Upload className="w-3.5 h-3.5 text-[#06B6D4]" />
              <span>{uploading ? 'Importing...' : 'Import MT5 CSV'}</span>
            </button>

            <button
              onClick={runTraining}
              disabled={running}
              className="px-3 py-1.5 rounded-md bg-[#3B82F6] hover:bg-[#2563EB] text-white text-xs font-bold flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
            >
              {running ? <RefreshCw className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
              <span>{running ? phaseLabel : 'Run Training & OOS Audit'}</span>
            </button>
          </div>
        </div>

        {/* Live Data Coverage in SQLite */}
        <div className="pt-2 border-t border-[#1F2D45] space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <div className="flex items-center gap-2 font-bold uppercase tracking-wider text-[#8A9BB5]">
              <Database className="w-3.5 h-3.5 text-[#06B6D4]" />
              <span>Local Broker M1 Data Coverage ({totalBars.toLocaleString()} total bars)</span>
            </div>
            <div className="flex items-center gap-3 mono text-[#8A9BB5]">
              <span>
                  Shared ML:{' '}
                  <b className={status?.shared_champion?.trained ? 'text-[#10B981]' : 'text-[#F59E0B]'}>
                  {status?.shared_champion?.trained
                    ? `RESEARCH PREVIEW (n=${status.shared_champion.train_pairs} pairs)`
                    : human(status?.shared_champion?.availability_reason || 'NO_APPROVED_SHARED_MODEL')}
                </b>
              </span>
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left border-collapse mono">
              <thead>
                <tr className="border-b border-[#1F2D45] text-[#8A9BB5] font-sans">
                  <th className="py-1.5 px-2">Symbol</th>
                  <th className="py-1.5 px-2 text-right">M1 Bars</th>
                  <th className="py-1.5 px-2">From (UTC)</th>
                  <th className="py-1.5 px-2">To (UTC)</th>
                  <th className="py-1.5 px-2 text-right">Span (Days)</th>
                  <th className="py-1.5 px-2 w-44">60-Day In-Sample Span</th>
                  <th className="py-1.5 px-2">Historical quality</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1F2D45]/70">
                {coverage.length === 0 ? (
                  <tr>
                    <td colSpan={7} className="py-4 text-center text-[#8A9BB5] font-sans">
                      {loading ? 'Loading historical coverage...' : loadError ? 'Historical coverage is unavailable until the connection recovers.' : 'No M1 bars in local DB yet. Sync closed bars from the bridge or import M1 history exported from MT5.'}
                    </td>
                  </tr>
                ) : (
                  coverage.map((row) => {
                    const fillPct = Math.min(100, (row.duration_days / 60) * 100);
                    const barColor =
                      fillPct >= 95
                        ? 'bg-[#10B981]'
                        : fillPct >= 50
                          ? 'bg-[#06B6D4]'
                          : 'bg-[#F59E0B]';
                    return (
                      <tr key={row.symbol}>
                        <td className="py-1.5 px-2 font-bold text-white">{row.symbol}</td>
                        <td className="py-1.5 px-2 text-right">{row.bars.toLocaleString()}</td>
                        <td className="py-1.5 px-2 text-[#8A9BB5]">{row.from_utc}</td>
                        <td className="py-1.5 px-2 text-[#8A9BB5]">{row.to_utc}</td>
                        <td className={`py-1.5 px-2 text-right font-bold ${row.duration_days >= 7 ? 'text-[#10B981]' : 'text-[#F59E0B]'}`}>
                          {row.duration_days.toFixed(2)}d
                        </td>
                        <td className="py-1.5 px-2">
                          <div className="flex items-center gap-2">
                            <div className="flex-1 h-1.5 rounded-full bg-[#070B12] overflow-hidden">
                              <div className={`h-full ${barColor}`} style={{ width: `${fillPct}%` }} />
                            </div>
                            <span className="w-10 text-right text-[#8A9BB5]">{fillPct.toFixed(0)}%</span>
                          </div>
                        </td>
                        <td className="py-1.5 px-2 text-[#8A9BB5] min-w-64">
                          <p>{human(row.historical_status || 'Historical quality unavailable')}</p>
                          {row.quality && <><p>Spread {row.quality.min_spread_points ?? 'Unavailable'}–{row.quality.max_spread_points ?? 'Unavailable'} pt · mean {row.quality.mean_spread_points?.toFixed(2) ?? 'Unavailable'}</p><p>Invalid spread {row.quality.invalid_spread_bars} · Zero spread {row.quality.zero_spread_bars}</p><p>Observed gaps {row.quality.observed_gap_intervals} · Maximum interval {row.quality.max_interval_seconds}s</p></>}
                          <p>Gaps include sessions/weekends; missing market bars are unconfirmed.</p>
                          <p>{human(row.timezone_status || 'Historical timezone unverified')}</p>
                        </td>
                      </tr>
                    );
                  })
                )}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {!running && jobMessage && (
        <p role="status" className="px-3 text-xs text-[#C4D2E8]">{jobMessage}</p>
      )}

      <div className="grid grid-cols-1 xl:grid-cols-2 gap-3">
        <div className="cockpit-card rounded-lg p-3.5 space-y-2 text-xs">
          <h3 className="font-bold uppercase tracking-wider">Paper experience intake</h3>
          <div className="grid grid-cols-2 sm:grid-cols-3 gap-2 mono">
            <div className="cockpit-sub rounded p-2">Paper rows <b>{status?.experiences?.sources.find((item) => item.source === 'PAPER')?.total.toLocaleString() ?? 'N/A'}</b></div>
            <div className="cockpit-sub rounded p-2">Style rows eligible <b>{paired?.eligible_style_rows.toLocaleString() ?? 'N/A'}</b></div>
            <div className="cockpit-sub rounded p-2">Valid pairs <b>{paired?.valid_paired_experiences.toLocaleString() ?? 'N/A'}</b></div>
            <div className="cockpit-sub rounded p-2">Incomplete <b>{paired?.incomplete_pairs.toLocaleString() ?? 'N/A'}</b></div>
            <div className="cockpit-sub rounded p-2">Duplicates <b>{paired?.duplicate_pairs.toLocaleString() ?? 'N/A'}</b></div>
            <div className="cockpit-sub rounded p-2">Features stored <b>{status?.experiences?.with_features.toLocaleString() ?? 'N/A'}</b></div>
          </div>
          <div>
            <p className="text-[#8A9BB5]">Rejected experience rows</p>
            <p className="mono">{paired && Object.keys(paired.rejected).length
              ? Object.entries(paired.rejected).map(([reason, count]) => `${human(reason)} ${count}`).join(' · ')
              : 'None recorded'}</p>
          </div>
          <p className="text-[#8A9BB5]">Current valid pair composition</p>
          <p className="mono">{paired && Object.keys(paired.composition_by_source).length
            ? Object.entries(paired.composition_by_source).map(([source, count]) => `${human(source)} ${count}`).join(' · ')
            : 'No complete compatible Normal / Fixed Hit & Run pairs yet'}</p>
          <p className="mono">{paired && Object.keys(paired.composition_by_symbol).length
            ? Object.entries(paired.composition_by_symbol).map(([symbol, count]) => `${symbol} ${count}`).join(' · ')
            : ''}</p>
        </div>

        <div className="cockpit-card rounded-lg p-3.5 space-y-2 text-xs">
          <h3 className="font-bold uppercase tracking-wider">Training scheduler and walk-forward</h3>
          <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1.5">
            <dt className="text-[#8A9BB5]">Status</dt><dd>{human(trainStatus?.status || 'IDLE')}{trainStatus?.last_result?.research_status ? ` · ${human(trainStatus.last_result.research_status)}` : ''}</dd>
            <dt className="text-[#8A9BB5]">Current phase</dt><dd>{phaseLabel}</dd>
            <dt className="text-[#8A9BB5]">Fold progress</dt><dd>{foldProgress ? `${foldProgress.completed_folds}/${foldProgress.total_folds} completed · ${foldProgress.trained_folds ?? 0} fitted` : 'No walk-forward run yet'}</dd>
            <dt className="text-[#8A9BB5]">Retrain cadence</dt><dd>{status?.training_configuration?.schedule_interval_minutes ?? 1440} minutes · {status?.training_configuration?.minimum_new_paired_experiences ?? 10} new valid pairs minimum</dd>
            <dt className="text-[#8A9BB5]">Last successful training</dt><dd>{showTime(trainStatus?.last_successful_training_ms)}</dd>
            <dt className="text-[#8A9BB5]">Next scheduled run</dt><dd>{showTime(trainStatus?.next_scheduled_training_ms)}</dd>
            <dt className="text-[#8A9BB5]">Paper data watermark</dt><dd>{trainStatus?.dataset_watermark ? showTime(trainStatus.dataset_watermark * 1000) : 'Unavailable'}</dd>
            <dt className="text-[#8A9BB5]">Last model fit</dt><dd className="mono break-all">{trainStatus?.last_trained_model_version || 'Unavailable'}</dd>
          </dl>
          {trainStatus?.last_error ? <p className="text-[#F59E0B]">Last error: {human(trainStatus.last_error)}</p> : null}
          {lastEvolution?.walk_forward ? (
            <p className="mono">Latest WFO: {human(lastEvolution.walk_forward.status)} · {lastEvolution.walk_forward.fold_count ?? 0} folds · {(lastEvolution.walk_forward.oos_predictions ?? 0).toLocaleString()} OOS predictions · {(lastEvolution.walk_forward.unique_oos_opportunities ?? 0).toLocaleString()} opportunities · Portfolio {human(lastEvolution.portfolio_status || 'NOT_RUN')}</p>
          ) : null}
        </div>

        <div className="cockpit-card rounded-lg p-3.5 space-y-2 text-xs">
          <h3 className="font-bold uppercase tracking-wider">Last dataset used by training</h3>
          <p className="mono break-all">Dataset: {trainStatus?.last_dataset_id || 'No eligible training dataset recorded'}</p>
          <p className="mono">Pairs in final fit: {trainStatus?.last_dataset_composition?.valid_pairs_in_final_fit ?? 'N/A'} · Paper pairs: {trainStatus?.last_dataset_composition?.paper_pairs_in_final_fit ?? 'N/A'} / {trainStatus?.last_dataset_composition?.paper_pairs_collected ?? 'N/A'} collected · Fit completed: {trainStatus?.last_dataset_composition?.model_fit_completed == null ? 'N/A' : trainStatus.last_dataset_composition.model_fit_completed ? 'yes' : 'no'}</p>
          <p className="text-[#8A9BB5]">By source · configured weight</p>
          <p className="mono">{Object.keys(sourceComposition).length
            ? Object.entries(sourceComposition).map(([source, count]) => `${human(source)} ${count} · ${status?.training_configuration?.source_weights[source] ?? 'N/A'}`).join(' / ')
            : 'No experience source was consumed yet'}</p>
          <p className="text-[#8A9BB5]">By symbol</p>
          <p className="mono">{Object.keys(symbolComposition).length
            ? Object.entries(symbolComposition).map(([symbol, count]) => `${symbol} ${count}`).join(' · ')
            : 'No symbol composition recorded'}</p>
        </div>

        <div className="cockpit-card rounded-lg p-3.5 space-y-2 text-xs">
          <h3 className="font-bold uppercase tracking-wider">Champion and challenger</h3>
          <div className="cockpit-sub rounded p-2 space-y-1">
            <b>Champion · {status?.champion?.version_id || 'Unavailable'}</b>
            <p className="mono">{human(status?.champion?.status || 'UNKNOWN')} · trades {status?.champion?.oos_metrics?.total_trades ?? 0} · net {fmt(status?.champion?.oos_metrics?.net_return_pct, 2)}% · PF {fmt(status?.champion?.oos_metrics?.profit_factor, 2)} · max DD {fmt(status?.champion?.oos_metrics?.max_drawdown_pct, 2)}%</p>
          </div>
          <div className="cockpit-sub rounded p-2 space-y-1">
            <b>Challenger · {status?.challenger?.version_id || 'None staged'}</b>
            <p className="mono">{status?.challenger
              ? `${human(status.challenger.status)} · trades ${status.challenger.oos_metrics?.total_trades ?? 0} · net ${fmt(status.challenger.oos_metrics?.net_return_pct, 2)}% · PF ${fmt(status.challenger.oos_metrics?.profit_factor, 2)} · max DD ${fmt(status.challenger.oos_metrics?.max_drawdown_pct, 2)}% · Shadow ${status.challenger.shadow_trades} trades`
              : 'No challenger staged'}</p>
          </div>
          {status?.challenger?.rejection_reason ? <p className="text-[#F59E0B]">{human(status.challenger.rejection_reason)}</p> : null}
        </div>
      </div>

      {/* Audit Results */}
      {!audit ? (
        <div className="cockpit-card rounded-lg p-8 text-center space-y-2">
          <FlaskConical className="w-8 h-8 text-[#06B6D4] mx-auto opacity-80" />
          <div className="text-sm font-bold">No Training Ground Audit Yet</div>
          <p className="text-xs text-[#8A9BB5] max-w-lg mx-auto">
            Click <b>Run Training &amp; OOS Audit</b> above to train Shared ML on local M1 history and inspect chronological holdouts and portfolio replay.
          </p>
        </div>
      ) : (
        <>
          {/* Overfitting Risk Diagnosis Banner */}
          <div
            className={`cockpit-card rounded-lg p-3.5 border ${
              audit.warnings.length > 0
                ? 'border-[#F59E0B]/50 bg-[#F59E0B]/5'
                : 'border-[#10B981]/50 bg-[#10B981]/5'
            }`}
          >
            <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
              <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider">
                {audit.warnings.length > 0 ? (
                  <AlertTriangle className="w-4 h-4 text-[#F59E0B]" />
                ) : (
                  <CheckCircle2 className="w-4 h-4 text-[#10B981]" />
                )}
                <span>Scientist Overfitting Diagnosis</span>
                <span className="mono px-2 py-0.5 rounded bg-[#070B12] text-[#8A9BB5] font-semibold normal-case">
                  {audit.mode_label} · {audit.generated_utc}
                </span>
              </div>
              <div className="flex items-center gap-2">
                <button
                  onClick={() => setShowMarkdown((v) => !v)}
                  className="px-2 py-1 rounded cockpit-sub text-xs font-semibold flex items-center gap-1 cursor-pointer hover:bg-[#162236]"
                >
                  <FileCode2 className="w-3.5 h-3.5 text-[#06B6D4]" />
                  <span>{showMarkdown ? 'Hide Raw Report' : 'Raw Markdown'}</span>
                </button>
                <button
                  onClick={copyMarkdown}
                  className="px-2 py-1 rounded cockpit-sub text-xs font-semibold flex items-center gap-1 cursor-pointer hover:bg-[#162236]"
                >
                  <Copy className="w-3.5 h-3.5 text-[#8A9BB5]" />
                  <span>Copy</span>
                </button>
              </div>
            </div>

            {audit.warnings.length === 0 ? (
              <div className="text-xs text-[#6EE7B7]">
                No automated overfitting warnings triggered at current audit thresholds (span ≥ 7d, OOS setups ≥ 100, healthy ML generalization gap, ECE ≤ 0.08).
              </div>
            ) : (
              <div className="flex flex-wrap gap-2">
                {audit.warnings.map((w, idx) => (
                  <span
                    key={idx}
                    className="px-2.5 py-1 rounded-md bg-[#F59E0B]/15 border border-[#F59E0B]/35 text-[#FCD34D] text-xs font-medium"
                  >
                    {w}
                  </span>
                ))}
              </div>
            )}
            <p className="text-[11px] text-[#8A9BB5] mt-2">
              Model selection and the Champion Gate use separate holdouts.
            </p>
          </div>

          {audit.paired_dataset && (
            <div className="cockpit-card rounded-lg p-3.5 space-y-2 text-xs">
              <h3 className="font-bold uppercase tracking-wider">Paired Normal / Fixed Hit &amp; Run dataset</h3>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 mono">
                <div className="cockpit-sub rounded p-2">Setups <b>{audit.paired_dataset.setups.toLocaleString()}</b></div>
                <div className="cockpit-sub rounded p-2">Complete pairs <b>{audit.paired_dataset.complete_pairs.toLocaleString()}</b></div>
                <div className="cockpit-sub rounded p-2">Infeasible <b>{audit.paired_dataset.infeasible.toLocaleString()}</b></div>
                <div className="cockpit-sub rounded p-2">Censored <b>{audit.paired_dataset.censored.toLocaleString()}</b></div>
              </div>
              <p className="text-[#8A9BB5]">Research only · {audit.paired_dataset.persisted ? 'Saved dataset' : 'Dry run'} · Shared ML research input; no MT5 execution.</p>
              <p className="mono text-[10px] text-[#8A9BB5] break-all">{audit.paired_dataset.dataset_id}</p>
            </div>
          )}

          {audit.walk_forward && (
            <div className="cockpit-card rounded-lg p-3.5 space-y-2 text-xs">
              <h3 className="font-bold uppercase tracking-wider">Rolling Walk-Forward OOS</h3>
              <p className="mono">{human(audit.walk_forward.status)} · {audit.walk_forward.fold_count ?? audit.walk_forward.folds?.length ?? 0} folds · eligible markets {(audit.walk_forward.eligible_symbols ?? []).join(', ') || 'None'}</p>
              {Object.keys(audit.walk_forward.data_quality ?? {}).length > 0 && (
                <p className="mono text-[#8A9BB5]">M1 data quality · {Object.entries(audit.walk_forward.data_quality ?? {}).map(([symbol, row]) => `${symbol}: duplicates ${row.duplicate_timestamps}, off-grid ${row.off_minute_grid}, gaps >1m ${row.gaps_over_60_seconds}, max gap ${row.max_gap_seconds}s`).join(' / ')}</p>
              )}
              {Object.keys(audit.walk_forward.excluded_symbols ?? {}).length > 0 && (
                <p className="text-[#F59E0B]">Coverage or data quality excluded: {Object.entries(audit.walk_forward.excluded_symbols ?? {}).map(([symbol, item]) => `${symbol} · ${human(item.reason)} · ${item.bars.toLocaleString()} bars · dup ${item.duplicate_timestamps ?? 0} · off-grid ${item.off_minute_grid ?? 0} · gaps >1m ${item.gaps_over_60_seconds ?? 0} · max gap ${item.max_gap_seconds ?? 0}s`).join(' / ')}</p>
              )}
              {(audit.walk_forward.folds ?? []).length > 0 ? (
                <div className="overflow-x-auto">
                  <table className="w-full text-left mono">
                    <thead className="text-[#8A9BB5]"><tr><th className="py-1">Fold</th><th>Status</th><th>Train pairs</th><th>Validation pairs</th><th>OOS pairs</th></tr></thead>
                    <tbody className="divide-y divide-[#1F2D45]">
                      {(audit.walk_forward.folds ?? []).map((fold) => (
                        <tr key={fold.fold}><td className="py-1.5">{fold.fold}</td><td>{human(fold.status)}</td><td>{fold.train_pairs.toLocaleString()}</td><td>{fold.validation_pairs.toLocaleString()}</td><td>{fold.oos_pairs.toLocaleString()}</td></tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : <p className="text-[#8A9BB5]">No fold was eligible; no fold model was fitted.</p>}
              {audit.walk_forward.combined_oos && (
                <div className="cockpit-sub rounded p-2 space-y-1">
                  <b>Chronological combined OOS · {audit.walk_forward.combined_oos.unique_opportunities.toLocaleString()} market opportunities · {audit.walk_forward.combined_oos.predictions.toLocaleString()} style predictions</b>
                  {Object.entries(audit.walk_forward.combined_oos.by_style).map(([style, metrics]) => (
                    <p key={style} className="mono">{human(style)} · MAE {fmt(metrics.mae_r)}R · RMSE {fmt(metrics.rmse_r)}R · baseline RMSE {fmt(metrics.baseline_rmse_r)}R · n={metrics.samples}</p>
                  ))}
                  <p className="mono">Policy · Normal {audit.walk_forward.combined_oos.policy.normal} · Fixed Hit &amp; Run {audit.walk_forward.combined_oos.policy.hitrun} · No Trade {audit.walk_forward.combined_oos.policy.no_trade} · mean net money / opportunity {fmt(audit.walk_forward.combined_oos.policy.mean_net_money_per_opportunity, 2)}</p>
                  {Object.keys(audit.walk_forward.combined_oos.policy_by_symbol ?? {}).length > 0 && (
                    <p className="mono">Policy by symbol · {Object.entries(audit.walk_forward.combined_oos.policy_by_symbol ?? {}).map(([symbol, row]) => `${symbol}: ${row.opportunities} opportunities · N/H/NT ${row.normal}/${row.hitrun}/${row.no_trade} · net ${fmt(row.net_money, 2)}`).join(' / ')}</p>
                  )}
                </div>
              )}
              {audit.walk_forward.combined_oos?.by_dimension && (
                <div className="space-y-1">
                  <b className="text-[#8A9BB5]">OOS prediction quality by symbol, strategy, regime, and exit style</b>
                  <DimensionTable rows={audit.walk_forward.combined_oos.by_dimension} />
                </div>
              )}
              {audit.walk_forward.portfolio && (
                <>
                  <p className="mono">WFO portfolio replay · {human(audit.walk_forward.portfolio.status)}</p>
                  <PortfolioBookTable books={audit.walk_forward.portfolio.books} />
                  <EquityCurve points={audit.walk_forward.portfolio.books.shared?.equity_curve} />
                  <b className="text-[#8A9BB5]">Shared policy portfolio by symbol, strategy, regime, and exit style</b>
                  <DimensionTable rows={audit.walk_forward.portfolio.books.shared?.by_dimension} portfolio />
                  <p className="text-[#8A9BB5]">Sharpe uses annualized daily marked-equity returns with zero risk-free rate (√252). Group Sharpe uses daily realized net money over the same initial portfolio equity. Costs are modeled commission, spread, and round-trip slippage estimates.</p>
                </>
              )}
              <p className="text-[#8A9BB5]">OOS folds are evaluated in chronological portfolio replay. The separate final holdout remains untouched for the Champion Gate.</p>
            </div>
          )}

          {audit.shared_return && (
            <div className="cockpit-card rounded-lg p-3.5 space-y-2 text-xs">
              <h3 className="font-bold uppercase tracking-wider">Shared Expected Return: research only</h3>
              <p className="mono">{human(audit.shared_return.status)} · Train {audit.shared_return.train_pairs} · Validation {audit.shared_return.validation_pairs} · Final holdout {audit.shared_return.gate_pairs} pairs</p>
              {(['validation', 'gate'] as const).map((partition) => {
                const stats = audit.shared_return?.[partition];
                if (!stats?.policy) return null;
                return (
                  <div key={partition} className="cockpit-sub rounded p-2 space-y-1">
                    <b>{partition === 'gate' ? 'Final holdout' : 'Validation'}</b>
                    <p className="mono">Normal {stats.policy.normal} · Hit &amp; Run {stats.policy.hitrun} · No Trade {stats.policy.no_trade}</p>
                    <p className="mono">Mean net money / opportunity {fmt(stats.policy.mean_net_money_per_opportunity)} · Normal baseline {fmt(stats.policy.normal_baseline_mean_money)} · Hit &amp; Run baseline {fmt(stats.policy.hitrun_baseline_mean_money)}</p>
                    {Object.entries(stats.by_style).map(([style, m]) => (
                      <p key={style} className="mono">{human(style)}: RMSE {fmt(m.rmse_r)}R · baseline {fmt(m.baseline_rmse_r)}R · bias {fmt(m.mean_predicted_r - m.mean_realized_r)}R</p>
                    ))}
                  </div>
                );
              })}
              <p className="text-[#8A9BB5]">{audit.shared_return.artifact_saved ? 'Research snapshot saved.' : 'No research snapshot saved.'} Not active in MT5. Opportunity-level results, not portfolio performance.</p>
            </div>
          )}

          {audit.shared_return?.portfolio && (
            <div className="cockpit-card rounded-lg p-3.5 space-y-2 text-xs">
              <h3 className="font-bold uppercase tracking-wider">Portfolio replay: final holdout</h3>
              <p className="mono">{human(audit.shared_return.portfolio.status)} · Research only</p>
              <PortfolioBookTable books={audit.shared_return.portfolio.books} />
              <EquityCurve points={audit.shared_return.portfolio.books.shared?.equity_curve} />
              <b className="text-[#8A9BB5]">Shared policy final holdout by symbol, strategy, regime, and exit style</b>
              <DimensionTable rows={audit.shared_return.portfolio.books.shared?.by_dimension} portfolio />
              {Object.entries(audit.shared_return.portfolio.checks ?? {}).map(([name, ok]) => (
                <p key={name} className={ok ? 'text-[#6EE7B7]' : 'text-[#F59E0B]'}>{human(name)}: {ok ? 'PASS' : 'FAIL'}</p>
              ))}
              <p className="text-[#8A9BB5]">Hypothetical margin proxy, not actual MT5 margin. No execution authority. Sharpe uses annualized daily marked-equity returns with zero risk-free rate (√252); costs are modeled commission, spread, and round-trip slippage estimates.</p>
              <p className="mono text-[10px] text-[#8A9BB5] break-all">{audit.shared_return.portfolio.report_id}</p>
            </div>
          )}

          {showMarkdown && audit.markdown_report && (
            <div className="cockpit-card rounded-lg p-3.5 space-y-2">
              <div className="flex items-center justify-between text-xs font-bold uppercase tracking-wider text-[#8A9BB5]">
                <span>Raw Scientist Audit Report (Markdown)</span>
                <button
                  onClick={copyMarkdown}
                  className="px-2 py-0.5 rounded cockpit-sub text-xs font-semibold cursor-pointer hover:bg-[#162236]"
                >
                  Copy
                </button>
              </div>
              <pre className="p-3 rounded bg-[#070B12] border border-[#1F2D45] text-[11px] mono text-[#CBD5E1] overflow-x-auto whitespace-pre-wrap max-h-96 overflow-y-auto">
                {audit.markdown_report}
              </pre>
            </div>
          )}
        </>
      )}
      <HumanSupervisionView />
    </div>
  );
};
