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
}

interface CalibrationRow {
  lower: number;
  upper: number;
  predicted: number;
  actual: number;
  gap: number;
  count: number;
}

interface GroupMetricRow {
  group: string;
  total_trades: number;
  win_rate: number | null;
  profit_factor: number | null;
  expectancy_r: number | null;
  max_drawdown_pct: number | null;
}

interface SharedReturnMetrics {
  pairs: number;
  by_style: Record<string, { samples: number; mae_r: number; rmse_r: number; baseline_rmse_r: number; mean_predicted_r: number; mean_realized_r: number }>;
  policy: { normal: number; hitrun: number; no_trade: number; mean_net_money_per_opportunity: number; normal_baseline_mean_money: number; hitrun_baseline_mean_money: number } | null;
}

interface AuditPayload {
  shared_return?: {
    status: string;
    train_pairs: number;
    validation_pairs: number;
    gate_pairs: number;
    artifact_saved: boolean;
    validation: SharedReturnMetrics | null;
    gate: SharedReturnMetrics | null;
    portfolio?: {
      status: string;
      report_id: string;
      persisted: boolean;
      checks: Record<string, boolean>;
      books: Record<string, { net_money: number; realized_money: number; closed_trades: number; open_positions: number; max_drawdown_pct: number; max_positions: number; max_margin_proxy_money: number; data_gaps_with_exposure: number }>;
      limitations: string[];
    } | null;
  } | null;
  generated_utc: string;
  window_bars: number;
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
  ml: {
    train_setups: number;
    oos_setups: number;
    train_brier: number | null;
    candidate_brier: number | null;
    champion_brier: number | null;
    candidate_acc: number | null;
    adopted: boolean;
    status: string;
    reason: string;
    save_action: string;
    saved: boolean;
    calibration_curve: CalibrationRow[];
    ece: number | null;
    feature_importances: { name: string; importance: number }[];
  };
  oos_backtest: {
    total_trades: number;
    win_rate: number;
    profit_factor: number;
    sharpe_ratio: number;
    expectancy_r: number;
    max_drawdown_pct: number;
    net_return_pct: number;
    mc_p95_dd_pct: number;
    mc_ruin_prob: number;
    by_symbol: GroupMetricRow[];
    by_strategy: GroupMetricRow[];
  };
  warnings: string[];
  markdown_report?: string;
}

const phaseLabels: Record<string, string> = {
  loading_bars: 'Loading closed bars...',
  replaying: 'Replaying historical bars...',
  paired_replay: 'Building paired Normal / Hit & Run dataset...',
  shared_return_training: 'Training shared expected-return model...',
  portfolio_replay: 'Replaying final-holdout portfolios...',
  training_and_validation: 'Training & validating...',
  saving_results: 'Saving audit results...',
};

interface ResearchStatus {
  running: boolean;
  phase?: string | null;
  last_job?: {
    status: string;
    window_bars?: number | null;
    dry_run?: boolean;
    message?: string;
    challenger_status?: string;
  } | null;
  window_bars_default: number;
  recency_half_life_days: number;
  ml_min_oos_gain: number;
  server_offset_sec: number;
  coverage: CoverageRow[];
  ml_champion: { trained: boolean; samples: number; brier_score: number; oos_accuracy: number };
  last_audit: AuditPayload | null;
}

const fmt = (v: number | null | undefined, d = 4) =>
  v == null || !Number.isFinite(v) ? '—' : v.toFixed(d);

const fmtPct = (v: number | null | undefined, d = 1) =>
  v == null || !Number.isFinite(v) ? '—' : `${(v * 100).toFixed(d)}%`;

export const ResearchView: React.FC<Props> = ({ onToast }) => {
  const [status, setStatus] = useState<ResearchStatus | null>(null);
  const [windowBars, setWindowBars] = useState<number>(20160);
  const [dryRun, setDryRun] = useState<boolean>(false);
  const [busy, setBusy] = useState<boolean>(false);
  const [uploading, setUploading] = useState<boolean>(false);
  const [showMarkdown, setShowMarkdown] = useState<boolean>(false);
  const fileRef = useRef<HTMLInputElement | null>(null);

  const load = async () => {
    try {
      const res = (await api.getResearch()) as ResearchStatus;
      setStatus(res);
    } catch {
      // ignore transient poll errors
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
        window_bars: windowBars,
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
  const phaseLabel = phaseLabels[status?.phase ?? ''] ?? 'Training & auditing...';
  const jobResult = status?.last_job;
  const activeJob = jobResult?.status === 'running' ? jobResult : null;
  const displayedWindow = activeJob?.window_bars ?? windowBars;
  const displayedDryRun = activeJob?.dry_run ?? dryRun;
  const jobMessage = jobResult?.message ?? (jobResult?.status === 'completed'
    ? 'Training Ground audit complete'
    : null);

  return (
    <div className="space-y-3">
      {/* Header & Training Controls */}
      <div className="cockpit-card rounded-lg p-3.5 space-y-3">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="space-y-0.5">
            <div className="flex items-center gap-2">
              <FlaskConical className="w-4 h-4 text-[#06B6D4]" />
              <h2 className="text-sm font-bold">Training Ground — Backtest Pre-Training &amp; Scientist OOS Audit</h2>
            </div>
            <p className="text-xs text-[#8A9BB5]">
              Replay closed M1 bars and train with weighted Backtest, Paper, Shadow, and MT5 experiences.
              Candidates that pass OOS and Monte Carlo advance to Shadow Arena for live validation before approval.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <select
              value={displayedWindow}
              onChange={(e) => setWindowBars(Number(e.target.value))}
              disabled={running}
              className="mono text-xs font-semibold px-2.5 py-1.5 rounded-md cockpit-sub border border-[#1F2D45] cursor-pointer focus:outline-none"
              title="Maximum M1 bars per symbol used for training + purged OOS evaluation"
            >
              <option value={3000}>3,000 bars (~2d)</option>
              <option value={10080}>10,080 bars (7d)</option>
              <option value={20160}>20,160 bars (14d)</option>
              <option value={40320}>40,320 bars (28d)</option>
            </select>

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
                Active ML:{' '}
                <b className={status?.ml_champion?.trained ? 'text-[#10B981]' : 'text-[#F59E0B]'}>
                  {status?.ml_champion?.trained
                    ? `TRAINED (n=${status.ml_champion.samples}, Brier ${fmt(status.ml_champion.brier_score)})`
                    : 'UNTRAINED'}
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
                  <th className="py-1.5 px-2 w-44">
                    {Math.max(1, Math.round(displayedWindow / 1440))}-Day Window Fill
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1F2D45]/70">
                {coverage.length === 0 ? (
                  <tr>
                    <td colSpan={6} className="py-4 text-center text-[#8A9BB5] font-sans">
                      No M1 bars in local DB yet. Connect MT5 EA v2.21 (auto-backfills up to 20,160 bars/symbol) or click Import MT5 CSV.
                    </td>
                  </tr>
                ) : (
                  coverage.map((row) => {
                    const fillPct = Math.min(100, (row.bars / Math.max(displayedWindow, 1)) * 100);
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

      {/* Audit Results */}
      {!audit ? (
        <div className="cockpit-card rounded-lg p-8 text-center space-y-2">
          <FlaskConical className="w-8 h-8 text-[#06B6D4] mx-auto opacity-80" />
          <div className="text-sm font-bold">No Training Ground Audit Yet</div>
          <p className="text-xs text-[#8A9BB5] max-w-lg mx-auto">
            Click <b>Run Training &amp; OOS Audit</b> above to train the Calibrated ML Meta-Labeler on your local
            broker M1 history and inspect calibration, feature importances, OOS backtest metrics, and overfitting warnings.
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
              <p className="text-[#8A9BB5]">Research only · {audit.paired_dataset.persisted ? 'Saved dataset' : 'Dry run'} · not used by current classifier or MT5.</p>
              <p className="mono text-[10px] text-[#8A9BB5] break-all">{audit.paired_dataset.dataset_id}</p>
            </div>
          )}

          {audit.shared_return && (
            <div className="cockpit-card rounded-lg p-3.5 space-y-2 text-xs">
              <h3 className="font-bold uppercase tracking-wider">Shared Expected Return — research only</h3>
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
              <h3 className="font-bold uppercase tracking-wider">Portfolio replay — final holdout</h3>
              <p className="mono">{human(audit.shared_return.portfolio.status)} · Research only</p>
              <div className="overflow-x-auto">
                <table className="w-full text-left mono">
                  <thead className="text-[#8A9BB5]"><tr><th>Policy</th><th>Net</th><th>Max DD</th><th>Closed / Open</th><th>Margin proxy</th></tr></thead>
                  <tbody>
                    {Object.entries(audit.shared_return.portfolio.books).map(([name, b]) => (
                      <tr key={name}><td className="py-1">{human(name)}</td><td>{fmt(b.net_money, 2)}</td><td>{fmt(b.max_drawdown_pct, 2)}%</td><td>{b.closed_trades} / {b.open_positions}</td><td>{fmt(b.max_margin_proxy_money, 2)}</td></tr>
                    ))}
                  </tbody>
                </table>
              </div>
              {Object.entries(audit.shared_return.portfolio.checks).map(([name, ok]) => (
                <p key={name} className={ok ? 'text-[#6EE7B7]' : 'text-[#F59E0B]'}>{human(name)}: {ok ? 'PASS' : 'FAIL'}</p>
              ))}
              <p className="text-[#8A9BB5]">Hypothetical margin proxy, not actual MT5 margin. No execution authority.</p>
              <p className="mono text-[10px] text-[#8A9BB5] break-all">{audit.shared_return.portfolio.report_id}</p>
            </div>
          )}

          {/* ML diagnostics */}
          <div className="grid grid-cols-1 xl:grid-cols-12 gap-3">
            {/* Calibrated ML Meta-Labeler */}
            <div className="xl:col-span-12 cockpit-card rounded-lg p-3.5 space-y-3">
              <div className="flex items-center justify-between gap-2">
                <div>
                  <h3 className="text-xs font-bold uppercase tracking-wider">Calibrated ML Meta-Labeler</h3>
                  <div className="text-[11px] text-[#8A9BB5]">
                    Setups: <b className="text-white">{audit.ml.train_setups}</b> train / <b className="text-white">{audit.ml.oos_setups}</b> OOS · {audit.ml.save_action}
                  </div>
                </div>
                <span
                  className={`mono text-xs font-bold px-2 py-0.5 rounded border ${
                    audit.ml.adopted
                      ? 'bg-[#10B981]/15 text-[#10B981] border-[#10B981]/40'
                      : 'bg-[#F59E0B]/15 text-[#F59E0B] border-[#F59E0B]/40'
                  }`}
                >
                  {audit.ml.status}
                </span>
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs">
                <div className="p-2 rounded cockpit-sub">
                  <div className="text-[#8A9BB5]">OOS Brier (New)</div>
                  <div className="mono font-bold text-sm mt-0.5">{fmt(audit.ml.candidate_brier)}</div>
                </div>
                <div className="p-2 rounded cockpit-sub">
                  <div className="text-[#8A9BB5]">OOS Brier (Champ)</div>
                  <div className="mono font-bold text-sm mt-0.5 text-[#8A9BB5]">{fmt(audit.ml.champion_brier)}</div>
                </div>
                <div className="p-2 rounded cockpit-sub">
                  <div className="text-[#8A9BB5]">OOS Accuracy</div>
                  <div className="mono font-bold text-sm mt-0.5 text-[#06B6D4]">{fmtPct(audit.ml.candidate_acc)}</div>
                </div>
                <div className="p-2 rounded cockpit-sub">
                  <div className="text-[#8A9BB5]">Calibration ECE</div>
                  <div className={`mono font-bold text-sm mt-0.5 ${(audit.ml.ece ?? 1) <= 0.08 ? 'text-[#10B981]' : 'text-[#F59E0B]'}`}>
                    {fmt(audit.ml.ece)}
                  </div>
                </div>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                {/* Calibration Curve */}
                <div className="space-y-1.5">
                  <div className="text-[11px] font-bold uppercase tracking-wider text-[#8A9BB5]">OOS Calibration Curve</div>
                  <table className="w-full text-xs text-left border-collapse mono">
                    <thead>
                      <tr className="border-b border-[#1F2D45] text-[#8A9BB5] font-sans">
                        <th className="py-1">Pred P(win)</th>
                        <th className="py-1 text-right">Actual WR</th>
                        <th className="py-1 text-right">Gap</th>
                        <th className="py-1 text-right">n</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#1F2D45]/70">
                      {audit.ml.calibration_curve.length === 0 ? (
                        <tr><td colSpan={4} className="py-3 text-center text-[#8A9BB5] font-sans">No OOS bins</td></tr>
                      ) : (
                        audit.ml.calibration_curve.map((c, idx) => (
                          <tr key={idx}>
                            <td className="py-1">{(c.predicted * 100).toFixed(1)}%</td>
                            <td className="py-1 text-right">{(c.actual * 100).toFixed(1)}%</td>
                            <td className={`py-1 text-right ${Math.abs(c.gap) <= 0.06 ? 'text-[#10B981]' : 'text-[#F59E0B]'}`}>
                              {c.gap >= 0 ? '+' : ''}{(c.gap * 100).toFixed(1)}%
                            </td>
                            <td className="py-1 text-right text-[#8A9BB5]">{c.count}</td>
                          </tr>
                        ))
                      )}
                    </tbody>
                  </table>
                </div>

                {/* Top 8 Permutation Feature Importances */}
                <div className="space-y-1.5">
                  <div className="text-[11px] font-bold uppercase tracking-wider text-[#8A9BB5]">Top OOS Feature Importances</div>
                  <div className="space-y-1.5">
                    {audit.ml.feature_importances.length === 0 ? (
                      <div className="py-3 text-xs text-[#8A9BB5]">No OOS permutation estimate</div>
                    ) : (
                      audit.ml.feature_importances.slice(0, 8).map((fi) => {
                        const maxImp = Math.max(...audit.ml.feature_importances.map((x) => x.importance), 0.01);
                        const pct = Math.min(100, (fi.importance / maxImp) * 100);
                        return (
                          <div key={fi.name} className="space-y-0.5 text-xs">
                            <div className="flex justify-between mono">
                              <span className="text-[#CBD5E1] truncate pr-2">{fi.name}</span>
                              <span className="text-[#06B6D4] font-bold">{(fi.importance * 100).toFixed(1)}%</span>
                            </div>
                            <div className="h-1.5 rounded-full bg-[#070B12] overflow-hidden">
                              <div className="h-full bg-[#06B6D4]" style={{ width: `${pct}%` }} />
                            </div>
                          </div>
                        );
                      })
                    )}
                  </div>
                </div>
              </div>

              <div className="p-2 rounded cockpit-sub text-[11px] text-[#8A9BB5] mono">
                Gate: {audit.ml.reason}
              </div>
            </div>
          </div>

          {/* Unseen OOS Backtest Audit */}
          <div className="cockpit-card rounded-lg p-3.5 space-y-3">
            <div className="flex items-center justify-between flex-wrap gap-2">
              <h3 className="text-xs font-bold uppercase tracking-wider">Unseen OOS Backtest Audit (Causal M1 + Commission + 1,000× Monte Carlo)</h3>
              <span className={`mono text-xs font-bold px-2 py-0.5 rounded ${
                audit.oos_backtest.profit_factor >= 1.15
                  ? 'bg-[#10B981]/15 text-[#10B981]'
                  : audit.oos_backtest.profit_factor >= 1.0
                    ? 'bg-[#F59E0B]/15 text-[#F59E0B]'
                    : 'bg-[#EF4444]/15 text-[#EF4444]'
              }`}>
                PF {audit.oos_backtest.profit_factor.toFixed(2)} · Exp {audit.oos_backtest.expectancy_r >= 0 ? '+' : ''}{audit.oos_backtest.expectancy_r.toFixed(3)}R
              </span>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-7 gap-2 text-xs">
              <div className="p-2.5 rounded cockpit-sub">
                <div className="text-[#8A9BB5]">OOS Trades</div>
                <div className="mono font-bold text-sm mt-0.5">{audit.oos_backtest.total_trades}</div>
              </div>
              <div className="p-2.5 rounded cockpit-sub">
                <div className="text-[#8A9BB5]">Win Rate</div>
                <div className="mono font-bold text-sm mt-0.5">{fmtPct(audit.oos_backtest.win_rate)}</div>
              </div>
              <div className="p-2.5 rounded cockpit-sub">
                <div className="text-[#8A9BB5]">Profit Factor</div>
                <div className={`mono font-bold text-sm mt-0.5 ${audit.oos_backtest.profit_factor >= 1.0 ? 'text-[#10B981]' : 'text-[#EF4444]'}`}>
                  {audit.oos_backtest.profit_factor.toFixed(2)}
                </div>
              </div>
              <div className="p-2.5 rounded cockpit-sub">
                <div className="text-[#8A9BB5]">Sharpe</div>
                <div className={`mono font-bold text-sm mt-0.5 ${audit.oos_backtest.sharpe_ratio >= 0 ? 'text-[#10B981]' : 'text-[#EF4444]'}`}>
                  {audit.oos_backtest.sharpe_ratio.toFixed(2)}
                </div>
              </div>
              <div className="p-2.5 rounded cockpit-sub">
                <div className="text-[#8A9BB5]">Expectancy</div>
                <div className={`mono font-bold text-sm mt-0.5 ${audit.oos_backtest.expectancy_r >= 0 ? 'text-[#10B981]' : 'text-[#EF4444]'}`}>
                  {audit.oos_backtest.expectancy_r >= 0 ? '+' : ''}{audit.oos_backtest.expectancy_r.toFixed(3)}R
                </div>
              </div>
              <div className="p-2.5 rounded cockpit-sub">
                <div className="text-[#8A9BB5]">Max DD</div>
                <div className="mono font-bold text-sm mt-0.5 text-[#F59E0B]">{audit.oos_backtest.max_drawdown_pct.toFixed(2)}%</div>
              </div>
              <div className="p-2.5 rounded cockpit-sub">
                <div className="text-[#8A9BB5]">MC P95 DD</div>
                <div className="mono font-bold text-sm mt-0.5 text-[#EF4444]">{audit.oos_backtest.mc_p95_dd_pct.toFixed(2)}%</div>
              </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
              {/* Per Symbol */}
              <div className="p-2.5 rounded cockpit-sub space-y-2">
                <div className="text-[11px] font-bold uppercase tracking-wider text-[#8A9BB5]">OOS Breakdown by Symbol</div>
                <div className="overflow-x-auto">
                  <table className="w-full text-xs text-left border-collapse mono">
                    <thead>
                      <tr className="border-b border-[#1F2D45] text-[#8A9BB5] font-sans">
                        <th className="py-1">Symbol</th>
                        <th className="py-1 text-right">Trades</th>
                        <th className="py-1 text-right">Win %</th>
                        <th className="py-1 text-right">PF</th>
                        <th className="py-1 text-right">Exp (R)</th>
                        <th className="py-1 text-right">Max DD</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#1F2D45]/70">
                      {audit.oos_backtest.by_symbol.map((row) => (
                        <tr key={row.group}>
                          <td className="py-1.5 font-bold text-white">{row.group}</td>
                          <td className="py-1.5 text-right">{row.total_trades}</td>
                          <td className="py-1.5 text-right">{fmtPct(row.win_rate)}</td>
                          <td className={`py-1.5 text-right font-bold ${row.profit_factor == null ? 'text-[#8A9BB5]' : row.profit_factor >= 1.0 ? 'text-[#10B981]' : 'text-[#EF4444]'}`}>
                            {fmt(row.profit_factor, 2)}
                          </td>
                          <td className={`py-1.5 text-right ${row.expectancy_r == null ? 'text-[#8A9BB5]' : row.expectancy_r >= 0 ? 'text-[#10B981]' : 'text-[#EF4444]'}`}>
                            {row.expectancy_r == null ? '—' : `${row.expectancy_r >= 0 ? '+' : ''}${row.expectancy_r.toFixed(3)}`}
                          </td>
                          <td className="py-1.5 text-right text-[#8A9BB5]">{row.max_drawdown_pct == null ? '—' : `${row.max_drawdown_pct.toFixed(2)}%`}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              {/* Per Strategy */}
              <div className="p-2.5 rounded cockpit-sub space-y-2">
                <div className="text-[11px] font-bold uppercase tracking-wider text-[#8A9BB5]">OOS Breakdown by Strategy</div>
                <div className="overflow-x-auto">
                  <table className="w-full text-xs text-left border-collapse mono">
                    <thead>
                      <tr className="border-b border-[#1F2D45] text-[#8A9BB5] font-sans">
                        <th className="py-1">Strategy</th>
                        <th className="py-1 text-right">Trades</th>
                        <th className="py-1 text-right">Win %</th>
                        <th className="py-1 text-right">PF</th>
                        <th className="py-1 text-right">Exp (R)</th>
                        <th className="py-1 text-right">Max DD</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#1F2D45]/70">
                      {audit.oos_backtest.by_strategy.length === 0 ? (
                        <tr><td colSpan={6} className="py-3 text-center text-[#8A9BB5] font-sans">No OOS trades triggered</td></tr>
                      ) : (
                        audit.oos_backtest.by_strategy.map((row) => (
                          <tr key={row.group}>
                            <td className="py-1.5 font-sans font-semibold text-white">{human(row.group)}</td>
                            <td className="py-1.5 text-right">{row.total_trades}</td>
                            <td className="py-1.5 text-right">{fmtPct(row.win_rate)}</td>
                            <td className={`py-1.5 text-right font-bold ${row.profit_factor == null ? 'text-[#8A9BB5]' : row.profit_factor >= 1.0 ? 'text-[#10B981]' : 'text-[#EF4444]'}`}>
                              {fmt(row.profit_factor, 2)}
                            </td>
                            <td className={`py-1.5 text-right ${row.expectancy_r == null ? 'text-[#8A9BB5]' : row.expectancy_r >= 0 ? 'text-[#10B981]' : 'text-[#EF4444]'}`}>
                              {row.expectancy_r == null ? '—' : `${row.expectancy_r >= 0 ? '+' : ''}${row.expectancy_r.toFixed(3)}`}
                            </td>
                            <td className="py-1.5 text-right text-[#8A9BB5]">{row.max_drawdown_pct == null ? '—' : `${row.max_drawdown_pct.toFixed(2)}%`}</td>
                          </tr>
                        ))
                      )}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          </div>

          {/* Collapsible Raw Markdown Report */}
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
    </div>
  );
};
