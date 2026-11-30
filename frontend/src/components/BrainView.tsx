import { HumanSupervisionView } from './HumanSupervisionView';
import React, { useEffect, useState } from 'react';
import { api } from '../api/client';
import { human } from '../labels';

interface ExpectedScore {
  expected_r: number;
  expected_money: number;
}

interface FunnelRow {
  stage: string;
  reason: string;
  strategy: string;
  session: string;
  regime: string;
  book?: string;
  count: number;
}

interface BrainPayload {
  shared_model?: {
    trained: boolean;
    model_version?: string | null;
    dataset_id?: string | null;
    feature_schema?: string | null;
    train_pairs: number;
    availability_reason?: string;
    registry_error?: string | null;
  };
  shared_preview?: {
    action: string;
    reason: string;
    scores?: Record<string, ExpectedScore>;
    strategy_id?: string;
    side?: string;
    model_version?: string;
    model_dataset_id?: string;
  };
  market_state?: {
    regime?: string;
    quant_setup?: { strategy: string; side: string; confidence: number; reason: string } | null;
    risk_decision?: string;
    risk_detail?: string;
    filter_decision?: string;
    filter_detail?: string;
    rejection_reason?: string | null;
    market_shield?: string;
  };
  decision_funnel?: FunnelRow[];
  training_status?: {
    status?: string;
    phase?: string;
    running?: boolean;
    last_error?: string | null;
    last_successful_training_ms?: number | null;
    next_scheduled_training_ms?: number | null;
  };
}

const number = (value: number | undefined, digits = 3) =>
  value != null && Number.isFinite(value) ? value.toFixed(digits) : 'Unavailable';

const timestamp = (value?: number | null) =>
  value ? new Date(value).toLocaleString() : 'Unavailable';

export const BrainView: React.FC<{ symbols: string[] }> = ({ symbols }) => {
  const [sym, setSym] = useState(symbols[0] || 'XAUUSD');
  const [data, setData] = useState<BrainPayload | null>(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let alive = true;
    setLoading(true);
    setData(null);
    const load = async () => {
      try {
        const res = (await api.getBrain(sym)) as BrainPayload;
        if (alive) {
          setData(res);
          setError('');
        }
      } catch (e) {
        if (alive) setError(e instanceof Error ? e.message : String(e));
      } finally {
        if (alive) setLoading(false);
      }
    };
    load();
    const timer = window.setInterval(load, 4000);
    return () => {
      alive = false;
      window.clearInterval(timer);
    };
  }, [sym]);

  const preview = data?.shared_preview;
  const state = data?.market_state;
  const model = data?.shared_model;
  const scores = preview?.scores ?? {};
  const funnel = [...(data?.decision_funnel ?? [])]
    .sort((a, b) => b.count - a.count)
    .slice(0, 12);

  return (
    <div className="space-y-3 audited-data-view">
      <div className="cockpit-card rounded-lg px-4 py-3 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-sm font-bold">AI Brain: decision trace</h2>
          <p className="text-xs text-[#8A9BB5]">Live market scan and Shared ML paper decision</p>
        </div>
        <label className="flex items-center gap-2 text-xs font-semibold">
          <span>Market</span>
          <select
            value={sym}
            onChange={(event) => setSym(event.target.value)}
            className="px-2.5 py-1.5 rounded-md cockpit-sub mono text-xs font-bold cursor-pointer"
          >
            {symbols.map((symbol) => <option key={symbol} value={symbol}>{symbol}</option>)}
          </select>
        </label>
      </div>

      {error ? <p role="alert" className="cockpit-card rounded-lg px-3 py-2 text-xs text-[#F59E0B]">Could not load this market trace: {error}</p> : null}
      {loading ? <p role="status">Loading market trace for {sym}...</p> : null}

      <div className="cockpit-card rounded-lg p-3.5 space-y-3 text-xs">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h3 className="font-bold uppercase tracking-wider">Shared ML decision</h3>
            <p className="mono mt-1">{human(preview?.action || 'Awaiting data')} · {human(preview?.reason || 'NO_FRESH_DECISION')}</p>
          </div>
          <div className="text-right">
            <p className="text-[#8A9BB5]">Model availability</p>
            <p className="mono font-semibold">{model?.trained ? 'Available' : human(model?.availability_reason || 'NO_APPROVED_SHARED_MODEL')}</p>
          </div>
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
          {(['normal', 'hitrun'] as const).map((style) => {
            const score = scores[style];
            return (
              <div key={style} className="cockpit-sub rounded p-2 space-y-1">
                <b>{style === 'normal' ? 'Normal' : 'Fixed Hit & Run'}</b>
                <p className="mono">Expected net R: {number(score?.expected_r, 4)}R</p>
                <p className="mono">Expected net money: {number(score?.expected_money, 2)}</p>
              </div>
            );
          })}
        </div>
        <p className="text-[#8A9BB5]">
          Model version: <span className="mono">{preview?.model_version || model?.model_version || 'Unavailable'}</span>
          {preview?.strategy_id ? ` · ${human(preview.strategy_id)} ${human(preview.side)}` : ''}
        </p>
        <p className="text-[#8A9BB5]">Training dataset: <span className="mono break-all">{preview?.model_dataset_id || model?.dataset_id || 'Unavailable'}</span></p>
        <p className="text-[#8A9BB5]">Expected money uses the research reference equity. This paper book has no MT5 order authority.</p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
        <div className="cockpit-card rounded-lg p-3.5 space-y-2 text-xs">
          <h3 className="font-bold uppercase tracking-wider">Market and Quant state</h3>
          <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1.5">
            <dt className="text-[#8A9BB5]">Regime</dt><dd>{human(state?.regime || 'Awaiting data')}</dd>
            <dt className="text-[#8A9BB5]">Quant setup</dt>
            <dd>{state?.quant_setup ? `${human(state.quant_setup.strategy)} · ${human(state.quant_setup.side)} · ${number(state.quant_setup.confidence, 2)}` : 'No setup recorded'}</dd>
            <dt className="text-[#8A9BB5]">Risk</dt><dd>{human(state?.risk_decision || 'NOT_EVALUATED')}</dd>
            <dt className="text-[#8A9BB5]">Risk detail</dt><dd>{state?.risk_detail ? human(state.risk_detail) : 'Unavailable'}</dd>
            <dt className="text-[#8A9BB5]">Filters</dt><dd>{human(state?.filter_decision || 'NOT_EVALUATED')}</dd>
            <dt className="text-[#8A9BB5]">Filter detail</dt><dd>{state?.filter_detail ? human(state.filter_detail) : 'Unavailable'}</dd>
            <dt className="text-[#8A9BB5]">Rejection reason</dt><dd>{human(state?.rejection_reason || state?.market_shield || 'NONE')}</dd>
          </dl>
        </div>

        <div className="cockpit-card rounded-lg p-3.5 space-y-2 text-xs">
          <h3 className="font-bold uppercase tracking-wider">Model and training</h3>
          <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1.5">
            <dt className="text-[#8A9BB5]">Model status</dt><dd>{model?.trained ? 'Research preview available' : human(model?.availability_reason || 'NO_APPROVED_SHARED_MODEL')}</dd>
            <dt className="text-[#8A9BB5]">Model version</dt><dd className="mono break-all">{model?.model_version || 'Unavailable'}</dd>
            <dt className="text-[#8A9BB5]">Feature schema</dt><dd className="mono break-all">{model?.feature_schema || 'Unavailable'}</dd>
            <dt className="text-[#8A9BB5]">Training status</dt><dd>{human(data?.training_status?.status || 'IDLE')}</dd>
            <dt className="text-[#8A9BB5]">Current phase</dt><dd>{human(data?.training_status?.phase || 'IDLE')}</dd>
            <dt className="text-[#8A9BB5]">Last successful training</dt><dd>{timestamp(data?.training_status?.last_successful_training_ms)}</dd>
            <dt className="text-[#8A9BB5]">Next scheduled run</dt><dd>{timestamp(data?.training_status?.next_scheduled_training_ms)}</dd>
          </dl>
          {data?.training_status?.last_error ? <p className="text-[#F59E0B]">Last training error: {human(data.training_status.last_error)}</p> : null}
          {model?.registry_error ? <p className="text-[#F59E0B]">Registry: {human(model.registry_error)}</p> : null}
        </div>
      </div>

      <div className="cockpit-card rounded-lg p-3.5 space-y-2 text-xs">
        <h3 className="font-bold uppercase tracking-wider">Recent rejection funnel for {sym}</h3>
        {funnel.length ? (
          <div className="overflow-x-auto">
            <table className="w-full text-left mono">
              <thead className="text-[#8A9BB5]"><tr><th className="py-1">Stage / reason</th><th>Strategy</th><th>Session</th><th>Regime</th><th>Paper book</th><th className="text-right">Count</th></tr></thead>
              <tbody className="divide-y divide-[#1F2D45]">
                {funnel.map((row, index) => (
                  <tr key={`${row.stage}-${row.reason}-${row.strategy}-${row.session}-${index}`}>
                    <td className="py-1.5 pr-2">{human(row.stage)} · {human(row.reason)}</td>
                    <td className="pr-2">{human(row.strategy || 'ALL')}</td>
                    <td className="pr-2">{human(row.session || 'ALL')}</td>
                    <td className="pr-2">{human(row.regime || 'ALL')}</td>
                    <td className="pr-2">{human(row.book || 'ALL')}</td>
                    <td className="text-right">{row.count.toLocaleString()}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : <p className="text-[#8A9BB5]">No closed-bar scan diagnostics have been recorded for this market.</p>}
      </div>
      <HumanSupervisionView defaultSymbol={sym} />
    </div>
  );
};
