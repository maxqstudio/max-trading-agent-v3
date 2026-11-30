import { useEffect, useState } from 'react';
import { api } from '../api/client';
import type { HumanSupervision } from '../types/human';
import { human } from '../labels';

const inputClass = 'min-h-11 px-2 bg-[#070B12] border border-[#61748F] rounded w-full focus-visible:outline-2 focus-visible:outline-[#38BDF8] focus-visible:outline-offset-2';
const empty = {symbol: '', strategy: '', style: '', regime: '', from: '', to: ''};
const number = (value: number | null | undefined, digits = 2) => value == null ? 'Unavailable' : value.toFixed(digits);
const time = (value?: number | null) => value ? new Date(value).toLocaleString() : 'Unavailable';

export function HumanSupervisionView({defaultSymbol}: {defaultSymbol?: string}) {
  const [draft, setDraft] = useState({...empty, symbol: defaultSymbol || ''});
  const [filters, setFilters] = useState(draft);
  const [data, setData] = useState<HumanSupervision | null>(null);
  const [error, setError] = useState('');
  useEffect(() => {setDraft(old => ({...old, symbol: defaultSymbol || ''})); setFilters(old => ({...old, symbol: defaultSymbol || ''}));}, [defaultSymbol]);
  useEffect(() => {
    let alive = true;
    setData(null);
    const query = new URLSearchParams();
    for (const key of ['symbol', 'strategy', 'style', 'regime'] as const) if (filters[key]) query.set(key, filters[key]);
    if (filters.from) query.set('start_utc', String(Math.floor(new Date(`${filters.from}T00:00:00`).getTime()/1000)));
    if (filters.to) query.set('end_utc', String(Math.floor(new Date(`${filters.to}T23:59:59`).getTime()/1000)));
    const load = async () => {try {const result = await api.getHumanSupervision(query.toString()); if (alive) {setData(result); setError('');}} catch (cause) {if (alive) setError(String(cause));}};
    void load(); const timer = window.setInterval(load, 10000);
    return () => {alive = false; window.clearInterval(timer);};
  }, [filters]);
  const metrics = data ? [
    ['Manual closes', data.manual_closes], ['Completed comparisons', data.completed_comparisons], ['Pending counterfactuals', data.pending_counterfactuals], ['Censored outcomes', data.censored_counterfactuals],
    ['Human better', data.human_better], ['Robot better', data.robot_better], ['Equivalent', data.equivalent], ['Average advantage R', number(data.average_human_advantage_r, 4)],
    ['Manual net P&L: all', number(data.manual_net_money)], ['Manual net P&L: compared', number(data.compared_manual_net_money)], ['Original policy net P&L: compared', number(data.original_policy_net_money)],
    ['Eligible original-policy outcomes', data.eligible_original_policy_experiences], ['Original-policy outcomes consumed', data.original_policy_experiences_consumed], ['Eligible manual exit targets', data.eligible_exit_training_experiences], ['Manual exit targets consumed', data.exit_experiences_consumed],
  ] : [];
  return <section aria-label="Human supervision diagnostics" className="audited-data-view cockpit-card rounded-lg p-3.5 space-y-3 text-xs">
    <h3 className="text-sm font-bold">Human supervision: Owner versus original policy</h3>
    <p className="text-[#8A9BB5]">Net R advantage = manual exit minus observed original-policy counterfactual. Original-policy outcomes are virtual and use an independent ledger.</p>
    <form className="grid grid-cols-2 md:grid-cols-3 xl:grid-cols-7 gap-2" onSubmit={event => {event.preventDefault(); setFilters({...draft});}}>
      {(['symbol', 'strategy', 'regime'] as const).map(key => <label key={key}>{human(key)}<input className={inputClass} value={draft[key]} onChange={event => setDraft(old => ({...old, [key]: event.target.value}))} placeholder="All" /></label>)}
      <label>Exit style<select className={inputClass} value={draft.style} onChange={event => setDraft(old => ({...old, style: event.target.value}))}><option value="">All</option><option value="normal">Normal</option><option value="hitrun">Fixed Hit & Run</option></select></label>
      <label>From date<input type="date" className={inputClass} value={draft.from} onChange={event => setDraft(old => ({...old, from: event.target.value}))} /></label>
      <label>To date<input type="date" className={inputClass} min={draft.from || undefined} value={draft.to} onChange={event => setDraft(old => ({...old, to: event.target.value}))} /></label>
      <button className={`${inputClass} self-end hover:bg-[#1F2D45]`} type="submit">Apply filters</button>
    </form>
    {error && <p role="alert" className="text-[#F59E0B]">Could not refresh human evidence: {error}</p>}
    {!data ? <p role="status">Loading human experiences…</p> : <>
      <p role="status" className="font-semibold">{data.status === 'INSUFFICIENT_EVIDENCE' ? 'INSUFFICIENT_EVIDENCE: no completed comparison in this selection' : `${data.completed_comparisons} completed comparisons`}</p>
      <dl className="grid sm:grid-cols-2 lg:grid-cols-3 gap-x-5 gap-y-2">{metrics.map(([label, value]) => <div key={label} className="flex justify-between gap-3 border-b border-[#1F2D45] py-1"><dt className="text-[#8A9BB5]">{label}</dt><dd className="mono">{value}</dd></div>)}</dl>
      <p>Training: {human(data.training.status)}{data.training.phase ? ` · ${human(data.training.phase)}` : ''} · Last successful fit {time(data.training.last_successful_training_ms)} · Next scheduled {time(data.training.next_scheduled_training_ms)}</p>
      <p>Last human-outcome fit {time(data.last_human_model_training_ms)} · Last consumed human close {time(data.last_human_dataset_watermark ? data.last_human_dataset_watermark*1000 : null)}</p>
      <p className="text-[#8A9BB5]">Manual exit target gate: {human(data.exit_training_gate)}. {Object.entries(data.rejected_exit_training).map(([key, value]) => `${human(key)}: ${value}`).join(' · ')}</p>
      <div className="overflow-x-auto"><table className="w-full text-left"><caption className="text-left py-2">Intervention records: {data.records.length}</caption><thead><tr>{['Time / Market', 'Strategy / Book', 'State', 'Manual net R', 'Original net R', 'Advantage R', 'Trace'].map(label => <th key={label} className="p-2 border-b border-[#61748F]">{label}</th>)}</tr></thead><tbody>{data.records.map(row => <tr key={row.intervention_id}>
        <td className="p-2 whitespace-nowrap">{time(row.snapshot.decision_time_utc*1000)}<br />{row.snapshot.symbol}</td><td className="p-2">{human(row.snapshot.strategy)}<br />{human(row.snapshot.book)} · {human(row.snapshot.style)}</td><td className="p-2">{human(row.status)}<br />{human(row.outcome?.comparison || row.outcome?.reason || 'Pending comparison')}</td>
        <td className="p-2 mono">{number(row.manual.net_r, 4)}</td><td className="p-2 mono">{number(row.outcome?.net_r, 4)}</td><td className="p-2 mono">{number(row.outcome?.human_advantage_r, 4)}</td>
        <td className="p-2"><details><summary className="min-h-11 cursor-pointer">Inspect snapshot</summary><pre className="max-w-sm max-h-72 overflow-auto whitespace-pre-wrap break-all">{JSON.stringify({snapshot: row.snapshot, manual: row.manual, original_policy: row.outcome, training: data.training_consumption.filter(item => item.intervention_id === row.intervention_id)}, null, 2)}</pre></details></td>
      </tr>)}</tbody></table></div>
    </>}
  </section>;
}
