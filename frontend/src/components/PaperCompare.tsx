import React, { useEffect, useState } from 'react';
import { Brain, RotateCcw, Scale } from 'lucide-react';
import { api } from '../api/client';
import { human } from '../labels';

// Normal vs Hit & Run on the same setups, plus the real MT5 account, and what the
// exit-style learner has concluded so far per pair/regime.

interface Row {
  book: string;
  label: string;
  equity: number;
  open_positions: number;
  trades: number;
  win_rate: number;
  profit_factor: number | null;
  net_pnl: number;
  avg_win: number;
  avg_loss: number;
  avg_r: number;
  max_dd_pct: number;
  losers_after_half_r: number;
  breakeven_win_rate: number | null;
}

interface Group {
  key: string;
  normal_n: number;
  normal_avg_r: number;
  normal_wr: number;
  hitrun_n: number;
  hitrun_avg_r: number;
  hitrun_wr: number;
  pick: 'normal' | 'hitrun' | null;
  need: number;
}

interface Compare {
  rows: Row[];
  challengers?: Row[];
  note: string;
  shared_ml?: { trained: boolean; model_version?: string | null; availability_reason?: string; train_pairs?: number };
  learning: { adaptive: boolean; min_samples: number; groups: Group[] };
}

const COLOR: Record<string, string> = {
  normal: '#F59E0B',
  hitrun: '#EC4899',
  raw: '#14B8A6',
  raw_hitrun: '#38BDF8',
  shadow: '#8B5CF6',
  shadow_raw: '#A3E635',
  mt5: '#3B82F6',
  shared_ml: '#06B6D4',
};
const groupLabel = (k: string) => k.split(' · ').map((part) => human(part)).join(' · ');
const money = (v: number) => `${v >= 0 ? '+' : '-'}$${Math.abs(v).toFixed(2)}`;
const signed = (v: number, d = 2) => `${v >= 0 ? '+' : ''}${v.toFixed(d)}`;

export const PaperCompare: React.FC = () => {
  const [data, setData] = useState<Compare | null>(null);
  const [err, setErr] = useState('');
  const [busy, setBusy] = useState(false);
  const [resetNote, setResetNote] = useState('');

  const load = async () => {
    try {
      setData(await api.getPaperCompare());
      setErr('');
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    }
  };

  useEffect(() => {
    load();
    const id = window.setInterval(load, 15000);
    return () => window.clearInterval(id);
  }, []);

  const resetPaperBooks = async () => {
    const ok = window.confirm(
      'Reset all Paper & Shadow books to $10,000, clear old virtual paper trades, and reset comparison and filter statistics?\n\nReal MT5 trades and M1 market bars will be kept.',
    );
    if (!ok) return;
    setBusy(true);
    setResetNote('');
    try {
      const res = await api.resetPaper(true);
      await load();
      setResetNote(`Cleared ${res.cleared_trades} old paper trades · reset to $${res.start_equity}`);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const paper = data?.rows.filter((r) => r.book === 'normal' || r.book === 'hitrun') ?? [];
  const best =
    paper.length === 2 && paper.every((r) => r.trades > 0) ? (paper[0].net_pnl >= paper[1].net_pnl ? paper[0].book : paper[1].book) : null;
  const groups = (data?.learning.groups ?? []).filter((g) => g.normal_n + g.hitrun_n > 0);

  return (
    <div className="cockpit-card rounded-lg">
      <div className="px-3 py-2 border-b border-[#1F2D45] flex flex-wrap items-center justify-between gap-2 text-xs">
        <span className="font-bold uppercase tracking-wider flex items-center gap-1.5">
          <Scale className="w-3.5 h-3.5 text-[#06B6D4]" /> Paper portfolios and exit styles
        </span>
        <div className="flex items-center gap-2.5">
          <button
            disabled={busy}
            onClick={resetPaperBooks}
            title="Start a clean forward test: wipes old paper/shadow trades and resets paper equity to $10,000 while keeping real MT5 trades and M1 bars"
            className="px-2 py-0.5 rounded border border-[#F59E0B]/40 text-[#F59E0B] bg-[#F59E0B]/10 hover:bg-[#F59E0B]/20 font-bold flex items-center gap-1 cursor-pointer disabled:opacity-50"
          >
            <RotateCcw className="w-3 h-3" /> Reset Paper Books
          </button>
        </div>
      </div>
      {resetNote ? <div className="px-3 py-1.5 text-xs text-[#10B981] bg-[#10B981]/10 border-b border-[#1F2D45] mono">{resetNote}</div> : null}
      {err ? <div className="px-3 py-2 text-xs text-[#EF4444]">Could not load: {err}</div> : null}
      <div className="overflow-x-auto p-2">
        <table className="w-full text-xs text-left border-collapse">
          <thead>
            <tr className="border-b border-[#1F2D45] text-[#8A9BB5]">
              <th className="py-1.5 px-2">Book</th>
              <th className="py-1.5 px-2 text-right">Equity</th>
              <th className="py-1.5 px-2 text-right">Trade</th>
              <th className="py-1.5 px-2 text-right">Win rate</th>
              <th className="py-1.5 px-2 text-right" title="Win rate needed to break even with these average win and loss sizes">
                Break-even WR
              </th>
              <th className="py-1.5 px-2 text-right">PF</th>
              <th className="py-1.5 px-2 text-right">Net</th>
              <th className="py-1.5 px-2 text-right">Avg win / loss</th>
              <th className="py-1.5 px-2 text-right">Avg R</th>
              <th className="py-1.5 px-2 text-right">Max DD</th>
              <th className="py-1.5 px-2 text-right" title="Losing trades that were at least +0.5R in profit first">
                Profit → loss
              </th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[#1F2D45] mono">
            {[
              { title: 'Paper · Filtered', items: (data?.rows ?? []).filter((r) => r.book === 'normal' || r.book === 'hitrun') },
              { title: 'Paper · Raw quant baseline', items: (data?.rows ?? []).filter((r) => r.book === 'raw' || r.book === 'raw_hitrun') },
              { title: 'Paper · Shared ML selection', items: (data?.rows ?? []).filter((r) => r.book === 'shared_ml') },
              { title: 'Evolution · Challenger Arena', items: data?.challengers ?? [] },
              { title: 'Broker Account', items: (data?.rows ?? []).filter((r) => r.book === 'mt5') },
            ]
              .filter((g) => g.items.length > 0)
              .map((group) => (
                <React.Fragment key={group.title}>
                  <tr className="bg-[#0A101B]/80">
                    <td colSpan={11} className="py-1 px-2 font-sans text-[10px] font-bold uppercase tracking-wider text-[#64748B]">
                      {group.title}
                    </td>
                  </tr>
                  {group.items.map((r) => (
                    <tr key={r.book} className={r.book === 'mt5' ? 'text-[#8A9BB5]' : ''}>
                      <td className="py-1.5 px-2 font-sans font-bold whitespace-nowrap" style={{ color: COLOR[r.book] }}>
                        {r.label}
                        {best === r.book ? <span className="ml-1.5 px-1 rounded bg-[#10B981]/15 text-[#10B981] text-[10px]">leading</span> : null}
                        {r.open_positions ? <span className="ml-1.5 text-[#8A9BB5] font-normal">({r.open_positions} open)</span> : null}
                      </td>
                      <td className="py-1.5 px-2 text-right">${r.equity.toFixed(0)}</td>
                      <td className="py-1.5 px-2 text-right">{r.trades}</td>
                      <td className="py-1.5 px-2 text-right">{r.trades ? `${r.win_rate.toFixed(1)}%` : '—'}</td>
                      <td
                        className={`py-1.5 px-2 text-right ${
                          r.breakeven_win_rate == null ? '' : r.win_rate >= r.breakeven_win_rate ? 'text-[#10B981]' : 'text-[#EF4444]'
                        }`}
                      >
                        {r.breakeven_win_rate == null ? '—' : `${r.breakeven_win_rate.toFixed(1)}%`}
                      </td>
                      <td className="py-1.5 px-2 text-right">{r.profit_factor == null ? '—' : r.profit_factor.toFixed(2)}</td>
                      <td className={`py-1.5 px-2 text-right font-bold ${r.net_pnl >= 0 ? 'text-[#10B981]' : 'text-[#EF4444]'}`}>{money(r.net_pnl)}</td>
                      <td className="py-1.5 px-2 text-right">{r.trades ? `${money(r.avg_win)} / ${money(r.avg_loss)}` : '—'}</td>
                      <td className="py-1.5 px-2 text-right">{r.trades ? signed(r.avg_r) : '—'}</td>
                      <td className="py-1.5 px-2 text-right">{r.max_dd_pct.toFixed(2)}%</td>
                      <td className="py-1.5 px-2 text-right">{r.losers_after_half_r}</td>
                    </tr>
                  ))}
                </React.Fragment>
              ))}
            {!data && !err ? (
              <tr>
                <td colSpan={11} className="py-4 text-center text-[#8A9BB5] font-sans">
                  Loading...
                </td>
              </tr>
            ) : null}
          </tbody>
        </table>
      </div>

      <div className="px-3 py-2 border-t border-[#1F2D45] text-xs space-y-2">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="font-bold flex items-center gap-1.5">
            <Brain className="w-3.5 h-3.5 text-[#8B5CF6]" /> Exit style outcomes per market &amp; regime
          </span>
        </div>
        <p className="text-[#8A9BB5]">
          Fixed Hit &amp; Run keeps its fixed bracket. Shared ML has its own paper portfolio and selects Normal, Fixed Hit &amp; Run, or No Trade only when a valid research model is available. Neither paper book sends MT5 orders.
        </p>
        <p className="mono text-[#8A9BB5]">
          {data?.shared_ml?.trained
            ? `Shared ML model ${data.shared_ml.model_version || 'available'} · ${data.shared_ml.train_pairs ?? 0} training pairs`
            : `Shared ML paper book idle · ${data?.shared_ml?.availability_reason ? human(data.shared_ml.availability_reason) : 'No approved model'}`}
        </p>
        {groups.length ? (
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="border-b border-[#1F2D45] text-[#8A9BB5]">
                  <th className="py-1 px-2">Market · regime</th>
                  <th className="py-1 px-2 text-right">Normal (n · avg R · WR)</th>
                  <th className="py-1 px-2 text-right">Hit &amp; Run (n · avg R · WR)</th>
                  <th className="py-1 px-2 text-right">Historical comparison</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1F2D45] mono">
                {groups.map((g) => (
                  <tr key={g.key}>
                    <td className="py-1 px-2 font-bold">{groupLabel(g.key)}</td>
                    <td className="py-1 px-2 text-right">
                      {g.normal_n} · {signed(g.normal_avg_r)} · {g.normal_wr.toFixed(0)}%
                    </td>
                    <td className="py-1 px-2 text-right">
                      {g.hitrun_n} · {signed(g.hitrun_avg_r)} · {g.hitrun_wr.toFixed(0)}%
                    </td>
                    <td className="py-1 px-2 text-right font-bold" style={{ color: g.pick ? COLOR[g.pick] : '#8A9BB5' }}>
                      {g.pick === 'hitrun' ? 'Hit & Run' : g.pick === 'normal' ? 'Normal' : `needs ${g.need} more`}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <p className="text-[#8A9BB5]">No closed paper trades yet.</p>
        )}
      </div>

    </div>
  );
};
