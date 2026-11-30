import React, { useEffect, useState } from 'react';
import { api } from '../api/client';
import { human } from '../labels';

export const BrainView: React.FC<{ symbols: string[] }> = ({ symbols }) => {
  const [sym, setSym] = useState(symbols[0] || 'XAUUSD');
  const [data, setData] = useState<any>(null);

  useEffect(() => {
    let alive = true;
    const load = async () => {
      try {
        const res = await api.getBrain(sym);
        if (alive) setData(res);
      } catch {
        // ignore
      }
    };
    load();
    const t = window.setInterval(load, 4000);
    return () => {
      alive = false;
      window.clearInterval(t);
    };
  }, [sym]);

  return (
    <div className="space-y-3">
      <div className="cockpit-card rounded-lg px-4 py-3 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-sm font-bold">Brain Inspector (ML)</h2>
          <p className="text-xs text-[#8A9BB5]">Shared expected-return preview</p>
        </div>
        <select
          value={sym}
          onChange={(e) => setSym(e.target.value)}
          className="px-2.5 py-1.5 rounded-md cockpit-sub mono text-xs font-bold cursor-pointer"
        >
          {symbols.map((s) => (
            <option key={s} value={s}>{s}</option>
          ))}
        </select>
      </div>

      <div className="cockpit-card rounded-lg p-3.5 space-y-2 text-xs">
        <h3 className="font-bold uppercase tracking-wider">Deterministic orchestrator — research preview</h3>
        <p className="mono">Decision: <b>{data?.shared_preview ? human(data.shared_preview.action) : '—'}</b> · {data?.shared_preview ? human(data.shared_preview.reason) : 'Awaiting data'}</p>
        <div className="grid grid-cols-2 gap-2">
          {['normal', 'hitrun'].map(style => {
            const score = data?.shared_preview?.scores?.[style];
            return <div key={style} className="cockpit-sub rounded p-2 space-y-1">
              <b>{style === 'normal' ? 'Normal' : 'Fixed Hit & Run'}</b>
              <p className="mono">Expected R: {score ? score.expected_r.toFixed(4) : '—'}</p>
              <p className="mono">Expected money: {score ? score.expected_money.toFixed(4) : '—'}</p>
            </div>;
          })}
        </div>
        <p className="text-[#8A9BB5]">Reference-equity estimates, not execution instructions. Automatic entries are disabled until portfolio validation.</p>
      </div>
      <div className="cockpit-card rounded-lg p-3.5 space-y-2 text-xs">
        <h3 className="font-bold uppercase tracking-wider">Shared model registry</h3>
        <p className="mono">{data?.shared_model?.trained ? 'Approved research preview' : 'No available model'} · {data?.shared_model?.version || '—'}</p>
        <p className="mono">Training pairs: {data?.shared_model?.trained ? data.shared_model.train_pairs : '—'}</p>
        {data?.shared_model?.registry_error && <p>{human(data.shared_model.registry_error)}</p>}
      </div>
    </div>
  );
};
