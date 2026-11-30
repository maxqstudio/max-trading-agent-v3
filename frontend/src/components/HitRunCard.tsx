import React, { useState } from 'react';
import { Check } from 'lucide-react';
import { api } from '../api/client';

// Fixed brackets are specified in gross account currency at minimum broker lot.
export interface HitRunSettings {
  fixed_sl_money: number;
  fixed_tp_money: number;
}

const inputCls = 'w-full px-2 py-1 rounded cockpit-sub mono text-xs';

const Field: React.FC<{ label: string; hint?: string; value: number; step: number; min?: number; disabled?: boolean; onChange: (v: number) => void }> = ({
  label,
  hint,
  value,
  step,
  min = 0,
  disabled,
  onChange,
}) => (
  <label className="space-y-1 block">
    <span className="text-[#8A9BB5]">{label}</span>
    <input type="number" step={step} min={min} disabled={disabled} value={value} onChange={(e) => onChange(Number(e.target.value))} className={inputCls} />
    {hint ? <span className="text-[10px] text-[#8A9BB5] block">{hint}</span> : null}
  </label>
);

export const HitRunCard: React.FC<{ settings: HitRunSettings; onSaved: (s: HitRunSettings) => void; onToast: (m: string) => void }> = ({
  settings,
  onSaved,
  onToast,
}) => {
  const [s, setS] = useState<HitRunSettings>(settings);
  const [busy, setBusy] = useState(false);
  const set = (patch: Partial<HitRunSettings>) => setS({ ...s, ...patch });
  const save = async () => {
    setBusy(true);
    try {
      const r = await api.saveExits({
        hit_fixed_sl_money: s.fixed_sl_money,
        hit_fixed_tp_money: s.fixed_tp_money,
      });
      onSaved(r.hit_run);
      setS(r.hit_run);
      onToast('Hit & Run settings saved');
    } catch (e) {
      onToast(`Could not save Hit & Run: ${(e as Error).message}`);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="cockpit-card rounded-lg p-3.5 space-y-3 text-xs">
      <div className="flex items-center justify-between gap-2">
        <div>
          <h3 className="font-bold uppercase tracking-wider">Hit &amp; Run</h3>
          <p className="text-[#8A9BB5] mt-0.5">
            Minimum broker lot. SL and TP are fixed at entry; no trailing, breakeven or time stop.
          </p>
        </div>
        <button
          onClick={save}
          disabled={busy}
          className="px-2.5 py-1 rounded border font-bold flex items-center gap-1 cursor-pointer disabled:opacity-50 bg-[#3B82F6] text-white border-[#3B82F6] shrink-0"
        >
          <Check className="w-3.5 h-3.5" /> Save
        </button>
      </div>

      <div className="grid grid-cols-2 gap-2.5">
        <Field label="Fixed gross SL (account currency)" value={s.fixed_sl_money} step={0.1} min={0.01} onChange={(v) => set({ fixed_sl_money: v })} />
        <Field label="Fixed gross TP (account currency)" value={s.fixed_tp_money} step={0.1} min={0.01} onChange={(v) => set({ fixed_tp_money: v })} />
      </div>
      <p className="text-[#8A9BB5]">New entries only. Broker tick size, minimum stop distance and risk limits may reject an entry. Net outcomes include costs; gaps can exceed planned loss.</p>
    </div>
  );
};
