import React, { useEffect, useRef, useState } from 'react';
import { api } from '../api/client';
import { human } from '../labels';

export const BrainView: React.FC<{ symbols: string[] }> = ({ symbols }) => {
  const [sym, setSym] = useState(symbols[0] || 'XAUUSD');
  const [data, setData] = useState<any>(null);
  const calibRef = useRef<HTMLCanvasElement | null>(null);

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

  useEffect(() => {
    const canvas = calibRef.current;
    if (!canvas || !data?.ml_diagnostics) return;
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.offsetWidth || 280;
    const h = 165;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    const pad = 22;
    const cw = w - pad * 2;
    const ch = h - pad * 2;
    ctx.strokeStyle = '#1F2D45';
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(pad, h - pad);
    ctx.lineTo(w - pad, pad);
    ctx.stroke();
    ctx.setLineDash([]);

    const pts: [number, number][] = data.ml_diagnostics.calibration_points || [];
    if (pts.length >= 2) {
      ctx.strokeStyle = '#3B82F6';
      ctx.lineWidth = 2;
      ctx.beginPath();
      pts.forEach(([x, y], i) => {
        const px = pad + x * cw;
        const py = h - pad - y * ch;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
    }

    const cut = data.ml_min_probability || 0.56;
    ctx.strokeStyle = '#F59E0B';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(pad + cut * cw, pad);
    ctx.lineTo(pad + cut * cw, h - pad);
    ctx.stroke();
  }, [data]);

  return (
    <div className="space-y-3">
      <div className="cockpit-card rounded-lg px-4 py-3 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-sm font-bold">Brain Inspector (ML)</h2>
          <p className="text-xs text-[#8A9BB5]">Shared expected-return preview · legacy classifier comparison</p>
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
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-3">
        <div className="xl:col-span-12 cockpit-card rounded-lg p-3.5 space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-xs font-bold uppercase tracking-wider">Legacy comparison: Calibrated HistGradientBoosting</h3>
            <span className="mono text-xs text-[#8A9BB5]">
              Brier: <b className="text-white">{data?.ml_diagnostics?.trained ? data.ml_diagnostics.brier_score : '—'}</b> • Cutoff: <b className="text-[#F59E0B]">{data?.ml_min_probability ?? 0.56}</b>
            </span>
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <canvas ref={calibRef} className="w-full rounded cockpit-sub" style={{ height: 165 }} />
            <div className="space-y-2 text-xs">
              {(data?.ml_diagnostics?.feature_importances || []).slice(0, 6).map((f: any) => (
                <div key={f.name} className="space-y-0.5">
                  <div className="flex justify-between mono">
                    <span>{human(f.name)}</span>
                    <b>{Math.round(f.importance * 100)}%</b>
                  </div>
                  <div className="h-1.5 rounded-full bg-[#070B12] overflow-hidden">
                    <div className="h-full bg-[#06B6D4]" style={{ width: `${Math.min(100, f.importance * 360)}%` }} />
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>

      </div>
    </div>
  );
};
