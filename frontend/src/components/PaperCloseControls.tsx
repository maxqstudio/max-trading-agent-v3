import { useEffect, useRef, useState } from 'react';
import { api } from '../api/client';
import type { PaperPosition } from '../types/trading';

const button = 'min-h-11 px-3 rounded border border-[#61748F] focus-visible:outline-2 focus-visible:outline-[#38BDF8] focus-visible:outline-offset-2 cursor-pointer hover:bg-[#1F2D45] disabled:cursor-not-allowed disabled:opacity-50';

export function PaperCloseButton({position, notify}: {position: PaperPosition; notify: (text: string) => void}) {
  const [busy, setBusy] = useState(false);
  return <button className={button} disabled={busy || !position.position_id} aria-label={`Close paper ${position.label} ${position.symbol}`}
    onClick={async () => {
      setBusy(true);
      try {
        const result = await api.closePaper(position.position_id);
        notify(`${position.label} ${position.symbol}: ${result.status}${result.reason ? `: ${result.reason}` : ''}`);
      } catch (error) { notify(String(error)); }
      finally { setBusy(false); }
    }}>{busy ? 'Closing…' : 'Close'}</button>;
}

export function PaperCloseAll({positions, market, notify}: {positions: PaperPosition[]; market: string; notify: (text: string) => void}) {
  const [snapshot, setSnapshot] = useState<PaperPosition[] | null>(null);
  const dialogRef = useRef<HTMLDialogElement>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const open = snapshot !== null;
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!open || !dialog) return;
    dialog.showModal();
    return () => {dialog.close(); triggerRef.current?.focus();};
  }, [open]);
  const [scope, setScope] = useState<'market' | 'book' | 'all'>('market');
  const [book, setBook] = useState('normal');
  const [busy, setBusy] = useState(false);
  const [results, setResults] = useState<{position_id: string; status: string; reason?: string}[] | null>(null);
  const selected = (snapshot || []).filter(p => scope === 'all' || (scope === 'market' ? p.symbol === market : p.book === book));
  const books = [...new Map((snapshot || []).map(p => [p.book || 'normal', p.label || p.book || 'Normal'])).entries()];
  return <>
    <button ref={triggerRef} className={button} disabled={!positions.length} onClick={() => {setSnapshot([...positions]); setResults(null);}}>Close All Paper</button>
    {snapshot && <dialog ref={dialogRef} aria-labelledby="paper-close-title"
      onCancel={event => {event.preventDefault(); if (!busy) setSnapshot(null);}}
      className="m-auto bg-[#101B2C] text-[#E6EDF7] border border-[#61748F] focus-visible:outline-2 focus-visible:outline-[#38BDF8] focus-visible:outline-offset-2 rounded-lg p-5 max-w-lg w-[calc(100%-2rem)] max-h-[calc(100%-2rem)] overflow-y-auto space-y-4 text-sm backdrop:bg-black/70">
        <h2 id="paper-close-title" className="font-bold text-lg">Close paper positions</h2>
        <label className="block">Scope
          <select autoFocus disabled={busy || !!results} value={scope} onChange={e => setScope(e.target.value as typeof scope)} className="block w-full min-h-11 cursor-pointer disabled:cursor-not-allowed bg-[#070B12] border border-[#61748F] focus-visible:outline-2 focus-visible:outline-[#38BDF8] focus-visible:outline-offset-2 rounded px-2">
            <option value="market">Selected market: {market}</option><option value="book">Selected paper book</option><option value="all">All paper positions</option>
          </select>
        </label>
        {scope === 'book' && <label className="block">Paper book<select disabled={busy || !!results} value={book} onChange={e => setBook(e.target.value)} className="block w-full min-h-11 cursor-pointer disabled:cursor-not-allowed bg-[#070B12] border border-[#61748F] focus-visible:outline-2 focus-visible:outline-[#38BDF8] focus-visible:outline-offset-2 rounded px-2">{books.map(([key, label]) => <option key={key} value={key}>{label}</option>)}</select></label>}
        <p>{selected.length} positions · Floating P&amp;L ${selected.reduce((sum, p) => sum + p.profit, 0).toFixed(2)}</p>
        <p>Books: {[...new Set(selected.map(p => p.label || p.book))].join(', ') || 'None'}</p>
        <p>Closes the listed paper positions at the latest executable quotes. Final P&amp;L includes execution costs.</p>
        {results && <ul className="max-h-48 overflow-auto" aria-live="polite">{results.map(r => <li key={r.position_id}>{snapshot.find(p => p.position_id === r.position_id)?.label} {snapshot.find(p => p.position_id === r.position_id)?.symbol}: {r.status} {r.reason || ''}</li>)}</ul>}
        <div className="flex justify-end gap-2"><button className={button} disabled={busy} onClick={() => setSnapshot(null)}>{results ? 'Done' : 'Cancel'}</button>
          {!results && <button className={button} disabled={busy || !selected.length} onClick={async () => {
            setBusy(true);
            try { const response = await api.closeAllPaper({scope, symbol: market, book, position_ids: selected.map(p => p.position_id), confirm_code: 'CLOSE_PAPER'}); setResults(response.results); }
            catch (error) { notify(String(error)); }
            finally { setBusy(false); }
          }}>{busy ? 'Closing…' : `Confirm close ${selected.length}`}</button>}
        </div>
    </dialog>}
  </>;
}
