import { useEffect, useRef, useState } from 'react';
import type { LiveStateSnapshot } from '../types/trading';
import { LiveCandleChart, toChartPosition, type ChartMarker } from './LiveCandleChart';

const control = 'min-h-11 px-2 rounded border border-[#61748F] focus-visible:outline-2 focus-visible:outline-[#38BDF8] focus-visible:outline-offset-2 bg-[#121B2B] text-xs cursor-pointer disabled:cursor-not-allowed';
const books = [['normal', 'Quant Normal'], ['hitrun', 'Quant Fixed Hit & Run'], ['raw', 'Raw Normal'], ['raw_hitrun', 'Raw Fixed Hit & Run'], ['shared_ml', 'Shared ML'], ['mt5', 'MT5 broker']] as const;
const defaults = ['XAUUSD', 'EURUSD', 'GBPUSD', 'USDJPY'];

export function MarketWatch({state, market, onMarket}: {state: LiveStateSnapshot | null; market: string; onMarket: (symbol: string) => void}) {
  const [mode, setMode] = useState<'single' | 'quad'>('single');
  const [panelSymbols, setPanelSymbols] = useState(defaults);
  const [panelBooks, setPanelBooks] = useState(['normal', 'normal', 'normal', 'normal']);
  const [focused, setFocused] = useState<number | null>(null);
  const [expanded, setExpanded] = useState(false);
  const expandButton = useRef<HTMLButtonElement>(null);
  const symbols = [...new Set([...defaults, ...(state?.radar || []).map(r => r.symbol)])];
  const restore = () => {setExpanded(false); expandButton.current?.focus();};
  useEffect(() => {
    if (!expanded) return;
    const previous = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    const escape = (event: KeyboardEvent) => {if (event.key === 'Escape') restore();};
    window.addEventListener('keydown', escape);
    return () => {document.body.style.overflow = previous; window.removeEventListener('keydown', escape);};
  }, [expanded]);
  return <section aria-label="Market Watch" className={expanded ? 'fixed inset-2 sm:inset-4 z-40 bg-[#070B12] border border-[#31435F] rounded-lg flex flex-col overflow-hidden' : 'cockpit-card rounded-lg overflow-hidden min-w-0'}>
    <div className="flex flex-wrap items-center gap-2 p-3 border-b border-[#1F2D45]">
      <h2 className="text-sm font-bold mr-auto">Market Watch</h2>
      <label className="text-xs">Layout <select aria-label="Market Watch layout" className={control} value={mode} onChange={e => {setMode(e.target.value as typeof mode); setFocused(null);}}>
        <option value="single">Single Market</option><option value="quad">Quad Market — 2×2</option>
      </select></label>
      {focused !== null && <button className={control} onClick={() => setFocused(null)}>Restore quad</button>}
      <button ref={expandButton} className={control} onClick={() => expanded ? restore() : setExpanded(true)}>{expanded ? 'Restore normal layout' : 'Expand Market Watch'}</button>
    </div>
    <div className={`grid min-h-0 overflow-auto ${mode === 'quad' && focused === null ? 'md:grid-cols-2' : 'grid-cols-1'}`} style={{maxHeight: expanded ? 'none' : mode === 'quad' ? '76vh' : undefined}}>
      {panelSymbols.map((savedSymbol, index) => {
        const symbol = index === 0 ? market : savedSymbol;
        const active = focused !== null ? focused === index : mode === 'quad' || index === 0;
        const radar = state?.radar.find(r => r.symbol === symbol);
        const book = panelBooks[index];
        const paper = (state?.paper?.positions || []).find(p => p.symbol === symbol && (p.book || 'normal') === book);
        const broker = book === 'mt5' ? state?.positions.find(p => p.symbol === symbol) : undefined;
        const position = toChartPosition(broker, book === 'mt5' ? undefined : paper);
        const markers: ChartMarker[] = (state?.decisions || []).filter(d => d.symbol === symbol && d.metadata?.paper_book === book && d.metadata?.exit_reason === 'MANUAL_OWNER_CLOSE').slice(0, 10).map(d => ({time: Number(d.metadata?.close_time), price: Number(d.metadata?.exit_price), label: 'Owner close'}));
        return <article key={index} hidden={!active} className={`min-w-0 border border-[#1F2D45] ${!active ? 'hidden' : ''}`} aria-label={`Market panel ${index + 1}`}>
          <div className="p-2 flex flex-wrap gap-2 items-center">
            <label className="text-xs">Market <select aria-label={`Market panel ${index + 1} symbol`} className={control} value={symbol} onChange={e => {
              const value = e.target.value;
              setPanelSymbols(old => old.map((v, i) => i === index ? value : v));
              if (index === 0) onMarket(value);
            }}>{symbols.map(s => <option key={s}>{s}</option>)}</select></label>
            <label className="text-xs">Overlay <select aria-label={`Market panel ${index + 1} paper book`} className={control} value={book} onChange={e => setPanelBooks(old => old.map((v, i) => i === index ? e.target.value : v))}>{books.map(([id, label]) => <option key={id} value={id}>{label}</option>)}</select></label>
            {mode === 'quad' && focused === null && <button className={control} onClick={() => setFocused(index)}>Enlarge {symbol}</button>}
          </div>
          <p className="px-3 pb-2 text-xs text-[#8A9BB5]">{radar ? `${radar.regime} · Readiness ${radar.readiness}% · Buy ${radar.buy_pressure}% / Sell ${100-radar.buy_pressure}% · Ask ${radar.ask.toFixed(radar.digits)}` : 'Market data unavailable'} · {position ? `Floating $${position.profit.toFixed(2)}` : 'No position in selected book'}</p>
          <LiveCandleChart symbolData={radar} position={position} active={active} markers={markers} />
        </article>;
      })}
    </div>
  </section>;
}
