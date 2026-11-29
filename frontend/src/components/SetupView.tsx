import React, { useEffect, useState } from 'react';
import { api } from '../api/client';
import { BrokerCostsCard } from './BrokerCostsCard';
import { HitRunCard } from './HitRunCard';
import { FiltersCard } from './FiltersCard';
import { human } from '../labels';
import { LOGO_FULL_URL } from './BullishLogo';

// Setup page:
export const SetupView: React.FC<{ onToast: (msg: string) => void }> = ({ onToast }) => {
  const [setup, setSetup] = useState<any>(null);
  const load = async () => {
    const s = await api.getSetup();
    setSetup(s);
  };

  useEffect(() => {
    load().catch((e) => onToast(`Could not load setup: ${(e as Error).message}`));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  if (!setup) return <div className="cockpit-card rounded-lg p-6 text-xs text-[#8A9BB5]">Loading setup...</div>;

  return (
    <div className="space-y-3">
      <div className="rounded-lg p-3 flex justify-center bg-[#F4F7FB]">
        <img src={LOGO_FULL_URL} alt="Max Trading Agent" className="h-24 w-auto object-contain" />
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-3">
        {/* MT5 + SAFETY */}
        <div className="xl:col-span-12 grid grid-cols-1 xl:grid-cols-2 gap-3 text-xs">
          <div className="cockpit-card rounded-lg p-3.5 space-y-2">
            <h3 className="font-bold uppercase tracking-wider">MetaTrader 5</h3>
            <Row k="Status EA" v={setup.mt5.bridge_connected ? 'CONNECTED' : 'not connected'} ok={setup.mt5.bridge_connected} />
            <Row k="Account" v={`${setup.mt5.account_is_demo ? 'DEMO' : 'REAL'} · ${setup.mt5.account_currency}`} ok={setup.mt5.account_is_demo} />
            <Row k="Markets" v={setup.mt5.symbols.join(', ')} />
            <Row k="Bridge URL" v={setup.mt5.bridge_url} />
            <Row k="Bridge token" v={setup.mt5.bridge_token_masked} />
            <p className="text-[#8A9BB5]">
              Broker symbol names (e.g. XAUUSD.m) are detected by the EA. start_all.bat installs and compiles the EA.
            </p>
          </div>
          {setup.costs && (
            <BrokerCostsCard costs={setup.costs} onSaved={(c) => setSetup({ ...setup, costs: c })} onToast={onToast} />
          )}
          {setup.hit_run && (
            <HitRunCard settings={setup.hit_run} onSaved={(h) => setSetup({ ...setup, hit_run: h })} onToast={onToast} />
          )}
          {setup.filters && (
            <FiltersCard view={setup.filters} onSaved={(f) => setSetup({ ...setup, filters: f })} onToast={onToast} />
          )}
          <div className="cockpit-card rounded-lg p-3.5 space-y-2">
            <h3 className="font-bold uppercase tracking-wider">Safety</h3>
            <Row k="Current mode" v={human(setup.safety.trading_mode)} />
            <Row k="Real money" v={setup.safety.live_trading_enabled ? 'ALLOWED in .env' : 'LOCKED'} ok={!setup.safety.live_trading_enabled} />
            <p className="text-[#8A9BB5]">
              Real money cannot be unlocked from this page. To do it, set ALLOW_LIVE_TRADING=true in the .env file by hand and restart.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
};

const Row: React.FC<{ k: string; v: string; ok?: boolean }> = ({ k, v, ok }) => (
  <div className="flex justify-between gap-2">
    <span className="text-[#8A9BB5]">{k}</span>
    <span className={`mono font-bold text-right truncate ${ok === undefined ? '' : ok ? 'text-[#10B981]' : 'text-[#F59E0B]'}`}>{v}</span>
  </div>
);
