import type { Bar } from '../types/trading';

export function advanceFormingCandle(previous: Bar | null, closed: Bar, symbol: string, bid: number, spread: number): Bar {
  const timestamp = closed.timestamp + 60;
  const sameCandle = previous?.symbol === symbol && previous.timestamp === timestamp;
  return {
    symbol, timeframe: 'M1', timestamp,
    open: sameCandle ? previous.open : closed.close,
    high: Math.max(sameCandle ? previous.high : closed.close, bid),
    low: Math.min(sameCandle ? previous.low : closed.close, bid),
    close: bid, volume: 0, spread_points: spread,
  };
}
