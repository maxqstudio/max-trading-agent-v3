import test from 'node:test';
import assert from 'node:assert/strict';
import { advanceFormingCandle } from '../src/components/forming-candle.ts';

const closed = {symbol:'XAUUSD', timeframe:'M1', timestamp:120, open:99, high:101, low:98, close:100, volume:5, spread_points:20};

test('live candle retains observed extrema when the price reverses', () => {
  const high = advanceFormingCandle(null, closed, 'XAUUSD', 105, 20);
  const low = advanceFormingCandle(high, closed, 'XAUUSD', 97, 22);
  const recovered = advanceFormingCandle(low, closed, 'XAUUSD', 102, 18);
  assert.deepEqual([recovered.open, recovered.high, recovered.low, recovered.close], [100,105,97,102]);
  assert.equal(recovered.spread_points,18);
  assert.deepEqual([high.low,high.close],[100,105]);
  assert.equal(closed.high,101);
});

test('new period resets extrema and uses the last completed close', () => {
  const previous = advanceFormingCandle(null,closed,'XAUUSD',110,20);
  const next = advanceFormingCandle(previous,{...closed,timestamp:180,close:103},'XAUUSD',102,20);
  assert.deepEqual([next.timestamp,next.open,next.high,next.low,next.close],[240,103,103,102,102]);
});

test('independent symbol selection cannot carry the previous market range', () => {
  const gold = advanceFormingCandle(null,closed,'XAUUSD',110,20);
  const euro = advanceFormingCandle(gold,{...closed,symbol:'EURUSD',close:1.08},'EURUSD',1.09,10);
  assert.deepEqual([euro.symbol,euro.open,euro.high,euro.low,euro.close],['EURUSD',1.08,1.09,1.08,1.09]);
});
