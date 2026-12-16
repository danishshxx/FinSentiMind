export type DataState =
  "PASS" | "WARN" | "FAIL" | "STALE" | "UNAVAILABLE" | "NOT_VALIDATED" | "NULL";

export type Meta = {
  latest_date?: string | null;
  dataset?: string | null;
  generated_at?: string | null;
  [key: string]: unknown;
};

export type Stock = {
  ticker?: string;
  symbol?: string;
  company_name?: string | null;
  sector?: string | null;
  close?: number | null;
  latest_close?: number | null;
  return_1d?: number | null;
  change_1d?: number | null;
  volume?: number | null;
  news_count?: number | null;
  sentiment_mean?: number | null;
  price_rows?: number | null;
  last_date?: string | null;
  [key: string]: unknown;
};

export type Overview = {
  breadth?: {
    advancing?: number;
    declining?: number;
    unchanged?: number;
    universe?: number;
    [key: string]: unknown;
  };
  gainers?: Stock[];
  losers?: Stock[];
  most_active?: Stock[];
  sentiment?: {
    coverage?: number | null;
    matched_rows?: number | null;
    latest_news?: string | null;
    mean_score?: number | null;
    summary?: string | null;
  };
  [key: string]: unknown;
};

export type Health = {
  status?: string;
  checks?: Array<{
    check?: string;
    name?: string;
    severity?: string;
    message?: string;
  }>;
  dataset?: Record<string, unknown>;
  readiness?: Record<string, unknown>;
  [key: string]: unknown;
};

export type StockPage = {
  items?: Stock[];
  stocks?: Stock[];
  count?: number;
  total?: number;
  returned?: number;
  offset?: number;
  limit?: number | null;
};

export type StockSeriesRow = {
  trading_date?: string;
  close?: number | null;
  return_1d?: number | null;
  volume?: number | null;
};

export type StockSeriesBatch = {
  as_of?: string;
  count?: number;
  limit?: number;
  series?: Record<string, StockSeriesRow[]>;
};

export type MarketIntelligence = {
  as_of?: string;
  universe_size?: number;
  latest_session_tickers?: number;
  sessions?: number;
  index?: {
    level?: number | null;
    return_1d?: number | null;
    return_5d?: number | null;
    return_20d?: number | null;
    [key: string]: unknown;
  };
  regime?: {
    label?: string | null;
    reason?: string | null;
    [key: string]: unknown;
  };
  [key: string]: unknown;
};

export type Monitor = {
  series?: Array<{
    date?: string;
    value?: number | null;
    index?: number | null;
    volume?: number | null;
  }>;
  context?: Record<string, unknown>;
  [key: string]: unknown;
};

export function buildMonitorFromBatch(
  intelligence: MarketIntelligence,
  batch: StockSeriesBatch,
): Monitor {
  const byDate = new Map<
    string,
    { returns: number[]; volume: number; coverage: number }
  >();
  Object.values(batch.series ?? {}).forEach((rows) => {
    (rows ?? []).forEach((row) => {
      const date = String(row.trading_date ?? "").slice(0, 10);
      if (!date) return;
      const bucket = byDate.get(date) ?? {
        returns: [],
        volume: 0,
        coverage: 0,
      };
      bucket.coverage += 1;
      bucket.volume += Number(row.volume) || 0;
      const ret = firstNumber(row.return_1d);
      if (ret !== null) bucket.returns.push(ret);
      byDate.set(date, bucket);
    });
  });
  let level = 100;
  const series = [...byDate.keys()].sort().map((date, pointIndex) => {
    const bucket = byDate.get(date) ?? { returns: [], volume: 0, coverage: 0 };
    const meanReturn = bucket.returns.length
      ? bucket.returns.reduce((total, value) => total + value, 0) /
        bucket.returns.length
      : 0;
    if (pointIndex > 0) level *= 1 + meanReturn;
    return {
      date,
      value: level,
      index: level,
      volume: bucket.volume,
    };
  });
  return {
    ...intelligence,
    series,
    context: {
      as_of: intelligence.as_of ?? batch.as_of ?? null,
      universe_size: intelligence.universe_size ?? batch.count ?? null,
      sessions: intelligence.sessions ?? null,
      equal_weight_level: intelligence.index?.level ?? null,
      regime: intelligence.regime?.label ?? null,
      latest_session_tickers: intelligence.latest_session_tickers ?? null,
    },
  };
}

export async function api<T>(
  path: string,
  options: RequestInit = {},
): Promise<T> {
  const response = await fetch(`/api${path}`, {
    headers: { Accept: "application/json", ...(options.headers ?? {}) },
    ...options,
  });
  if (!response.ok) {
    let message = `HTTP ${response.status}`;
    try {
      const body = await response.json();
      if (body?.detail) message = body.detail;
    } catch {
      // Keep the HTTP status when the backend returns a non-JSON error.
    }
    throw new Error(message);
  }
  return response.json() as Promise<T>;
}

export function firstNumber(...values: unknown[]): number | null {
  for (const value of values) {
    if (
      value !== null &&
      value !== undefined &&
      value !== "" &&
      Number.isFinite(Number(value))
    )
      return Number(value);
  }
  return null;
}

export function stockTicker(stock: Stock): string {
  return String(stock.ticker ?? stock.symbol ?? "—").toUpperCase();
}

export function stockClose(stock: Stock): number | null {
  return firstNumber(stock.close, stock.latest_close);
}

export function stockReturn(stock: Stock): number | null {
  return firstNumber(stock.return_1d, stock.change_1d);
}

export function formatPrice(value: unknown): string {
  if (value === null || value === undefined || value === "") return "—";
  return Number(value).toLocaleString("en-US", { maximumFractionDigits: 2 });
}

export function formatCompact(value: unknown): string {
  if (value === null || value === undefined || value === "") return "—";
  const n = Number(value);
  if (!Number.isFinite(n)) return String(value);
  const absolute = Math.abs(n);
  if (absolute >= 1e12) return `${(n / 1e12).toFixed(2)}T`;
  if (absolute >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
  if (absolute >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
  if (absolute >= 1e3) return `${(n / 1e3).toFixed(1)}K`;
  return n.toLocaleString("en-US");
}

export function formatPercent(value: unknown, signed = true): string {
  if (value === null || value === undefined || value === "") return "—";
  const n = Number(value) * 100;
  if (!Number.isFinite(n)) return "—";
  return `${signed && n > 0 ? "+" : ""}${n.toFixed(2)}%`;
}

export function formatDate(value: unknown): string {
  if (!value) return "—";
  return String(value).slice(0, 10);
}
