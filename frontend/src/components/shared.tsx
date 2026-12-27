"use client";

import { useEffect, useMemo, useState } from "react";
import type { ReactNode } from "react";
import {
  Activity,
  ArrowDownRight,
  ArrowUpRight,
  BookOpen,
  ChevronRight,
  Command,
  ExternalLink,
  FileText,
  LayoutDashboard,
  Menu,
  Monitor,
  Moon,
  Search,
  ShieldCheck,
  Sun,
  X,
} from "lucide-react";
import {
  api,
  formatCompact,
  formatDate,
  formatPercent,
  formatPrice,
  firstNumber,
  Health,
  Meta,
  Monitor as MonitorData,
  Overview,
  Stock,
  stockClose,
  stockReturn,
  stockTicker,
  DataState,
} from "../api";

export type Mode = "terminal" | "editorial";
export type View =
  | "overview"
  | "monitor"
  | "explorer"
  | "health"
  | "research"
  | "flow"
  | "portfolio"
  | "risk"
  | "macro"
  | "watchlist"
  | "reports";

export const nav: Array<{
  id: View;
  label: string;
  icon: typeof LayoutDashboard;
  implemented?: boolean;
}> = [
  {
    id: "overview",
    label: "Market overview",
    icon: LayoutDashboard,
  },
  { id: "monitor", label: "Market monitor", icon: Monitor },
  { id: "explorer", label: "Stock explorer", icon: Search },
  { id: "research", label: "Company research", icon: BookOpen },
  { id: "flow", label: "Capital flow", icon: Activity },
  { id: "portfolio", label: "Portfolio", icon: FileText },
  { id: "risk", label: "Quant risk lab", icon: ShieldCheck },
  { id: "macro", label: "Macro context", icon: Activity },
  { id: "watchlist", label: "Watchlist", icon: ShieldCheck },
  { id: "reports", label: "Research reports", icon: FileText },
  { id: "health", label: "Data health", icon: ShieldCheck },
];

export function readMode(): Mode {
  if (typeof window === "undefined") return "terminal";
  return window.localStorage.getItem("fsm.mode") === "editorial"
    ? "editorial"
    : "terminal";
}

export function stateTone(state: string | null | undefined): DataState {
  const value = String(state ?? "UNAVAILABLE").toUpperCase();
  if (
    ["PASS", "WARN", "FAIL", "STALE", "NOT_VALIDATED", "NULL"].includes(value)
  )
    return value as DataState;
  return "UNAVAILABLE";
}

export function StatusMark({
  state,
  label,
}: {
  state: string;
  label?: string;
}) {
  const tone = stateTone(state).toLowerCase().replace("_", "-");
  return (
    <span className={`status-mark ${tone}`}>
      <span className="status-dot" />
      {label ?? stateTone(state)}
    </span>
  );
}

export function Sparkline({
  values,
  positive = true,
}: {
  values: Array<number | null>;
  positive?: boolean;
}) {
  const usable = values.filter(
    (value): value is number => value !== null && Number.isFinite(value),
  );
  if (usable.length < 2) return <div className="chart-empty">NULL</div>;
  const min = Math.min(...usable);
  const max = Math.max(...usable);
  const range = max - min || 1;
  const points = usable
    .map(
      (value, index) =>
        `${(index / (usable.length - 1)) * 100},${100 - ((value - min) / range) * 82 - 9}`,
    )
    .join(" ");
  return (
    <svg
      className="sparkline"
      viewBox="0 0 100 100"
      preserveAspectRatio="none"
      role="img"
      aria-label="Historical trend"
    >
      <polyline
        points={points}
        fill="none"
        stroke={positive ? "var(--accent)" : "var(--negative)"}
        strokeWidth="2.4"
        vectorEffect="non-scaling-stroke"
      />
    </svg>
  );
}

export function Metric({
  label,
  value,
  detail,
  tone,
}: {
  label: string;
  value: string;
  detail?: string;
  tone?: "positive" | "negative" | "muted";
}) {
  return (
    <div className="metric">
      <span className="metric-label">{label}</span>
      <strong className={tone ?? ""}>{value}</strong>
      {detail && <span className="metric-detail">{detail}</span>}
    </div>
  );
}

export function SectionHeader({
  eyebrow,
  title,
  description,
  action,
}: {
  eyebrow: string;
  title: string;
  description: string;
  action?: ReactNode;
}) {
  return (
    <div className="section-header">
      <div>
        <p className="eyebrow">{eyebrow}</p>
        <h1>{title}</h1>
        <p className="description">{description}</p>
      </div>
      {action}
    </div>
  );
}

export function StockTable({
  title,
  stocks,
  onSelect,
}: {
  title: string;
  stocks: Stock[];
  onSelect: (ticker: string) => void;
}) {
  return (
    <section className="panel table-panel">
      <div className="panel-heading">
        <div>
          <p className="eyebrow">Session snapshot</p>
          <h2>{title}</h2>
        </div>
        <span className="panel-note">Last available</span>
      </div>
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th>Ticker</th>
              <th>Close</th>
              <th>1D</th>
              <th>Volume</th>
              <th>News</th>
            </tr>
          </thead>
          <tbody>
            {stocks.slice(0, 6).map((stock) => {
              const change = stockReturn(stock);
              return (
                <tr
                  key={stockTicker(stock)}
                  onClick={() => onSelect(stockTicker(stock))}
                  tabIndex={0}
                  onKeyDown={(event) =>
                    event.key === "Enter" && onSelect(stockTicker(stock))
                  }
                >
                  <td>
                    <button className="ticker-button" type="button">
                      {stockTicker(stock)}
                    </button>
                    <small>{stock.sector ?? "Sector unavailable"}</small>
                  </td>
                  <td className="numeric">{formatPrice(stockClose(stock))}</td>
                  <td
                    className={`numeric ${change && change > 0 ? "positive" : change && change < 0 ? "negative" : "muted"}`}
                  >
                    {formatPercent(change)}
                  </td>
                  <td className="numeric">{formatCompact(stock.volume)}</td>
                  <td className="numeric">{stock.news_count ?? "—"}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}
