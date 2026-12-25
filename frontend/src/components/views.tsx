"use client";

import { useEffect, useState } from "react";
import { ArrowUpRight, BookOpen, ExternalLink, Search } from "lucide-react";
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
  StockPage,
  stockClose,
  stockReturn,
  stockTicker,
} from "../api";
import {
  Metric,
  nav,
  SectionHeader,
  Sparkline,
  stateTone,
  StatusMark,
  StockTable,
  type View,
} from "./shared";

export function OverviewView({
  overview,
  meta,
  onRefresh,
  onSelect,
}: {
  overview: Overview | null;
  meta: Meta | null;
  onRefresh: () => void;
  onSelect: (ticker: string) => void;
}) {
  const breadth = overview?.breadth ?? {};
  const advancing = firstNumber(breadth.advancing) ?? 0;
  const declining = firstNumber(breadth.declining) ?? 0;
  const unchanged = firstNumber(breadth.unchanged) ?? 0;
  const total =
    advancing + declining + unchanged || firstNumber(breadth.universe) || 1;
  const coverage = firstNumber(overview?.sentiment?.coverage);
  return (
    <div className="view-stack">
      <SectionHeader
        eyebrow="Market overview · local snapshot"
        title="The last session, with its evidence attached"
        description="A read-only view of the latest local dataset. Historical context stays visible beside every derived metric."
        action={
          <button className="button ghost" onClick={onRefresh}>
            Refresh snapshot
          </button>
        }
      />
      <div className="snapshot-strip">
        <Metric
          label="Snapshot date"
          value={formatDate(meta?.latest_date)}
          detail="Local parquet"
        />
        <Metric
          label="Universe"
          value={formatCompact(breadth.universe)}
          detail="Available instruments"
        />
        <Metric
          label="Market breadth"
          value={`${advancing} / ${declining}`}
          detail="Advancers / decliners"
          tone={advancing >= declining ? "positive" : "negative"}
        />
        <Metric
          label="Sentiment coverage"
          value={coverage === null ? "NULL" : formatPercent(coverage, false)}
          detail={
            overview?.sentiment?.summary ?? "Coverage is not a neutral signal"
          }
          tone="muted"
        />
      </div>
      <div className="feature-grid">
        <section className="panel breadth-feature">
          <div className="panel-heading">
            <div>
              <p className="eyebrow">One chart, one question</p>
              <h2>How broad was the session?</h2>
            </div>
            <StatusMark state="PASS" label="Derived" />
          </div>
          <div className="breadth-visual">
            <div className="breadth-bar">
              <span
                style={{ width: `${(advancing / total) * 100}%` }}
                className="breadth-up"
              />
              <span
                style={{ width: `${(unchanged / total) * 100}%` }}
                className="breadth-flat"
              />
              <span
                style={{ width: `${(declining / total) * 100}%` }}
                className="breadth-down"
              />
            </div>
            <div className="breadth-legend">
              <span>
                <i className="legend-swatch up" />
                {advancing} advancing
              </span>
              <span>
                <i className="legend-swatch flat" />
                {unchanged} unchanged
              </span>
              <span>
                <i className="legend-swatch down" />
                {declining} declining
              </span>
            </div>
          </div>
          <p className="panel-caption">
            Equal-weight breadth from the latest available session. It is a
            descriptive snapshot, not a forecast.
          </p>
        </section>
        <section className="panel evidence-feature">
          <div className="panel-heading">
            <div>
              <p className="eyebrow">Editorial brief</p>
              <h2>Read the snapshot in context</h2>
            </div>
            <BookOpen size={18} aria-hidden="true" />
          </div>
          <p className="editorial-copy">
            The current workspace pairs the terminal’s density with a calmer
            evidence seam. Switch to Editorial mode when the question is “what
            do we know, and how do we know it?”
          </p>
          <div className="evidence-list">
            <div>
              <StatusMark state="STALE" label="Historical" />
              <span>
                {formatDate(meta?.latest_date)} is the last supplied session
              </span>
            </div>
            <div>
              <StatusMark state="PASS" label="Provenance" />
              <span>{String(meta?.dataset ?? "Local dataset")}</span>
            </div>
            <div>
              <StatusMark state="NOT_VALIDATED" label="Boundary" />
              <span>Research payloads remain outside trading use</span>
            </div>
          </div>
        </section>
      </div>
      <div className="table-grid">
        <StockTable
          title="Top gainers"
          stocks={overview?.gainers ?? []}
          onSelect={onSelect}
        />
        <StockTable
          title="Top losers"
          stocks={overview?.losers ?? []}
          onSelect={onSelect}
        />
      </div>
    </div>
  );
}

export function MonitorView({ monitor }: { monitor: MonitorData | null }) {
  const values = (monitor?.series ?? []).map((row) =>
    firstNumber(row.value, row.index),
  );
  return (
    <div className="view-stack">
      <SectionHeader
        eyebrow="Market monitor · derived series"
        title="A historical line, not a live index"
        description="The monitor keeps the methodology beside the chart so a derived equal-weight series is not mistaken for IHSG."
      />
      <section className="panel chart-feature">
        <div className="panel-heading">
          <div>
            <p className="eyebrow">Equal-weight universe</p>
            <h2>Historical session path</h2>
          </div>
          <StatusMark
            state={values.length ? "PASS" : "UNAVAILABLE"}
            label={values.length ? "Loaded" : "Unavailable"}
          />
        </div>
        <div className="large-chart">
          <Sparkline values={values} />
          <div className="chart-axis">
            <span>{formatDate(monitor?.series?.[0]?.date)}</span>
            <span>{formatDate(monitor?.series?.at(-1)?.date)}</span>
          </div>
        </div>
        <div className="chart-foot">
          <span>Derived from available OHLCV per ticker</span>
          <span>
            {values.length
              ? `${values.length} observations`
              : "No observations"}
          </span>
        </div>
      </section>
      <div className="two-column">
        <section className="panel">
          <div className="panel-heading">
            <h2>Historical context</h2>
            <StatusMark state="PASS" label="Method" />
          </div>
          <dl className="definition-list">
            {Object.entries(monitor?.context ?? {})
              .slice(0, 6)
              .map(([key, value]) => (
                <div key={key}>
                  <dt>{key.replaceAll("_", " ")}</dt>
                  <dd>{String(value ?? "—")}</dd>
                </div>
              ))}
            {!monitor?.context && (
              <div>
                <dt>Status</dt>
                <dd>Context unavailable</dd>
              </div>
            )}
          </dl>
        </section>
        <section className="panel boundary-panel">
          <p className="eyebrow">Interpretation boundary</p>
          <h2>Do not read a forecast into a historical path</h2>
          <p>
            The chart describes the supplied local sample. It does not provide a
            live quote, target price, or investment recommendation.
          </p>
          <a className="text-link" href="/legacy-terminal.html#monitor">
            Open archived monitor details <ExternalLink size={14} />
          </a>
        </section>
      </div>
    </div>
  );
}

const EXPLORER_PAGE_SIZE = 200;

export function ExplorerView({
  onSelect,
}: {
  onSelect: (ticker: string) => void;
}) {
  const [query, setQuery] = useState("");
  const [page, setPage] = useState(0);
  const [items, setItems] = useState<Stock[]>([]);
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    setLoading(true);
    const timer = setTimeout(() => {
      const params = new URLSearchParams({
        sort: "ticker",
        order: "asc",
        limit: String(EXPLORER_PAGE_SIZE),
        offset: String(page * EXPLORER_PAGE_SIZE),
      });
      const needle = query.trim().toUpperCase();
      if (needle) params.set("search", needle);
      api<StockPage>(`/stocks?${params.toString()}`)
        .then((payload) => {
          if (!active) return;
          setItems(payload.items ?? payload.stocks ?? []);
          setTotal(payload.total ?? payload.count ?? 0);
          setError(null);
        })
        .catch((caught) => {
          if (!active) return;
          setItems([]);
          setTotal(0);
          setError(
            caught instanceof Error ? caught.message : "Unable to load tickers",
          );
        })
        .finally(() => {
          if (active) setLoading(false);
        });
    }, 250);
    return () => {
      active = false;
      clearTimeout(timer);
    };
  }, [query, page]);

  const pageCount = Math.max(1, Math.ceil(total / EXPLORER_PAGE_SIZE));
  const changeQuery = (value: string) => {
    setQuery(value);
    setPage(0);
  };

  return (
    <div className="view-stack">
      <SectionHeader
        eyebrow="Stock explorer · latest local session"
        title="Find a ticker without losing the snapshot date"
        description="Search the available universe, then open the historical detail drawer for one security. Results are paged 200 rows at a time."
      />
      <div className="toolbar">
        <label className="search-field">
          <Search size={17} aria-hidden="true" />
          <span className="sr-only">Search ticker</span>
          <input
            value={query}
            onChange={(event) => changeQuery(event.target.value)}
            placeholder="Search ticker"
          />
        </label>
        <span className="toolbar-count">
          {items.length} shown · {total} matching
        </span>
        <div className="pager">
          <button
            className="button ghost"
            type="button"
            disabled={page === 0 || loading}
            onClick={() => setPage((current) => Math.max(0, current - 1))}
          >
            Previous
          </button>
          <span className="pager-status">
            Page {page + 1} / {pageCount}
          </span>
          <button
            className="button ghost"
            type="button"
            disabled={page + 1 >= pageCount || loading}
            onClick={() => setPage((current) => current + 1)}
          >
            Next
          </button>
        </div>
      </div>
      <section className="panel table-panel">
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>Ticker</th>
                <th>Sector</th>
                <th>Close</th>
                <th>1D</th>
                <th>Volume</th>
                <th>News</th>
                <th>Last date</th>
              </tr>
            </thead>
            <tbody>
              {error && (
                <tr>
                  <td colSpan={7}>{error}</td>
                </tr>
              )}
              {!error && loading && items.length === 0 && (
                <tr>
                  <td colSpan={7}>Loading tickers…</td>
                </tr>
              )}
              {!error &&
                items.map((stock) => {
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
                      </td>
                      <td>{stock.sector ?? "—"}</td>
                      <td className="numeric">
                        {formatPrice(stockClose(stock))}
                      </td>
                      <td
                        className={`numeric ${change && change > 0 ? "positive" : change && change < 0 ? "negative" : "muted"}`}
                      >
                        {formatPercent(change)}
                      </td>
                      <td className="numeric">{formatCompact(stock.volume)}</td>
                      <td className="numeric">{stock.news_count ?? "—"}</td>
                      <td className="numeric">{formatDate(stock.last_date)}</td>
                    </tr>
                  );
                })}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}

export function HealthView({ health }: { health: Health | null }) {
  const checks = health?.checks ?? [];
  const status = stateTone(
    health?.status ??
      (checks.some((check) => String(check.severity).toUpperCase() === "FAIL")
        ? "FAIL"
        : "PASS"),
  );
  return (
    <div className="view-stack">
      <SectionHeader
        eyebrow="Data health · validator output"
        title="Know which parts of the dataset are ready"
        description="Structural validity is separate from signal quality. Missing values remain NULL and provider gaps remain visible."
      />
      <section className="health-banner">
        <div>
          <StatusMark
            state={status}
            label={status === "PASS" ? "Dataset ready" : status}
          />
          <h2>
            {status === "PASS"
              ? "The latest validator checks passed"
              : "Review the validator output"}
          </h2>
        </div>
        <span className="health-meta">{checks.length} checks</span>
      </section>
      <div className="health-grid">
        <section className="panel table-panel">
          <div className="panel-heading">
            <h2>Validation checks</h2>
            <span className="panel-note">Severity is semantic</span>
          </div>
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>Check</th>
                  <th>Severity</th>
                  <th>Message</th>
                </tr>
              </thead>
              <tbody>
                {checks.map((check, index) => (
                  <tr key={`${check.check ?? check.name ?? "check"}-${index}`}>
                    <td>{check.check ?? check.name ?? "Unnamed check"}</td>
                    <td>
                      <StatusMark state={check.severity ?? "UNAVAILABLE"} />
                    </td>
                    <td>{check.message ?? "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
        <section className="panel">
          <div className="panel-heading">
            <h2>Readiness</h2>
            <StatusMark state="PASS" label="Source coverage" />
          </div>
          <div className="readiness-copy">
            <p>
              Data readiness is a provenance question. A valid row can still be
              stale, unmatched, or unavailable for a particular analysis.
            </p>
            <dl className="definition-list">
              {Object.entries(health?.readiness ?? health?.dataset ?? {})
                .slice(0, 8)
                .map(([key, value]) => (
                  <div key={key}>
                    <dt>{key.replaceAll("_", " ")}</dt>
                    <dd>{String(value ?? "—")}</dd>
                  </div>
                ))}
            </dl>
          </div>
        </section>
      </div>
    </div>
  );
}

export function WorkspaceView({ view }: { view: View }) {
  return (
    <div className="view-stack">
      <SectionHeader
        eyebrow="Next workspace"
        title={
          nav.find((item) => item.id === view)?.label ?? "Research workspace"
        }
        description="This workspace is part of the Next.js shell and keeps the same read-only boundary while its dedicated panels are migrated."
      />
      <section className="panel legacy-callout">
        <div className="legacy-icon">
          <ArrowUpRight size={20} />
        </div>
        <div>
          <h2>Open the full terminal screen</h2>
          <p>
            The backend contract stays unchanged. The archived terminal is kept
            only as a reference while this workspace is completed natively in
            Next.js.
          </p>
          <a className="button primary" href={`/legacy-terminal.html#${view}`}>
            Open archived screen <ExternalLink size={15} />
          </a>
        </div>
      </section>
    </div>
  );
}
