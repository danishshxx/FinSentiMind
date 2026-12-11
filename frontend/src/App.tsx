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
} from "./api";

type Mode = "terminal" | "editorial";
type View =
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

const nav: Array<{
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

function readMode(): Mode {
  if (typeof window === "undefined") return "terminal";
  return window.localStorage.getItem("fsm.mode") === "editorial"
    ? "editorial"
    : "terminal";
}

function stateTone(state: string | null | undefined): DataState {
  const value = String(state ?? "UNAVAILABLE").toUpperCase();
  if (
    ["PASS", "WARN", "FAIL", "STALE", "NOT_VALIDATED", "NULL"].includes(value)
  )
    return value as DataState;
  return "UNAVAILABLE";
}

function StatusMark({ state, label }: { state: string; label?: string }) {
  const tone = stateTone(state).toLowerCase().replace("_", "-");
  return (
    <span className={`status-mark ${tone}`}>
      <span className="status-dot" />
      {label ?? stateTone(state)}
    </span>
  );
}

function Sparkline({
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

function Metric({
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

function SectionHeader({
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

function StockTable({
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

function OverviewView({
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

function MonitorView({ monitor }: { monitor: MonitorData | null }) {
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

function ExplorerView({
  stocks,
  onSelect,
}: {
  stocks: Stock[];
  onSelect: (ticker: string) => void;
}) {
  const [query, setQuery] = useState("");
  const filtered = useMemo(
    () =>
      stocks
        .filter((stock) =>
          stockTicker(stock).includes(query.trim().toUpperCase()),
        )
        .slice(0, 100),
    [query, stocks],
  );
  return (
    <div className="view-stack">
      <SectionHeader
        eyebrow="Stock explorer · latest local session"
        title="Find a ticker without losing the snapshot date"
        description="Search the available universe, then open the historical detail drawer for one security."
      />
      <div className="toolbar">
        <label className="search-field">
          <Search size={17} aria-hidden="true" />
          <span className="sr-only">Search ticker</span>
          <input
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder="Search ticker"
          />
        </label>
        <span className="toolbar-count">
          {filtered.length} shown · {stocks.length} available
        </span>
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
              {filtered.map((stock) => {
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

function HealthView({ health }: { health: Health | null }) {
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

function WorkspaceView({ view }: { view: View }) {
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

function DetailDrawer({
  ticker,
  onClose,
}: {
  ticker: string | null;
  onClose: () => void;
}) {
  const [stock, setStock] = useState<Stock | null>(null);
  const [loading, setLoading] = useState(false);
  useEffect(() => {
    if (!ticker) return;
    setLoading(true);
    api<Stock>(`/stocks/${encodeURIComponent(ticker)}`)
      .then(setStock)
      .catch(() => setStock(null))
      .finally(() => setLoading(false));
  }, [ticker]);
  if (!ticker) return null;
  const change = stock ? stockReturn(stock) : null;
  return (
    <div className="drawer-backdrop" onClick={onClose}>
      <aside
        className="detail-drawer"
        role="dialog"
        aria-modal="true"
        aria-labelledby="detail-title"
        onClick={(event) => event.stopPropagation()}
      >
        <div className="drawer-header">
          <div>
            <p className="eyebrow">IDX · local snapshot</p>
            <h2 id="detail-title">{ticker}</h2>
            <p className="muted">
              {stock?.company_name ?? "Company name unavailable"}
            </p>
          </div>
          <button
            className="icon-button"
            onClick={onClose}
            aria-label="Close stock detail"
          >
            <X size={18} />
          </button>
        </div>
        {loading ? (
          <div className="loading-block">Loading historical detail</div>
        ) : (
          <>
            <div className="detail-quote">
              <Metric
                label="Last close"
                value={formatPrice(stockClose(stock ?? {}))}
                detail={change === null ? "NULL" : formatPercent(change)}
                tone={
                  change && change > 0
                    ? "positive"
                    : change && change < 0
                      ? "negative"
                      : "muted"
                }
              />
              <Metric
                label="Volume"
                value={formatCompact(stock?.volume)}
                detail="Latest session"
              />
              <Metric
                label="News"
                value={String(stock?.news_count ?? "—")}
                detail="Matched rows"
              />
            </div>
            <section className="panel inset">
              <div className="panel-heading">
                <h2>Data quality</h2>
                <StatusMark state="PASS" label="Local" />
              </div>
              <dl className="definition-list">
                <div>
                  <dt>Last date</dt>
                  <dd>{formatDate(stock?.last_date)}</dd>
                </div>
                <div>
                  <dt>Sentiment</dt>
                  <dd>
                    {stock?.news_count
                      ? formatPrice(stock?.sentiment_mean)
                      : "NULL — no linked news"}
                  </dd>
                </div>
                <div>
                  <dt>Boundary</dt>
                  <dd>Read-only historical context</dd>
                </div>
              </dl>
            </section>
            <a className="text-link" href={`/legacy-terminal.html#explorer`}>
              Open archived stock drawer <ExternalLink size={14} />
            </a>
          </>
        )}
      </aside>
    </div>
  );
}

function App() {
  const [mode, setMode] = useState<Mode>(readMode);
  const [view, setView] = useState<View>(() => {
    if (typeof window === "undefined") return "overview";
    const hash = window.location.hash.slice(1) as View;
    return nav.some((item) => item.id === hash) ? hash : "overview";
  });
  const [meta, setMeta] = useState<Meta | null>(null);
  const [overview, setOverview] = useState<Overview | null>(null);
  const [stocks, setStocks] = useState<Stock[]>([]);
  const [monitor, setMonitor] = useState<MonitorData | null>(null);
  const [health, setHealth] = useState<Health | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [drawerTicker, setDrawerTicker] = useState<string | null>(null);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [mobileNav, setMobileNav] = useState(false);

  const loadData = async () => {
    setLoading(true);
    setError(null);
    try {
      const [metaPayload, overviewPayload, stocksPayload] = await Promise.all([
        api<Meta>("/meta"),
        api<Overview>("/market/overview"),
        api<{ items?: Stock[]; stocks?: Stock[] } | Stock[]>(
          "/stocks?sort=ticker&order=asc",
        ),
      ]);
      setMeta(metaPayload);
      setOverview(overviewPayload);
      setStocks(
        Array.isArray(stocksPayload)
          ? stocksPayload
          : (stocksPayload.items ?? stocksPayload.stocks ?? []),
      );
    } catch (caught) {
      setError(
        caught instanceof Error
          ? caught.message
          : "Unable to load the local snapshot",
      );
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadData();
  }, []);
  useEffect(() => {
    localStorage.setItem("fsm.mode", mode);
    document.documentElement.dataset.mode = mode;
  }, [mode]);
  useEffect(() => {
    if (view !== "monitor" || monitor) return;
    api<MonitorData>("/market/intelligence")
      .then(setMonitor)
      .catch(() => setMonitor(null));
  }, [view, monitor]);
  useEffect(() => {
    if (view !== "health" || health) return;
    api<Health>("/data/health")
      .then(setHealth)
      .catch(() => setHealth(null));
  }, [view, health]);
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        setPaletteOpen(true);
      }
      if (event.key === "Escape") {
        setPaletteOpen(false);
        setDrawerTicker(null);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);
  useEffect(() => {
    window.history.replaceState(null, "", `#${view}`);
  }, [view]);

  const selectView = (next: View) => {
    setView(next);
    setMobileNav(false);
  };
  const title =
    nav.find((item) => item.id === view)?.label ?? "Market overview";
  const content =
    view === "overview" ? (
      <OverviewView
        overview={overview}
        meta={meta}
        onRefresh={loadData}
        onSelect={setDrawerTicker}
      />
    ) : view === "monitor" ? (
      <MonitorView monitor={monitor} />
    ) : view === "explorer" ? (
      <ExplorerView stocks={stocks} onSelect={setDrawerTicker} />
    ) : view === "health" ? (
      <HealthView health={health} />
    ) : (
      <WorkspaceView view={view} />
    );

  return (
    <div className={`app-shell ${mode}`}>
      <aside className={`sidebar ${mobileNav ? "open" : ""}`}>
        <div className="brand">
          <span className="brand-mark">FS</span>
          <span>
            <strong>FinSentiMind</strong>
            <small>Research workstation</small>
          </span>
        </div>
        <div className="sidebar-label">Workspace</div>
        <nav>
          {nav.map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              className={view === id ? "active" : ""}
              onClick={() => selectView(id)}
            >
              <Icon size={17} aria-hidden="true" />
              <span>{label}</span>
            </button>
          ))}
        </nav>
        <div className="sidebar-bottom">
          <div className="source-status">
            <StatusMark
              state={loading ? "STALE" : error ? "FAIL" : "PASS"}
              label={
                loading
                  ? "Loading snapshot"
                  : error
                    ? "API unavailable"
                    : "Local dataset ready"
              }
            />
            <span>{formatDate(meta?.latest_date)}</span>
          </div>
          <p>
            Read-only historical research
            <br />
            No live feed · No advice
          </p>
          <a href="/legacy-terminal.html">
            Archive terminal <ChevronRight size={14} />
          </a>
        </div>
      </aside>
      <main className="main-shell">
        <header className="topbar">
          <button
            className="mobile-menu icon-button"
            onClick={() => setMobileNav((open) => !open)}
            aria-label="Open navigation"
          >
            <Menu size={19} />
          </button>
          <div className="breadcrumb">
            <span>FIN</span>
            <ChevronRight size={14} />
            <strong>{title}</strong>
          </div>
          <button
            className="command-trigger"
            onClick={() => setPaletteOpen(true)}
          >
            <Search size={16} />
            <span>Search ticker or jump to</span>
            <kbd>Ctrl K</kbd>
          </button>
          <div className="topbar-actions">
            <span className="readonly-badge">Read-only</span>
            <button
              className="mode-toggle"
              onClick={() =>
                setMode(mode === "terminal" ? "editorial" : "terminal")
              }
              aria-label={`Switch to ${mode === "terminal" ? "editorial" : "terminal"} mode`}
            >
              {mode === "terminal" ? <Sun size={16} /> : <Moon size={16} />}
              <span>{mode === "terminal" ? "Editorial" : "Terminal"}</span>
            </button>
          </div>
        </header>
        <div className="snapshot-bar">
          <span>
            <span className="status-dot" /> Snapshot{" "}
            {formatDate(meta?.latest_date)}
          </span>
          <span>Dataset {String(meta?.dataset ?? "local")}</span>
          <span className="snapshot-boundary">
            Historical · not validated for trading
          </span>
        </div>
        <div className="content">
          {error && (
            <div className="error-banner">
              <StatusMark state="FAIL" label="API unavailable" />
              <span>{error}</span>
              <button onClick={loadData}>Retry</button>
            </div>
          )}
          {loading && !overview ? (
            <div className="loading-state">
              <div className="loading-line" />
              <div className="loading-line short" />
              <p>Loading local snapshot</p>
            </div>
          ) : (
            content
          )}
        </div>
        <footer>
          <span>FinSentiMind · local snapshot, read-only</span>
          <span>NOT_VALIDATED payloads stay outside trading use</span>
        </footer>
      </main>
      <DetailDrawer
        ticker={drawerTicker}
        onClose={() => setDrawerTicker(null)}
      />
      {paletteOpen && (
        <div className="palette-backdrop" onClick={() => setPaletteOpen(false)}>
          <div
            className="palette"
            role="dialog"
            aria-modal="true"
            aria-label="Command palette"
            onClick={(event) => event.stopPropagation()}
          >
            <div className="palette-input">
              <Command size={17} />
              <input
                autoFocus
                placeholder="Jump to a workspace"
                onKeyDown={(event) => {
                  if (event.key === "Escape") setPaletteOpen(false);
                }}
              />
            </div>
            {nav.map(({ id, label, icon: Icon }) => (
              <button
                key={id}
                onClick={() => {
                  selectView(id);
                  setPaletteOpen(false);
                }}
              >
                <Icon size={16} />
                <span>{label}</span>
                <ChevronRight size={14} />
              </button>
            ))}
            <a href="/legacy-terminal.html">
              <ExternalLink size={16} />
              <span>Open archived terminal</span>
              <ChevronRight size={14} />
            </a>
          </div>
        </div>
      )}
    </div>
  );
}

export default App;
