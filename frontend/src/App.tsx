"use client";

import { useEffect, useState } from "react";
import {
  api,
  buildMonitorFromBatch,
  Health,
  MarketIntelligence,
  Meta,
  Monitor as MonitorData,
  Overview,
  StockSeriesBatch,
} from "./api";
import { AppShell } from "./components/AppShell";
import { nav, readMode, type Mode, type View } from "./components/shared";
import {
  ExplorerView,
  HealthView,
  MonitorView,
  OverviewView,
  WorkspaceView,
} from "./components/views";

const MONITOR_SERIES_LIMIT = 60;

function App() {
  const [mode, setMode] = useState<Mode>(readMode);
  const [view, setView] = useState<View>(() => {
    if (typeof window === "undefined") return "overview";
    const hash = window.location.hash.slice(1) as View;
    return nav.some((item) => item.id === hash) ? hash : "overview";
  });
  const [meta, setMeta] = useState<Meta | null>(null);
  const [overview, setOverview] = useState<Overview | null>(null);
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
      const [metaPayload, overviewPayload] = await Promise.all([
        api<Meta>("/meta"),
        api<Overview>("/market/overview"),
      ]);
      setMeta(metaPayload);
      setOverview(overviewPayload);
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
    let active = true;
    // One batch request replaces the legacy per-ticker OHLCV fan-out. The
    // session-capped limit keeps the payload small while still deriving an
    // equal-weight path across the universe.
    Promise.all([
      api<MarketIntelligence>("/market/intelligence"),
      api<StockSeriesBatch>(`/stocks/series?limit=${MONITOR_SERIES_LIMIT}`),
    ])
      .then(([intelligence, batch]) => {
        if (active) setMonitor(buildMonitorFromBatch(intelligence, batch));
      })
      .catch(() => {
        if (active) setMonitor(null);
      });
    return () => {
      active = false;
    };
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
      <ExplorerView onSelect={setDrawerTicker} />
    ) : view === "health" ? (
      <HealthView health={health} />
    ) : (
      <WorkspaceView view={view} />
    );

  return (
    <AppShell
      mode={mode}
      view={view}
      title={title}
      meta={meta}
      loading={loading}
      hasOverview={Boolean(overview)}
      error={error}
      mobileNav={mobileNav}
      paletteOpen={paletteOpen}
      drawerTicker={drawerTicker}
      content={content}
      setMode={setMode}
      setMobileNav={setMobileNav}
      setPaletteOpen={setPaletteOpen}
      setDrawerTicker={setDrawerTicker}
      selectView={selectView}
      loadData={loadData}
    />
  );
}

export default App;
