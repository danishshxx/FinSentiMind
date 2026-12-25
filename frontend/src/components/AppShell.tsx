"use client";

import type { Dispatch, ReactNode, SetStateAction } from "react";
import {
  ChevronRight,
  Command,
  ExternalLink,
  Menu,
  Moon,
  Search,
  Sun,
} from "lucide-react";
import { formatDate, Meta } from "../api";
import { DetailDrawer } from "./DetailDrawer";
import { nav, StatusMark, type Mode, type View } from "./shared";

type AppShellProps = {
  mode: Mode;
  view: View;
  title: string;
  meta: Meta | null;
  loading: boolean;
  hasOverview: boolean;
  error: string | null;
  mobileNav: boolean;
  paletteOpen: boolean;
  drawerTicker: string | null;
  content: ReactNode;
  setMode: Dispatch<SetStateAction<Mode>>;
  setMobileNav: Dispatch<SetStateAction<boolean>>;
  setPaletteOpen: Dispatch<SetStateAction<boolean>>;
  setDrawerTicker: Dispatch<SetStateAction<string | null>>;
  selectView: (next: View) => void;
  loadData: () => Promise<void>;
};

export function AppShell({
  mode,
  view,
  title,
  meta,
  loading,
  hasOverview,
  error,
  mobileNav,
  paletteOpen,
  drawerTicker,
  content,
  setMode,
  setMobileNav,
  setPaletteOpen,
  setDrawerTicker,
  selectView,
  loadData,
}: AppShellProps) {
  return (
    <div className={`app-shell ${mode}`}>
      <aside className={`sidebar ${mobileNav ? "open" : ""}`}>
        <div className="brand">
          <img
            className="brand-logo"
            src="/finsentimind-logo.svg"
            alt="FinSentiMind Equity Research"
          />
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
          {loading && !hasOverview ? (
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
