"use client";

import { useEffect, useState } from "react";
import { ExternalLink, X } from "lucide-react";
import {
  api,
  formatCompact,
  formatDate,
  formatPercent,
  formatPrice,
  Stock,
  stockClose,
  stockReturn,
} from "../api";
import { Metric, StatusMark } from "./shared";

export function DetailDrawer({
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
