"use client";

import { useState, useRef } from "react";

// --- Constants ---

const SEVERITY_COLORS: Record<string, string> = {
  CRITICAL: "text-red-400 bg-red-950/50 border-red-800",
  HIGH: "text-orange-400 bg-orange-950/50 border-orange-800",
  MEDIUM: "text-yellow-400 bg-yellow-950/50 border-yellow-800",
  LOW: "text-zinc-400 bg-zinc-800/50 border-zinc-700",
  INFO: "text-blue-400 bg-blue-950/50 border-blue-800",
  PASS: "text-emerald-400 bg-emerald-950/50 border-emerald-800",
};

const SEVERITY_DOT: Record<string, string> = {
  CRITICAL: "bg-red-500",
  HIGH: "bg-orange-500",
  MEDIUM: "bg-yellow-500",
  LOW: "bg-zinc-500",
  INFO: "bg-blue-500",
  PASS: "bg-emerald-500",
};

const STMT_NAMES: Record<string, string> = {
  IS: "Income Statement",
  BS: "Balance Sheet",
  CF: "Cash Flow",
};

const STMT_COLORS: Record<string, string> = {
  IS: "bg-violet-900/60 text-violet-300 border-violet-700/50",
  BS: "bg-sky-900/60 text-sky-300 border-sky-700/50",
  CF: "bg-teal-900/60 text-teal-300 border-teal-700/50",
};

const EXAMPLE_COMPANIES = [
  { name: "Apple", cik: 320193 },
  { name: "Tesla", cik: 1318605 },
  { name: "GameStop", cik: 1326380 },
  { name: "Microsoft", cik: 789019 },
];

// --- Types ---

interface EdgarFiler {
  cik: number;
  name: string;
  sic: number;
  form: string;
  period: string;
  itemCount: number;
}

interface EdgarResult {
  lineItem: string;
  statementType: string;
  line: number;
  actualTag: string;
  predictedTag: string;
  confidence: number;
  severity: string;
  category: string;
  reason: string;
  topPredictions: { tag: string; score: number }[];
}

interface EdgarSummary {
  totalItems: number;
  discrepancies: number;
  interesting: number;
  matchRate: string;
  severityCounts: Record<string, number>;
}

interface EdgarLineItem {
  line: number;
  stmt: string;
  tag: string;
  plabel: string;
}

// --- Components ---

function ConfidenceBar({
  label,
  value,
  color,
}: {
  label: string;
  value: number;
  color: string;
}) {
  const pct = Math.round(value * 100);
  return (
    <div className="flex items-center gap-2">
      <span className="text-[10px] text-zinc-500 w-20 shrink-0">{label}</span>
      <div className="flex-1 h-2 bg-zinc-800 rounded-full overflow-hidden">
        <div
          className={`h-full rounded-full ${color}`}
          style={{ width: `${pct}%` }}
        />
      </div>
      <span className="text-[10px] font-mono text-zinc-400 w-8 text-right">
        {pct}%
      </span>
    </div>
  );
}

function TagLink({ tag }: { tag: string }) {
  return (
    <a
      href={`/fintag?q=${encodeURIComponent(tag)}`}
      target="_blank"
      rel="noopener noreferrer"
      className="font-mono text-xs hover:underline cursor-pointer break-all"
      title={`Look up ${tag} in FinTag`}
    >
      {tag}
    </a>
  );
}

function Shimmer() {
  return (
    <div className="space-y-3 animate-pulse">
      {[...Array(6)].map((_, i) => (
        <div key={i} className="border border-zinc-800 rounded-xl p-4">
          <div className="flex gap-3 items-center mb-3">
            <div className="h-5 w-16 bg-zinc-800 rounded" />
            <div className="h-5 flex-1 bg-zinc-800 rounded" />
            <div className="h-5 w-12 bg-zinc-800 rounded" />
          </div>
          <div className="grid grid-cols-2 gap-3">
            <div className="h-8 bg-zinc-800/50 rounded" />
            <div className="h-8 bg-zinc-800/50 rounded" />
          </div>
        </div>
      ))}
    </div>
  );
}

// --- Page ---

type ViewState = "search" | "filing" | "loading" | "results";

export default function ValidatorPage() {
  const [view, setView] = useState<ViewState>("search");
  const [searchQuery, setSearchQuery] = useState("");
  const [companies, setCompanies] = useState<EdgarFiler[]>([]);
  const [searchLoading, setSearchLoading] = useState(false);

  // Selected company + filing
  const [selectedFiler, setSelectedFiler] = useState<EdgarFiler | null>(null);
  const [filingItems, setFilingItems] = useState<EdgarLineItem[]>([]);
  const [stmtFilter, setStmtFilter] = useState<string>("ALL");

  // Validation results
  const [results, setResults] = useState<EdgarResult[]>([]);
  const [summary, setSummary] = useState<EdgarSummary | null>(null);
  const [severityFilter, setSeverityFilter] = useState<string>("ALL");
  const [passCollapsed, setPassCollapsed] = useState(true);

  const summaryRef = useRef<HTMLDivElement>(null);

  // --- Search ---

  async function searchCompany(query?: string) {
    const q = query ?? searchQuery;
    if (!q.trim()) return;
    setSearchLoading(true);
    if (query) setSearchQuery(query);
    try {
      const res = await fetch(
        `/api/validator/search?name=${encodeURIComponent(q)}`
      );
      const data = await res.json();
      setCompanies(data.results ?? []);
      // Auto-select if single result
      if (data.results?.length === 1) {
        await selectCompany(data.results[0]);
      }
    } finally {
      setSearchLoading(false);
    }
  }

  async function selectCompany(filer: EdgarFiler) {
    setSelectedFiler(filer);
    setCompanies([]);
    setSearchQuery("");
    setView("filing");

    // Load the filing data for display
    const res = await fetch(
      `/api/validator?cik=${filer.cik}`
    );
    const data = await res.json();
    // Build filing items from results (they have lineItem, statementType, actualTag, line)
    const items: EdgarLineItem[] = data.results.map((r: EdgarResult) => ({
      line: r.line,
      stmt: r.statementType,
      tag: r.actualTag,
      plabel: r.lineItem,
    }));
    setFilingItems(items);
  }

  async function selectExample(cik: number, name: string) {
    const filer: EdgarFiler = {
      cik,
      name,
      sic: 0,
      form: "",
      period: "",
      itemCount: 0,
    };
    setSearchQuery("");
    setCompanies([]);

    // Search to get full metadata
    const searchRes = await fetch(
      `/api/validator/search?name=${encodeURIComponent(name)}`
    );
    const searchData = await searchRes.json();
    const match = searchData.results?.find(
      (r: EdgarFiler) => r.cik === cik
    );
    await selectCompany(match ?? filer);
  }

  async function runValidation() {
    if (!selectedFiler) return;
    setView("loading");

    const res = await fetch(`/api/validator?cik=${selectedFiler.cik}`);
    const data = await res.json();
    setResults(data.results ?? []);
    setSummary(data.summary ?? null);
    setView("results");

    // Scroll to summary after render
    setTimeout(() => {
      summaryRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
    }, 100);
  }

  function resetToSearch() {
    setView("search");
    setSelectedFiler(null);
    setFilingItems([]);
    setResults([]);
    setSummary(null);
    setSeverityFilter("ALL");
    setStmtFilter("ALL");
    setPassCollapsed(true);
  }

  // Format period string (20250930 -> Sep 2025)
  function formatPeriod(period: string): string {
    if (!period || period.length < 6) return period;
    const year = period.slice(0, 4);
    const month = parseInt(period.slice(4, 6), 10);
    const months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    return `${months[month - 1] ?? ""} ${year}`;
  }

  // --- Filtered results ---

  const discrepancies = results.filter((r) => r.severity !== "PASS");
  const passed = results.filter((r) => r.severity === "PASS");

  const filteredDiscrepancies =
    severityFilter === "ALL"
      ? discrepancies
      : severityFilter === "INTERESTING"
        ? discrepancies.filter(
            (r) =>
              r.severity === "CRITICAL" ||
              r.severity === "HIGH" ||
              r.severity === "MEDIUM"
          )
        : discrepancies.filter((r) => r.severity === severityFilter);

  const filteredFiling =
    stmtFilter === "ALL"
      ? filingItems
      : filingItems.filter((item) => item.stmt === stmtFilter);

  // --- Render ---

  return (
    <div className="max-w-5xl mx-auto px-6 py-12">
      <div className="flex items-center justify-between mb-1">
        <h1 className="text-3xl font-bold tracking-tight">
          XBRL Pre-Submission Validator
        </h1>
        {view !== "search" && (
          <button
            onClick={resetToSearch}
            className="text-xs px-3 py-1.5 rounded-md bg-zinc-800 text-zinc-400 hover:bg-zinc-700 hover:text-white transition-colors"
          >
            Validate another company
          </button>
        )}
      </div>
      <p className="text-zinc-400 mb-8">
        Validate XBRL tags in real SEC filings against a 1,000-tag US-GAAP
        vocabulary
      </p>

      {/* ========== STATE 1: Search ========== */}
      {view === "search" && (
        <>
          <div className="flex flex-col gap-3 mb-6">
            <div className="flex gap-3">
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                onKeyDown={(e) => e.key === "Enter" && searchCompany()}
                placeholder="Search any public company..."
                className="flex-1 px-4 py-2.5 rounded-lg bg-zinc-900 border border-zinc-700 text-white placeholder-zinc-500 focus:outline-none focus:border-rose-600 text-sm"
              />
              <button
                onClick={() => searchCompany()}
                disabled={searchLoading || !searchQuery.trim()}
                className="px-5 py-2.5 rounded-lg bg-rose-600 text-white font-medium text-sm hover:bg-rose-500 disabled:opacity-40 disabled:cursor-not-allowed transition-colors"
              >
                {searchLoading ? "..." : "Search"}
              </button>
            </div>

            <div className="flex gap-2 flex-wrap">
              <span className="text-xs text-zinc-500 py-1">Try:</span>
              {EXAMPLE_COMPANIES.map((co) => (
                <button
                  key={co.cik}
                  onClick={() => selectExample(co.cik, co.name)}
                  className="text-xs px-2.5 py-1 rounded-md bg-zinc-800 text-zinc-400 hover:bg-zinc-700 hover:text-white transition-colors"
                >
                  {co.name}
                </button>
              ))}
            </div>
          </div>

          {/* Search results dropdown */}
          {companies.length > 1 && (
            <div className="border border-zinc-800 rounded-xl overflow-hidden mb-6">
              <div className="bg-zinc-900/50 px-4 py-2 border-b border-zinc-800">
                <span className="text-sm text-zinc-400">
                  {companies.length} companies found
                </span>
              </div>
              <div className="divide-y divide-zinc-800/50 max-h-80 overflow-y-auto">
                {companies.map((co) => (
                  <button
                    key={co.cik}
                    onClick={() => selectCompany(co)}
                    className="w-full flex items-center gap-4 px-4 py-3 hover:bg-zinc-900/50 transition-colors text-left"
                  >
                    <span className="text-sm text-white flex-1">
                      {co.name}
                    </span>
                    <span className="text-xs text-zinc-500 font-mono">
                      {co.form}
                    </span>
                    <span className="text-xs text-zinc-600 font-mono">
                      CIK {co.cik}
                    </span>
                    <span className="text-xs text-zinc-600">
                      {co.itemCount} items
                    </span>
                  </button>
                ))}
              </div>
            </div>
          )}

          {/* Empty state */}
          {companies.length === 0 && !searchLoading && (
            <div className="border border-zinc-800/50 border-dashed rounded-xl p-12 text-center">
              <div className="text-zinc-600 text-4xl mb-4">&#128269;</div>
              <div className="text-zinc-500 text-sm mb-2">
                Search for any SEC-filing company to validate their XBRL tags
              </div>
              <div className="text-zinc-600 text-xs">
                5,738 public companies from Q4 2025 SEC filings
              </div>
            </div>
          )}

          {/* Demo mode link */}
          <div className="mt-6 text-center">
            <button
              onClick={async () => {
                setSelectedFiler({
                  cik: 0,
                  name: "NovaTech Inc.",
                  sic: 0,
                  form: "10-K",
                  period: "20251231",
                  itemCount: 10,
                });
                // Load demo mode
                const res = await fetch("/api/validator");
                const data = await res.json();
                setResults(
                  data.results.map((r: Record<string, unknown>) => ({
                    lineItem: r.lineItem,
                    statementType: r.statementType,
                    line: 0,
                    actualTag: r.currentTag,
                    predictedTag: r.baseline
                      ? (r.baseline as Record<string, unknown>).topTag
                      : "",
                    confidence: r.baseline
                      ? (r.baseline as Record<string, unknown>).confidence
                      : 0,
                    severity: r.isError ? (r.severity as string) : "PASS",
                    category: r.isError ? "demo" : "exact_match",
                    reason: (r.reason as string) ?? "",
                    topPredictions: [],
                  }))
                );
                setSummary({
                  totalItems: data.summary.totalItems,
                  discrepancies: data.summary.errorsFound,
                  interesting: data.summary.errorsFound,
                  matchRate: (
                    ((data.summary.totalItems - data.summary.errorsFound) /
                      data.summary.totalItems) *
                    100
                  ).toFixed(1),
                  severityCounts: {},
                });
                setView("results");
              }}
              className="text-xs text-zinc-600 hover:text-zinc-400 transition-colors"
            >
              Or try the NovaTech demo filing &rarr;
            </button>
          </div>
        </>
      )}

      {/* ========== STATE 2: Filing display ========== */}
      {view === "filing" && selectedFiler && (
        <>
          <div className="border border-zinc-800 rounded-xl overflow-hidden mb-6">
            <div className="bg-zinc-900/50 px-4 py-3 border-b border-zinc-800 flex items-center justify-between">
              <div>
                <span className="text-sm font-medium text-white">
                  {selectedFiler.name}
                </span>
                <span className="text-xs text-zinc-500 ml-3 font-mono">
                  CIK {selectedFiler.cik}
                </span>
                {selectedFiler.form && (
                  <span className="text-xs text-zinc-500 ml-2">
                    {selectedFiler.form}
                  </span>
                )}
                {selectedFiler.period && (
                  <span className="text-xs text-zinc-500 ml-2">
                    {formatPeriod(selectedFiler.period)}
                  </span>
                )}
              </div>
              <span className="text-xs text-zinc-500 font-mono">
                {filingItems.length} line items
              </span>
            </div>

            {/* Statement filter tabs */}
            <div className="px-4 py-2 border-b border-zinc-800/50 flex gap-2">
              {["ALL", "IS", "BS", "CF"].map((s) => (
                <button
                  key={s}
                  onClick={() => setStmtFilter(s)}
                  className={`text-xs px-2.5 py-1 rounded-md transition-colors ${
                    stmtFilter === s
                      ? "bg-rose-900/50 text-rose-300 border border-rose-700/50"
                      : "bg-zinc-800 text-zinc-500 border border-transparent hover:text-zinc-300"
                  }`}
                >
                  {s === "ALL" ? "All" : STMT_NAMES[s] ?? s}
                </button>
              ))}
            </div>

            {filingItems.length > 0 ? (
              <div className="overflow-x-auto">
                <table className="w-full text-sm">
                  <thead>
                    <tr className="border-b border-zinc-800 text-left">
                      <th className="px-4 py-2 text-zinc-500 font-medium w-8">
                        #
                      </th>
                      <th className="px-4 py-2 text-zinc-500 font-medium">
                        Line Item
                      </th>
                      <th className="px-4 py-2 text-zinc-500 font-medium">
                        Stmt
                      </th>
                      <th className="px-4 py-2 text-zinc-500 font-medium">
                        XBRL Tag
                      </th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-zinc-800/50">
                    {filteredFiling.map((item, i) => (
                      <tr key={i} className="hover:bg-zinc-900/30">
                        <td className="px-4 py-2 text-zinc-600 font-mono text-xs">
                          {item.line}
                        </td>
                        <td className="px-4 py-2 text-zinc-300">
                          {item.plabel}
                        </td>
                        <td className="px-4 py-2">
                          <span
                            className={`text-[10px] px-1.5 py-0.5 rounded border ${
                              STMT_COLORS[item.stmt] ?? "bg-zinc-800 text-zinc-400"
                            }`}
                          >
                            {item.stmt}
                          </span>
                        </td>
                        <td className="px-4 py-2 font-mono text-xs text-zinc-400 max-w-xs break-all">
                          {item.tag}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <div className="px-4 py-12 text-center">
                <div className="animate-pulse text-zinc-600">
                  Loading filing...
                </div>
              </div>
            )}
          </div>

          <button
            onClick={runValidation}
            className="px-6 py-3 rounded-lg bg-rose-600 text-white font-medium text-sm hover:bg-rose-500 transition-colors w-full sm:w-auto"
          >
            Validate XBRL Tags
          </button>
        </>
      )}

      {/* ========== STATE 3: Loading ========== */}
      {view === "loading" && selectedFiler && (
        <div className="mb-6">
          <div className="border border-zinc-800 rounded-xl p-6 mb-6 bg-zinc-900/50">
            <div className="flex items-center gap-3 mb-2">
              <div className="h-4 w-4 border-2 border-rose-500 border-t-transparent rounded-full animate-spin" />
              <span className="text-sm text-white">
                Validating {selectedFiler.name}&apos;s XBRL tags...
              </span>
            </div>
            <p className="text-xs text-zinc-500 ml-7">
              Running bigram Dice similarity against 1,000-tag US-GAAP vocabulary
            </p>
          </div>
          <Shimmer />
        </div>
      )}

      {/* ========== STATE 4: Results ========== */}
      {view === "results" && summary && (
        <>
          {/* Summary bar (sticky) */}
          <div
            ref={summaryRef}
            className="border border-zinc-800 rounded-xl p-4 mb-6 bg-zinc-900/80 backdrop-blur-sm sticky top-4 z-10"
          >
            <div className="flex items-center justify-between mb-3">
              <div>
                <span className="text-lg font-semibold text-white">
                  {selectedFiler?.name}
                </span>
                {selectedFiler?.cik !== 0 && (
                  <span className="text-zinc-500 ml-3 text-sm">
                    {summary.matchRate}% match rate
                  </span>
                )}
              </div>
            </div>

            <div className="flex items-center gap-6 text-sm">
              <div className="flex items-center gap-2">
                <span className="text-zinc-500">Total:</span>
                <span className="text-white font-mono">
                  {summary.totalItems}
                </span>
              </div>
              <div className="flex items-center gap-2">
                <span className="text-zinc-500">Discrepancies:</span>
                <span className="text-rose-400 font-mono">
                  {summary.discrepancies}
                </span>
              </div>
              {summary.interesting > 0 && summary.interesting !== summary.discrepancies && (
                <div className="flex items-center gap-2">
                  <span className="text-zinc-500">Interesting:</span>
                  <span className="text-amber-400 font-mono">
                    {summary.interesting}
                  </span>
                </div>
              )}
              <div className="flex items-center gap-2">
                <span className="text-zinc-500">Passed:</span>
                <span className="text-emerald-400 font-mono">
                  {summary.severityCounts?.PASS ?? (summary.totalItems - summary.discrepancies)}
                </span>
              </div>
            </div>

            {/* Severity breakdown dots */}
            {summary.severityCounts && Object.keys(summary.severityCounts).length > 0 && (
              <div className="flex gap-3 mt-3 flex-wrap">
                {["CRITICAL", "HIGH", "MEDIUM", "LOW", "INFO"].map((sev) => {
                  const count = summary.severityCounts[sev];
                  if (!count) return null;
                  return (
                    <div key={sev} className="flex items-center gap-1.5">
                      <div
                        className={`w-2 h-2 rounded-full ${SEVERITY_DOT[sev]}`}
                      />
                      <span className="text-[11px] text-zinc-400">
                        {count} {sev.toLowerCase()}
                      </span>
                    </div>
                  );
                })}
              </div>
            )}
          </div>

          {/* Filter tabs */}
          <div className="flex gap-2 mb-4 flex-wrap">
            {[
              { key: "ALL", label: `All (${discrepancies.length})` },
              {
                key: "INTERESTING",
                label: `Interesting (${discrepancies.filter((r) => ["CRITICAL", "HIGH", "MEDIUM"].includes(r.severity)).length})`,
              },
              { key: "INFO", label: `Expected (${discrepancies.filter((r) => r.severity === "INFO" || r.severity === "LOW").length})` },
            ].map((tab) => (
              <button
                key={tab.key}
                onClick={() => setSeverityFilter(tab.key)}
                className={`text-xs px-3 py-1.5 rounded-md transition-colors ${
                  severityFilter === tab.key
                    ? "bg-rose-900/50 text-rose-300 border border-rose-700/50"
                    : "bg-zinc-800 text-zinc-500 border border-transparent hover:text-zinc-300"
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>

          {/* Discrepancy results */}
          {filteredDiscrepancies.length > 0 && (
            <div className="space-y-3 mb-8">
              <h3 className="text-sm font-medium text-zinc-500 uppercase tracking-wider">
                Discrepancies
              </h3>
              {filteredDiscrepancies.map((r, i) => (
                <div
                  key={i}
                  className="border border-zinc-800 rounded-xl overflow-hidden"
                >
                  <div className="px-4 py-3 bg-zinc-900/50 border-b border-zinc-800 flex items-center gap-3">
                    <span
                      className={`text-[10px] font-bold px-2 py-0.5 rounded border ${
                        SEVERITY_COLORS[r.severity] ?? SEVERITY_COLORS.LOW
                      }`}
                    >
                      {r.severity}
                    </span>
                    <span className="text-sm font-medium text-white flex-1 min-w-0 truncate">
                      {r.lineItem}
                    </span>
                    <span
                      className={`text-[10px] px-1.5 py-0.5 rounded border shrink-0 ${
                        STMT_COLORS[r.statementType] ?? "bg-zinc-800 text-zinc-400"
                      }`}
                    >
                      {STMT_NAMES[r.statementType] ?? r.statementType}
                    </span>
                  </div>
                  <div className="px-4 py-3 space-y-3">
                    {/* Tag comparison */}
                    <div className="grid grid-cols-2 gap-3">
                      <div>
                        <div className="text-[10px] text-zinc-600 mb-1">
                          Predicted (Baseline)
                        </div>
                        <div className="text-red-400 bg-red-950/20 px-2 py-1.5 rounded border border-red-900/30">
                          <TagLink tag={r.predictedTag} />
                        </div>
                      </div>
                      <div>
                        <div className="text-[10px] text-zinc-600 mb-1">
                          Actual (SEC Filing)
                        </div>
                        <div className="text-emerald-400 bg-emerald-950/20 px-2 py-1.5 rounded border border-emerald-900/30">
                          <TagLink tag={r.actualTag} />
                        </div>
                      </div>
                    </div>

                    {/* Reason */}
                    {r.reason && (
                      <p className="text-xs text-zinc-400 leading-relaxed">
                        {r.reason}
                      </p>
                    )}

                    {/* Category badge */}
                    <div className="flex items-center gap-2">
                      <span className="text-[10px] px-1.5 py-0.5 rounded bg-zinc-800 text-zinc-500 border border-zinc-700">
                        {r.category.replace(/_/g, " ")}
                      </span>
                    </div>

                    {/* Confidence bar */}
                    <div className="space-y-1.5 pt-1">
                      <ConfidenceBar
                        label="Baseline"
                        value={r.confidence}
                        color={
                          r.severity === "PASS"
                            ? "bg-emerald-500"
                            : "bg-zinc-500"
                        }
                      />
                    </div>

                    {/* Top predictions */}
                    {r.topPredictions.length > 1 && (
                      <div className="pt-1">
                        <div className="text-[10px] text-zinc-600 mb-1">
                          Other predictions
                        </div>
                        <div className="flex gap-2 flex-wrap">
                          {r.topPredictions.slice(1).map((p) => (
                            <span
                              key={p.tag}
                              className="text-[10px] font-mono text-zinc-500 bg-zinc-800/50 px-1.5 py-0.5 rounded"
                            >
                              {p.tag}{" "}
                              <span className="text-zinc-600">
                                ({(p.score * 100).toFixed(0)}%)
                              </span>
                            </span>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                </div>
              ))}
            </div>
          )}

          {/* Passed items (collapsible) */}
          {passed.length > 0 && (
            <div className="mb-8">
              <button
                onClick={() => setPassCollapsed(!passCollapsed)}
                className="flex items-center gap-2 text-sm font-medium text-zinc-500 uppercase tracking-wider mb-3 hover:text-zinc-300 transition-colors"
              >
                <span
                  className="text-xs transition-transform"
                  style={{
                    display: "inline-block",
                    transform: passCollapsed
                      ? "rotate(0deg)"
                      : "rotate(90deg)",
                  }}
                >
                  &#9654;
                </span>
                Passed ({passed.length} items)
              </button>
              {!passCollapsed && (
                <div className="border border-zinc-800 rounded-xl overflow-hidden divide-y divide-zinc-800/50">
                  {passed.map((r, i) => (
                    <div
                      key={i}
                      className="flex items-center gap-3 px-4 py-2.5"
                    >
                      <span className="text-emerald-500 text-xs">
                        &#10003;
                      </span>
                      <span className="text-sm text-zinc-300 flex-1 min-w-0 truncate">
                        {r.lineItem}
                      </span>
                      <span
                        className={`text-[10px] px-1.5 py-0.5 rounded border shrink-0 ${
                          STMT_COLORS[r.statementType] ?? "bg-zinc-800 text-zinc-400"
                        }`}
                      >
                        {r.statementType}
                      </span>
                      <a
                        href={`/fintag?q=${encodeURIComponent(r.actualTag)}`}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="font-mono text-xs text-zinc-500 max-w-xs truncate hover:text-zinc-300 hover:underline"
                      >
                        {r.actualTag}
                      </a>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </>
      )}

      {/* Methodology (always visible) */}
      <div className="mt-12 border-t border-zinc-800 pt-8">
        <h3 className="text-sm font-medium text-zinc-500 uppercase tracking-wider mb-3">
          How It Works
        </h3>
        <div className="grid md:grid-cols-3 gap-4 text-sm text-zinc-400">
          <div className="p-4 rounded-lg bg-zinc-900/50 border border-zinc-800">
            <div className="font-medium text-white mb-1">Baseline</div>
            Bigram Dice coefficient fuzzy matching against a 1,000-tag US-GAAP
            vocabulary. Fast but misses deprecated and semantically similar tags.
          </div>
          <div className="p-4 rounded-lg bg-zinc-900/50 border border-zinc-800">
            <div className="font-medium text-white mb-1">Fine-tuned Model</div>
            Qwen3-4B trained on 1.75M label-tag pairs from 16,647 filers across
            68 quarterly SEC datasets. Learns taxonomy relationships the baseline
            cannot.
          </div>
          <div className="p-4 rounded-lg bg-zinc-900/50 border border-zinc-800">
            <div className="font-medium text-white mb-1">Severity Tiers</div>
            CRITICAL: wrong concept. HIGH: taxonomy update (ASC 606/842).
            MEDIUM: granularity mismatch. INFO: expected CF pattern. PASS: exact
            match.
          </div>
        </div>
      </div>
    </div>
  );
}
