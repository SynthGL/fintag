"use client";

import { useState } from "react";

const SEVERITY_COLORS: Record<string, string> = {
  CRITICAL: "text-red-400 bg-red-950/50 border-red-800",
  HIGH: "text-orange-400 bg-orange-950/50 border-orange-800",
  MEDIUM: "text-yellow-400 bg-yellow-950/50 border-yellow-800",
  LOW: "text-zinc-400 bg-zinc-800/50 border-zinc-700",
};

const RATIO_LABELS: Record<string, string> = {
  gross_margin: "Gross Margin",
  operating_margin: "Op. Margin",
  net_margin: "Net Margin",
  roa: "ROA",
  roe: "ROE",
  current_ratio: "Current Ratio",
  debt_to_equity: "D/E",
  debt_to_assets: "D/A",
  rd_intensity: "R&D Intensity",
  ar_turnover: "AR Turnover",
};

interface Company {
  cik: number;
  name: string;
  sic2: number;
}

interface Anomaly {
  company: string;
  cik: number;
  sic2: number;
  period: string;
  ratio: string;
  value: number;
  industry_median: number;
  iqr: number;
  z_score: number;
  severity: string;
}

const EXAMPLE_COMPANIES = [
  { name: "Apple", cik: 320193 },
  { name: "Tesla", cik: 1318605 },
  { name: "GameStop", cik: 1326380 },
  { name: "Palantir", cik: 1321655 },
];

export default function AnomalyPage() {
  const [searchQuery, setSearchQuery] = useState("");
  const [companies, setCompanies] = useState<Company[]>([]);
  const [anomalies, setAnomalies] = useState<Anomaly[]>([]);
  const [selectedCompany, setSelectedCompany] = useState<string | null>(null);
  const [selectedSic2, setSelectedSic2] = useState<number | null>(null);
  const [threshold, setThreshold] = useState(1.5);
  const [loading, setLoading] = useState(false);

  async function searchCompany(query?: string) {
    const q = query ?? searchQuery;
    if (!q.trim()) return;
    setLoading(true);
    if (query) setSearchQuery(query);
    try {
      const res = await fetch(`/api/anomaly/search?name=${encodeURIComponent(q)}`);
      const data = await res.json();
      setCompanies(data.results ?? []);
      setAnomalies([]);
      setSelectedCompany(null);
      // Auto-select if single result
      if (data.results?.length === 1) {
        await detectAnomalies(data.results[0].cik);
      }
    } finally {
      setLoading(false);
    }
  }

  async function detectAnomalies(cik: number) {
    setLoading(true);
    try {
      const res = await fetch(
        `/api/anomaly/detect?cik=${cik}&threshold=${threshold}`
      );
      const data = await res.json();
      setAnomalies(data.anomalies ?? []);
      setSelectedCompany(data.company);
      setSelectedSic2(data.sic2);
      setCompanies([]);
    } finally {
      setLoading(false);
    }
  }

  async function selectExample(cik: number) {
    setSearchQuery("");
    setCompanies([]);
    await detectAnomalies(cik);
  }

  return (
    <div className="max-w-5xl mx-auto px-6 py-12">
      <h1 className="text-3xl font-bold tracking-tight mb-1">FinAnomaly</h1>
      <p className="text-zinc-400 mb-8">
        Detect financial ratio outliers vs industry benchmarks (IQR-based)
      </p>

      <div className="flex flex-col gap-3 mb-6">
        <div className="flex gap-3">
          <input
            type="text"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && searchCompany()}
            placeholder="Search company name..."
            className="flex-1 px-4 py-2.5 rounded-lg bg-zinc-900 border border-zinc-700 text-white placeholder-zinc-500 focus:outline-none focus:border-amber-600 text-sm"
          />
          <div className="flex items-center gap-2 px-3 rounded-lg bg-zinc-900 border border-zinc-700">
            <label className="text-xs text-zinc-500">Threshold</label>
            <input
              type="number"
              value={threshold}
              onChange={(e) => setThreshold(parseFloat(e.target.value) || 1.5)}
              step={0.5}
              min={0.5}
              max={10}
              className="w-14 bg-transparent text-zinc-300 text-sm text-center focus:outline-none"
            />
            <span className="text-xs text-zinc-500">IQR</span>
          </div>
          <button
            onClick={() => searchCompany()}
            disabled={loading || !searchQuery.trim()}
            className="px-5 py-2.5 rounded-lg bg-amber-600 text-white font-medium text-sm hover:bg-amber-500 disabled:opacity-40 disabled:cursor-not-allowed transition-colors"
          >
            {loading ? "..." : "Search"}
          </button>
        </div>

        <div className="flex gap-2 flex-wrap">
          <span className="text-xs text-zinc-500 py-1">Try:</span>
          {EXAMPLE_COMPANIES.map((co) => (
            <button
              key={co.cik}
              onClick={() => selectExample(co.cik)}
              className="text-xs px-2.5 py-1 rounded-md bg-zinc-800 text-zinc-400 hover:bg-zinc-700 hover:text-white transition-colors"
            >
              {co.name}
            </button>
          ))}
        </div>
      </div>

      {/* Company search results */}
      {companies.length > 1 && (
        <div className="border border-zinc-800 rounded-xl overflow-hidden mb-6">
          <div className="bg-zinc-900/50 px-4 py-2 border-b border-zinc-800">
            <span className="text-sm text-zinc-400">
              {companies.length} companies found
            </span>
          </div>
          <div className="divide-y divide-zinc-800/50">
            {companies.map((co) => (
              <button
                key={co.cik}
                onClick={() => detectAnomalies(co.cik)}
                className="w-full flex items-center gap-4 px-4 py-3 hover:bg-zinc-900/50 transition-colors text-left"
              >
                <span className="text-sm text-white flex-1">{co.name}</span>
                <span className="text-xs text-zinc-500 font-mono">
                  CIK {co.cik}
                </span>
                <span className="text-xs text-zinc-600 font-mono">
                  SIC {co.sic2}
                </span>
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Anomaly results */}
      {selectedCompany && (
        <div className="border border-zinc-800 rounded-xl overflow-hidden">
          <div className="bg-zinc-900/50 px-4 py-3 border-b border-zinc-800 flex items-center justify-between">
            <div>
              <span className="text-sm font-medium text-white">
                {selectedCompany}
              </span>
              <span className="text-xs text-zinc-500 ml-3 font-mono">
                SIC {selectedSic2}
              </span>
            </div>
            <span className="text-xs text-zinc-500">
              {anomalies.length} anomalies at {threshold} IQR threshold
            </span>
          </div>

          {anomalies.length === 0 ? (
            <div className="px-4 py-8 text-center text-zinc-500 text-sm">
              No anomalies detected at this threshold. Try lowering it.
            </div>
          ) : (
            <div className="divide-y divide-zinc-800/50">
              {anomalies.slice(0, 30).map((a, i) => (
                <div key={i} className="flex items-center gap-3 px-4 py-2.5">
                  <span
                    className={`text-[10px] font-bold px-2 py-0.5 rounded border ${
                      SEVERITY_COLORS[a.severity] ?? SEVERITY_COLORS.LOW
                    }`}
                  >
                    {a.severity}
                  </span>
                  <span className="text-xs text-zinc-500 font-mono w-20">
                    {String(a.period).slice(0, 4)}-
                    {String(a.period).slice(4, 6)}
                  </span>
                  <span className="text-sm text-zinc-300 w-28">
                    {RATIO_LABELS[a.ratio] ?? a.ratio}
                  </span>
                  <span className="text-sm font-mono text-white w-20 text-right">
                    {a.value.toFixed(3)}
                  </span>
                  <span className="text-xs text-zinc-600 w-8 text-center">
                    vs
                  </span>
                  <span className="text-sm font-mono text-zinc-500 w-20 text-right">
                    {a.industry_median.toFixed(3)}
                  </span>
                  <div className="flex-1" />
                  <span
                    className={`text-xs font-mono font-bold ${
                      a.z_score > 0 ? "text-red-400" : "text-blue-400"
                    }`}
                  >
                    {a.z_score > 0 ? "+" : ""}
                    {a.z_score.toFixed(1)} IQR
                  </span>
                </div>
              ))}
              {anomalies.length > 30 && (
                <div className="px-4 py-2 text-xs text-zinc-600 text-center">
                  ...and {anomalies.length - 30} more
                </div>
              )}
            </div>
          )}
        </div>
      )}

      <div className="mt-12 border-t border-zinc-800 pt-8">
        <h3 className="text-sm font-medium text-zinc-500 uppercase tracking-wider mb-3">
          Methodology
        </h3>
        <div className="grid md:grid-cols-3 gap-4 text-sm text-zinc-400">
          <div className="p-4 rounded-lg bg-zinc-900/50 border border-zinc-800">
            <div className="font-medium text-white mb-1">Data</div>
            12 quarters (2022-2024) of SEC filings. 74,993 company-period
            records across 7,553 companies and 71 industries.
          </div>
          <div className="p-4 rounded-lg bg-zinc-900/50 border border-zinc-800">
            <div className="font-medium text-white mb-1">Ratios</div>
            10 financial ratios computed from 18 XBRL metrics with
            priority-based tag resolution (first match from canonical tags).
          </div>
          <div className="p-4 rounded-lg bg-zinc-900/50 border border-zinc-800">
            <div className="font-medium text-white mb-1">Detection</div>
            IQR-based scoring by 2-digit SIC code. More robust than
            std-based z-scores against fat-tailed financial data.
          </div>
        </div>
      </div>
    </div>
  );
}
