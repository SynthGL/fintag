"use client";

import { useState, useEffect, Suspense } from "react";
import { useSearchParams } from "next/navigation";

const STMT_OPTIONS = [
  { value: "IS", label: "Income Statement" },
  { value: "BS", label: "Balance Sheet" },
  { value: "CF", label: "Cash Flow" },
  { value: "EQ", label: "Stockholders' Equity" },
  { value: "CI", label: "Comprehensive Income" },
];

const EXAMPLES = [
  "Research and development expenses",
  "Accounts receivable, net",
  "Total stockholders equity",
  "Cash and cash equivalents",
  "Cost of goods sold",
  "Deferred revenue, current",
  "Operating lease right-of-use assets",
  "Goodwill",
];

interface Prediction {
  tag: string;
  score: number;
  method: string;
  balance?: "credit" | "debit" | "none";
  type?: string;
  measure?: string;
  period_type?: "instant" | "duration";
}

function BalanceBadge({ value }: { value?: string }) {
  if (!value) return null;
  const colors: Record<string, string> = {
    credit: "bg-emerald-900/60 text-emerald-300 border-emerald-700/50",
    debit: "bg-red-900/60 text-red-300 border-red-700/50",
    none: "bg-zinc-800 text-zinc-400 border-zinc-700/50",
  };
  return (
    <span
      className={`inline-flex items-center px-1.5 py-0.5 rounded text-[10px] font-medium border ${colors[value] ?? colors.none}`}
    >
      {value}
    </span>
  );
}

function TypeBadge({ value }: { value?: string }) {
  if (!value) return null;
  return (
    <span className="inline-flex items-center px-1.5 py-0.5 rounded text-[10px] font-medium bg-blue-900/60 text-blue-300 border border-blue-700/50">
      {value}
    </span>
  );
}

function MeasureBadge({ value }: { value?: string }) {
  if (!value) return null;
  const label = value === "USD_per_share" ? "USD/share" : value;
  return (
    <span className="inline-flex items-center px-1.5 py-0.5 rounded text-[10px] font-medium bg-purple-900/60 text-purple-300 border border-purple-700/50">
      {label}
    </span>
  );
}

function PeriodBadge({ value }: { value?: string }) {
  if (!value) return null;
  return (
    <span className="inline-flex items-center px-1.5 py-0.5 rounded text-[10px] font-medium bg-amber-900/60 text-amber-300 border border-amber-700/50">
      {value}
    </span>
  );
}

function FinTagContent() {
  const searchParams = useSearchParams();
  const [lineItem, setLineItem] = useState("");
  const [stmt, setStmt] = useState("IS");
  const [predictions, setPredictions] = useState<Prediction[]>([]);
  const [loading, setLoading] = useState(false);

  async function predict(line?: string) {
    const query = line ?? lineItem;
    if (!query.trim()) return;
    setLoading(true);
    if (line) setLineItem(line);
    try {
      const res = await fetch(
        `/api/fintag?line=${encodeURIComponent(query)}&topK=10`
      );
      const data = await res.json();
      setPredictions(data.predictions ?? []);
    } finally {
      setLoading(false);
    }
  }

  // Support ?q= for cross-tool linking (e.g., from Validator)
  useEffect(() => {
    const q = searchParams.get("q");
    if (q) {
      predict(q);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return (
    <div className="max-w-4xl mx-auto px-6 py-12">
      <h1 className="text-3xl font-bold tracking-tight mb-1">FinTag</h1>
      <p className="text-zinc-400 mb-8">
        Multi-task XBRL annotator - predict tag + balance + type + measure +
        period type from financial line items
      </p>

      <div className="flex flex-col gap-3 mb-6">
        <div className="flex gap-3">
          <input
            type="text"
            value={lineItem}
            onChange={(e) => setLineItem(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && predict()}
            placeholder="Enter a financial line item..."
            className="flex-1 px-4 py-2.5 rounded-lg bg-zinc-900 border border-zinc-700 text-white placeholder-zinc-500 focus:outline-none focus:border-emerald-600 font-mono text-sm"
          />
          <select
            value={stmt}
            onChange={(e) => setStmt(e.target.value)}
            className="px-3 py-2.5 rounded-lg bg-zinc-900 border border-zinc-700 text-zinc-300 text-sm"
          >
            {STMT_OPTIONS.map((o) => (
              <option key={o.value} value={o.value}>
                {o.label}
              </option>
            ))}
          </select>
          <button
            onClick={() => predict()}
            disabled={loading || !lineItem.trim()}
            className="px-5 py-2.5 rounded-lg bg-emerald-600 text-white font-medium text-sm hover:bg-emerald-500 disabled:opacity-40 disabled:cursor-not-allowed transition-colors"
          >
            {loading ? "..." : "Predict"}
          </button>
        </div>

        <div className="flex gap-2 flex-wrap">
          <span className="text-xs text-zinc-500 py-1">Try:</span>
          {EXAMPLES.map((ex) => (
            <button
              key={ex}
              onClick={() => predict(ex)}
              className="text-xs px-2.5 py-1 rounded-md bg-zinc-800 text-zinc-400 hover:bg-zinc-700 hover:text-white transition-colors"
            >
              {ex}
            </button>
          ))}
        </div>
      </div>

      {predictions.length > 0 && (
        <div className="border border-zinc-800 rounded-xl overflow-hidden">
          <div className="bg-zinc-900/50 px-4 py-2 border-b border-zinc-800">
            <span className="text-sm text-zinc-400">
              Top predictions for{" "}
              <span className="text-white font-mono">
                &quot;{lineItem}&quot;
              </span>
            </span>
          </div>
          <div className="divide-y divide-zinc-800/50">
            {predictions.map((p, i) => (
              <div
                key={p.tag}
                className={`flex items-center gap-4 px-4 py-3 ${
                  i === 0 ? "bg-emerald-950/20" : ""
                }`}
              >
                <span className="text-zinc-600 text-sm font-mono w-6">
                  {i + 1}.
                </span>
                <div className="flex-1 min-w-0">
                  <div className="font-mono text-sm text-white truncate">
                    {p.tag}
                  </div>
                  <div className="flex gap-1.5 mt-1 flex-wrap">
                    <BalanceBadge value={p.balance} />
                    <TypeBadge value={p.type} />
                    <MeasureBadge value={p.measure} />
                    <PeriodBadge value={p.period_type} />
                  </div>
                </div>
                <div className="flex items-center gap-3 shrink-0">
                  <div className="w-24 h-1.5 bg-zinc-800 rounded-full overflow-hidden">
                    <div
                      className="h-full bg-emerald-500 rounded-full"
                      style={{ width: `${p.score * 100}%` }}
                    />
                  </div>
                  <span className="text-zinc-500 text-xs font-mono w-12 text-right">
                    {(p.score * 100).toFixed(1)}%
                  </span>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Attribute legend */}
      {predictions.length > 0 && (
        <div className="mt-4 flex gap-4 flex-wrap text-[11px] text-zinc-500">
          <span>
            <span className="inline-block w-2 h-2 rounded-full bg-emerald-500 mr-1" />
            credit
            <span className="mx-1">/</span>
            <span className="inline-block w-2 h-2 rounded-full bg-red-500 mr-1" />
            debit = Balance
          </span>
          <span>
            <span className="inline-block w-2 h-2 rounded-full bg-blue-500 mr-1" />
            Type
          </span>
          <span>
            <span className="inline-block w-2 h-2 rounded-full bg-purple-500 mr-1" />
            Measure
          </span>
          <span>
            <span className="inline-block w-2 h-2 rounded-full bg-amber-500 mr-1" />
            Period Type
          </span>
        </div>
      )}

      <div className="mt-12 border-t border-zinc-800 pt-8">
        <h3 className="text-sm font-medium text-zinc-500 uppercase tracking-wider mb-3">
          How it works
        </h3>
        <div className="grid md:grid-cols-3 gap-4 text-sm text-zinc-400">
          <div className="p-4 rounded-lg bg-zinc-900/50 border border-zinc-800">
            <div className="font-medium text-white mb-1">1. Extract</div>
            44M rows from 68 SEC quarterly datasets + tag.txt for balance,
            type, and period metadata. Filtered to 1.94M unique triples with
            5 structured attributes per example.
          </div>
          <div className="p-4 rounded-lg bg-zinc-900/50 border border-zinc-800">
            <div className="font-medium text-white mb-1">2. Train</div>
            QLoRA fine-tune of Qwen3-4B on multi-task JSON output. Predicts
            tag + balance + type + measure + period_type simultaneously.
            LoRA r=32 for structured output capacity.
          </div>
          <div className="p-4 rounded-lg bg-zinc-900/50 border border-zinc-800">
            <div className="font-medium text-white mb-1">3. Annotate</div>
            ML model predicts 5 attributes. Rule engines add sign, scale,
            format, and fact value. Cross-validation confirms attributes match
            the SEC tag registry.
          </div>
        </div>
      </div>
    </div>
  );
}

export default function FinTagPage() {
  return (
    <Suspense>
      <FinTagContent />
    </Suspense>
  );
}
