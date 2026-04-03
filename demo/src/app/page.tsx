import Link from "next/link";

export default function Home() {
  return (
    <div className="max-w-4xl mx-auto px-6 py-20">
      <h1 className="text-4xl font-bold tracking-tight mb-2">
        SynthGL Hackathon
      </h1>
      <p className="text-zinc-400 text-lg mb-12">
        AI-powered financial data tools built on 44M SEC filing records from 16,647 public companies
      </p>

      <div className="grid md:grid-cols-3 gap-6">
        <Link
          href="/fintag"
          className="group block p-6 rounded-xl border border-zinc-800 bg-zinc-900/50 hover:border-emerald-600/50 hover:bg-zinc-900 transition-all"
        >
          <div className="text-emerald-500 font-mono text-sm mb-2">01</div>
          <h2 className="text-xl font-semibold mb-2 group-hover:text-emerald-400 transition-colors">
            FinTag
          </h2>
          <p className="text-zinc-400 text-sm leading-relaxed">
            XBRL tag classifier. Enter a financial line item and get the most
            likely US-GAAP tag. Trained on 1.75M label-tag pairs from 16,647
            filers across 68 quarterly SEC datasets.
          </p>
          <div className="mt-4 flex gap-2">
            <span className="text-xs px-2 py-0.5 rounded-full bg-emerald-950 text-emerald-400 border border-emerald-800">
              1,000 tags
            </span>
            <span className="text-xs px-2 py-0.5 rounded-full bg-zinc-800 text-zinc-400">
              fuzzy + model
            </span>
          </div>
        </Link>

        <Link
          href="/anomaly"
          className="group block p-6 rounded-xl border border-zinc-800 bg-zinc-900/50 hover:border-amber-600/50 hover:bg-zinc-900 transition-all"
        >
          <div className="text-amber-500 font-mono text-sm mb-2">02</div>
          <h2 className="text-xl font-semibold mb-2 group-hover:text-amber-400 transition-colors">
            FinAnomaly
          </h2>
          <p className="text-zinc-400 text-sm leading-relaxed">
            Financial ratio anomaly detector. Compare any SEC filer against
            industry benchmarks using IQR-based z-scores across 10 ratios.
          </p>
          <div className="mt-4 flex gap-2">
            <span className="text-xs px-2 py-0.5 rounded-full bg-amber-950 text-amber-400 border border-amber-800">
              74,993 records
            </span>
            <span className="text-xs px-2 py-0.5 rounded-full bg-zinc-800 text-zinc-400">
              7,553 companies
            </span>
          </div>
        </Link>

        <Link
          href="/validator"
          className="group block p-6 rounded-xl border border-zinc-800 bg-zinc-900/50 hover:border-rose-600/50 hover:bg-zinc-900 transition-all"
        >
          <div className="text-rose-500 font-mono text-sm mb-2">03</div>
          <h2 className="text-xl font-semibold mb-2 group-hover:text-rose-400 transition-colors">
            Validator
          </h2>
          <p className="text-zinc-400 text-sm leading-relaxed">
            Pre-submission XBRL error catcher. Scans a draft filing for likely
            mis-tagged line items using AI-powered tag prediction and peer
            industry benchmarks.
          </p>
          <div className="mt-4 flex gap-2">
            <span className="text-xs px-2 py-0.5 rounded-full bg-rose-950 text-rose-400 border border-rose-800">
              pre-flight check
            </span>
            <span className="text-xs px-2 py-0.5 rounded-full bg-zinc-800 text-zinc-400">
              baseline + model
            </span>
          </div>
        </Link>
      </div>

      <div className="mt-16 border-t border-zinc-800 pt-8">
        <h3 className="text-sm font-medium text-zinc-500 uppercase tracking-wider mb-4">
          Data Pipeline
        </h3>
        <div className="flex items-center gap-3 text-sm text-zinc-400 font-mono flex-wrap">
          <span>68 SEC zips</span>
          <span className="text-zinc-600">-&gt;</span>
          <span>16,647 filers</span>
          <span className="text-zinc-600">-&gt;</span>
          <span>44M rows</span>
          <span className="text-zinc-600">-&gt;</span>
          <span>1.75M SFT pairs</span>
          <span className="text-zinc-600">-&gt;</span>
          <span>QLoRA Qwen3-4B</span>
        </div>
      </div>
    </div>
  );
}
