import { NextRequest, NextResponse } from "next/server";
import fs from "fs";
import path from "path";
import { predictTag } from "@/lib/fintag";
import { getEdgarFiling } from "@/lib/edgar";

// --- Types for the static demo mode ---

interface FilingItem {
  lineItem: string;
  statementType: string;
  currentTag: string;
  correctTag: string;
  value: number;
  isError: boolean;
}

interface FallbackResult {
  lineItem: string;
  statementType: string;
  currentTag: string;
  correctTag: string;
  isError: boolean;
  baseline: { topTag: string; confidence: number; matchesCorrect: boolean };
  fineTuned: { topTag: string; confidence: number; matchesCorrect: boolean };
  reason: string | null;
  ratioImpact: string | null;
  severity: string;
}

const DATA_DIR = path.resolve(process.cwd(), "public/data");

let filingCache: FilingItem[] | null = null;
let fallbackCache: FallbackResult[] | null = null;

function loadFiling(): FilingItem[] {
  if (!filingCache) {
    const raw = fs.readFileSync(path.join(DATA_DIR, "sample-filing.json"), "utf-8");
    filingCache = JSON.parse(raw);
  }
  return filingCache!;
}

function loadFallback(): FallbackResult[] {
  if (!fallbackCache) {
    const raw = fs.readFileSync(path.join(DATA_DIR, "validator-fallback.json"), "utf-8");
    fallbackCache = JSON.parse(raw);
  }
  return fallbackCache!;
}

// --- Severity classification for EDGAR validation ---

function getCommonWords(tag: string): Set<string> {
  // Split CamelCase into words
  const words = tag.replace(/([A-Z])/g, " $1").trim().toLowerCase().split(/\s+/);
  // Filter out noise words
  const noise = new Set(["and", "or", "of", "the", "in", "for", "to", "a", "an", "net", "total"]);
  return new Set(words.filter((w) => w.length > 2 && !noise.has(w)));
}

function classifyDiscrepancy(
  actualTag: string,
  predictedTag: string,
  confidence: number,
  topPredictions: { tag: string; score: number }[],
  stmt: string
): { severity: string; category: string; reason: string } {
  // Exact match
  if (predictedTag === actualTag) {
    return { severity: "PASS", category: "exact_match", reason: "Baseline correctly predicted the tag" };
  }

  // Check if actual appears in top-3
  const inTop3 = topPredictions.slice(0, 3).some((p) => p.tag === actualTag);
  if (inTop3) {
    return {
      severity: "LOW",
      category: "in_top3",
      reason: `Actual tag appears in top-3 predictions (top-1: ${predictedTag})`,
    };
  }

  // CF IncreaseDecreaseIn pattern
  if (stmt === "CF" && actualTag.startsWith("IncreaseDecreaseIn")) {
    const baseTag = actualTag.replace("IncreaseDecreaseIn", "");
    return {
      severity: "INFO",
      category: "cf_pattern",
      reason: `Cash flow items use IncreaseDecreaseIn* prefix (base concept: ${baseTag})`,
    };
  }

  // Check tag containment (one contains the other) - granularity mismatch
  const actualLower = actualTag.toLowerCase();
  const predictedLower = predictedTag.toLowerCase();
  if (actualLower.includes(predictedLower) || predictedLower.includes(actualLower)) {
    // Current/Noncurrent suffix difference
    const granularitySuffixes = ["current", "noncurrent", "net", "gross"];
    const isGranularity = granularitySuffixes.some(
      (s) => actualLower.endsWith(s) !== predictedLower.endsWith(s)
    );
    if (isGranularity) {
      return {
        severity: "MEDIUM",
        category: "granularity",
        reason: `Granularity mismatch: predicted ${predictedTag} vs actual ${actualTag} (Current/Noncurrent/Net suffix)`,
      };
    }
    return {
      severity: "LOW",
      category: "substring",
      reason: `Tags are related (one contains the other)`,
    };
  }

  // Check for shared words between tags
  const actualWords = getCommonWords(actualTag);
  const predictedWords = getCommonWords(predictedTag);
  let shared = 0;
  for (const w of actualWords) {
    if (predictedWords.has(w)) shared++;
  }
  const totalWords = Math.max(actualWords.size, predictedWords.size, 1);
  const wordOverlap = shared / totalWords;

  // High confidence + no word overlap = wrong concept entirely
  if (confidence > 0.5 && wordOverlap === 0) {
    return {
      severity: "CRITICAL",
      category: "wrong_concept",
      reason: `Completely different concept: baseline predicts ${predictedTag} with ${(confidence * 100).toFixed(0)}% confidence, but actual is ${actualTag}`,
    };
  }

  // Modern taxonomy update (ASC 606/842 pattern)
  const modernPrefixes = [
    "RevenueFromContractWithCustomer",
    "ContractWithCustomerLiability",
    "ContractWithCustomerAsset",
    "OperatingLeaseRightOfUse",
    "OperatingLeaseLiability",
    "FinanceLease",
  ];
  const isModernTag = modernPrefixes.some((p) => actualTag.startsWith(p));
  if (isModernTag && wordOverlap < 0.5) {
    return {
      severity: "HIGH",
      category: "taxonomy_update",
      reason: `Modern ASC 606/842 tag (${actualTag}) - baseline predicted legacy equivalent (${predictedTag})`,
    };
  }

  // Default: some word overlap but not matching
  if (wordOverlap > 0.3) {
    return {
      severity: "MEDIUM",
      category: "related",
      reason: `Related but different tags (${(wordOverlap * 100).toFixed(0)}% word overlap)`,
    };
  }

  return {
    severity: "HIGH",
    category: "mismatch",
    reason: `Baseline predicts ${predictedTag} (${(confidence * 100).toFixed(0)}% confidence) but actual is ${actualTag}`,
  };
}

// --- Severity ordering ---

const SEVERITY_ORDER: Record<string, number> = {
  CRITICAL: 0,
  HIGH: 1,
  MEDIUM: 2,
  LOW: 3,
  INFO: 4,
  PASS: 5,
};

// --- Route handler ---

export async function GET(req: NextRequest) {
  const cikParam = req.nextUrl.searchParams.get("cik");

  // EDGAR mode: validate a real filing
  if (cikParam) {
    const cik = parseInt(cikParam, 10);
    if (isNaN(cik)) {
      return NextResponse.json({ error: "Invalid CIK" }, { status: 400 });
    }

    const filing = getEdgarFiling(cik);
    if (filing.length === 0) {
      return NextResponse.json({ error: "Filing not found" }, { status: 404 });
    }

    const results = filing.map((item) => {
      const predictions = predictTag(item.plabel, 5);
      const topPrediction = predictions[0];
      const predictedTag = topPrediction?.tag ?? "";
      const confidence = topPrediction?.score ?? 0;

      const { severity, category, reason } = classifyDiscrepancy(
        item.tag,
        predictedTag,
        confidence,
        predictions,
        item.stmt
      );

      return {
        lineItem: item.plabel,
        statementType: item.stmt,
        line: item.line,
        actualTag: item.tag,
        predictedTag,
        confidence,
        severity,
        category,
        reason,
        topPredictions: predictions.slice(0, 3).map((p) => ({
          tag: p.tag,
          score: p.score,
        })),
      };
    });

    // Count by severity
    const severityCounts: Record<string, number> = {};
    for (const r of results) {
      severityCounts[r.severity] = (severityCounts[r.severity] ?? 0) + 1;
    }

    const sorted = [...results].sort(
      (a, b) => (SEVERITY_ORDER[a.severity] ?? 5) - (SEVERITY_ORDER[b.severity] ?? 5)
    );

    const discrepancies = sorted.filter((r) => r.severity !== "PASS");
    const interesting = discrepancies.filter(
      (r) => r.severity === "CRITICAL" || r.severity === "HIGH" || r.severity === "MEDIUM"
    );

    return NextResponse.json({
      mode: "edgar",
      results: sorted,
      summary: {
        totalItems: results.length,
        discrepancies: discrepancies.length,
        interesting: interesting.length,
        matchRate: ((severityCounts["PASS"] ?? 0) / results.length * 100).toFixed(1),
        severityCounts,
      },
    });
  }

  // Static demo mode (original behavior)
  const useStored = process.env.USE_STORED_RESULTS !== "false";
  const filing = loadFiling();

  if (useStored) {
    const fallback = loadFallback();
    const errors = fallback.filter((r) => r.isError);
    const baselineCorrect = errors.filter((r) => r.baseline.matchesCorrect).length;
    const ftCorrect = errors.filter((r) => r.fineTuned.matchesCorrect).length;

    const sorted = [...fallback].sort(
      (a, b) => (SEVERITY_ORDER[a.severity] ?? 3) - (SEVERITY_ORDER[b.severity] ?? 3)
    );

    return NextResponse.json({
      mode: "demo",
      filing,
      results: sorted,
      summary: {
        totalItems: fallback.length,
        errorsFound: errors.length,
        baselineAccuracy: errors.length > 0 ? baselineCorrect / errors.length : 1,
        fineTunedAccuracy: errors.length > 0 ? ftCorrect / errors.length : 1,
      },
    });
  }

  const results = filing.map((item) => {
    const predictions = predictTag(item.lineItem, 5);
    const topPrediction = predictions[0];
    const baselineTopTag = topPrediction?.tag ?? "";
    const baselineConfidence = topPrediction?.score ?? 0;
    const matchesCorrect = baselineTopTag === item.correctTag;

    const severity = item.isError
      ? baselineConfidence < 0.5 ? "HIGH" : "MEDIUM"
      : "LOW";

    return {
      lineItem: item.lineItem,
      statementType: item.statementType,
      currentTag: item.currentTag,
      correctTag: item.correctTag,
      isError: item.isError,
      baseline: { topTag: baselineTopTag, confidence: baselineConfidence, matchesCorrect },
      fineTuned: null,
      reason: item.isError
        ? `Baseline suggests ${baselineTopTag} (${(baselineConfidence * 100).toFixed(0)}% confidence)`
        : null,
      ratioImpact: null,
      severity,
    };
  });

  const errors = results.filter((r) => r.isError);
  const baselineCorrect = errors.filter((r) => r.baseline.matchesCorrect).length;

  const sorted = [...results].sort(
    (a, b) => (SEVERITY_ORDER[a.severity] ?? 3) - (SEVERITY_ORDER[b.severity] ?? 3)
  );

  return NextResponse.json({
    mode: "demo",
    filing,
    results: sorted,
    summary: {
      totalItems: results.length,
      errorsFound: errors.length,
      baselineAccuracy: errors.length > 0 ? baselineCorrect / errors.length : 1,
      fineTunedAccuracy: null,
    },
  });
}
