import { NextRequest, NextResponse } from "next/server";
import { getCompanyRatios, getIndustryStats, RATIO_COLS } from "@/lib/db";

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

function getSeverity(z: number): string {
  const abs = Math.abs(z);
  if (abs >= 4) return "CRITICAL";
  if (abs >= 3) return "HIGH";
  if (abs >= 2) return "MEDIUM";
  return "LOW";
}

export async function GET(req: NextRequest) {
  const cik = parseInt(req.nextUrl.searchParams.get("cik") ?? "", 10);
  const threshold = parseFloat(req.nextUrl.searchParams.get("threshold") ?? "1.5");

  if (isNaN(cik)) {
    return NextResponse.json({ error: "Missing or invalid ?cik= parameter" }, { status: 400 });
  }

  const allRatios = getCompanyRatios();
  const companyRows = allRatios.filter((r) => r.cik === cik);

  if (companyRows.length === 0) {
    return NextResponse.json({ anomalies: [], company: null });
  }

  const sic2 = companyRows[0].sic2 as number;
  const companyName = companyRows[0].name as string;

  // Find industry stats
  const industries = getIndustryStats();
  const industry = industries.find((i) => i.sic2 === sic2) as Record<string, number> | undefined;

  if (!industry) {
    return NextResponse.json({ anomalies: [], company: companyName, sic2 });
  }

  const anomalies: Anomaly[] = [];

  for (const row of companyRows) {
    const record = row as Record<string, unknown>;
    for (const col of RATIO_COLS) {
      const value = record[col] as number | null;
      if (value == null) continue;

      const median = industry[`${col}_median`];
      const p25 = industry[`${col}_p25`];
      const p75 = industry[`${col}_p75`];
      if (median == null || p25 == null || p75 == null) continue;

      const iqr = p75 - p25;
      if (iqr === 0) continue;

      const z = (value - median) / iqr;
      if (Math.abs(z) >= threshold) {
        anomalies.push({
          company: companyName,
          cik,
          sic2,
          period: String(record.period),
          ratio: col,
          value: Math.round(value * 1000) / 1000,
          industry_median: Math.round(median * 1000) / 1000,
          iqr: Math.round(iqr * 1000) / 1000,
          z_score: Math.round(z * 10) / 10,
          severity: getSeverity(z),
        });
      }
    }
  }

  anomalies.sort((a, b) => Math.abs(b.z_score) - Math.abs(a.z_score));

  return NextResponse.json({
    company: companyName,
    cik,
    sic2,
    anomalies,
    total: anomalies.length,
  });
}
