import { NextRequest, NextResponse } from "next/server";
import { getIndustryStats, RATIO_COLS, RATIO_LABELS } from "@/lib/db";

export async function GET(req: NextRequest) {
  const sic2Param = req.nextUrl.searchParams.get("sic2");

  const industries = getIndustryStats();

  if (!sic2Param) {
    const summary = industries.map((i) => ({
      sic2: i.sic2,
      obs_count: i.gross_margin_count,
      gross_margin_median: i.gross_margin_median,
      operating_margin_median: i.operating_margin_median,
      net_margin_median: i.net_margin_median,
    }));
    return NextResponse.json({ industries: summary });
  }

  const sic2 = parseInt(sic2Param, 10);
  const industry = industries.find((i) => i.sic2 === sic2) as Record<string, number> | undefined;

  if (!industry) {
    return NextResponse.json({ error: "Industry not found" }, { status: 404 });
  }

  const ratios = RATIO_COLS.map((col) => ({
    key: col,
    label: RATIO_LABELS[col],
    count: industry[`${col}_count`] ?? 0,
    mean: industry[`${col}_mean`],
    median: industry[`${col}_median`],
    p25: industry[`${col}_p25`],
    p75: industry[`${col}_p75`],
    std: industry[`${col}_std`],
  })).filter((r) => r.count > 0);

  return NextResponse.json({ sic2, ratios });
}
