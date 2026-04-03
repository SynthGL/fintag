import fs from "fs";
import path from "path";

const DATA_DIR = path.resolve(process.cwd(), "public/data");

// Cache loaded data in memory (server-side singleton)
let industryStats: Record<string, unknown>[] | null = null;
let companyIndex: Record<string, unknown>[] | null = null;
let companyRatios: Record<string, unknown>[] | null = null;

function loadJson<T>(filename: string): T {
  const raw = fs.readFileSync(path.join(DATA_DIR, filename), "utf-8");
  return JSON.parse(raw) as T;
}

export function getIndustryStats(): Record<string, unknown>[] {
  if (!industryStats) {
    industryStats = loadJson("industry_stats.json");
  }
  return industryStats!;
}

export function getCompanyIndex(): Record<string, unknown>[] {
  if (!companyIndex) {
    companyIndex = loadJson("company_index.json");
  }
  return companyIndex!;
}

export function getCompanyRatios(): Record<string, unknown>[] {
  if (!companyRatios) {
    companyRatios = loadJson("company_ratios.json");
  }
  return companyRatios!;
}

export const RATIO_LABELS: Record<string, string> = {
  gross_margin: "Gross Margin",
  operating_margin: "Operating Margin",
  net_margin: "Net Margin",
  roa: "Return on Assets",
  roe: "Return on Equity",
  current_ratio: "Current Ratio",
  debt_to_equity: "Debt/Equity",
  debt_to_assets: "Debt/Assets",
  rd_intensity: "R&D Intensity",
  ar_turnover: "AR Turnover",
};

export const RATIO_COLS = Object.keys(RATIO_LABELS);
