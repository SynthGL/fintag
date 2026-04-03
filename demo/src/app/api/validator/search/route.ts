import { NextRequest, NextResponse } from "next/server";
import { searchEdgarCompanies } from "@/lib/edgar";

export async function GET(req: NextRequest) {
  const name = req.nextUrl.searchParams.get("name");
  if (!name) {
    return NextResponse.json(
      { error: "Missing ?name= parameter" },
      { status: 400 }
    );
  }

  const results = searchEdgarCompanies(name, 20);
  return NextResponse.json({ results });
}
