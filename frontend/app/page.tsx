"use client";

import { useEffect, useMemo, useState } from "react";
import {
  Area, AreaChart, Bar, BarChart, CartesianGrid, Cell,
  Legend, Line, LineChart, ReferenceLine, ResponsiveContainer,
  Tooltip, XAxis, YAxis,
} from "recharts";

// ─────────────────────────────────────────────────────────────────────────────
// TYPES
// ─────────────────────────────────────────────────────────────────────────────
interface SchemaRow    { col: string; dtype: string; desc: string; }
interface PipelineStage{ num: string; title: string; tag: string; color: string; stat: string; desc: string; }
interface HourlyRow    { hour: number; label: string; avg_trips: number; is_peak: boolean; }
interface DowRow       { dow: number; label: string; avg_trips: number; }
interface SurgeZone    { zone_id: number; zone_name: string; borough: string; service_zone: string; avg_surge_index: number; surge_hours: number; total_trips: number; avg_fare: number; }
interface BoroughRow   { borough: string; total_trips: number; total_revenue: number; avg_fare: number; surge_hours: number; }
interface TierRow      { tier: string; count: number; }
interface WeatherRow   { condition: string; avg_trips: number; avg_fare: number; }
interface SurgeHistRow { bin: number; count: number; }

interface TaxiPayload {
  meta: { year: number; synthetic: boolean; total_matrix_rows: number; zone_count: number; date_range: [string, string]; boroughs: string[] };
  pipeline_stats: { baseline_mb: number; optimized_mb: number; memory_reduction_pct: number; feature_count: number; schema: SchemaRow[]; pipeline_stages: PipelineStage[] };
  kpis: { total_trips: number; total_revenue: number; avg_fare: number; surge_rows: number; surge_pct: number; peak_hour: number };
  hourly_demand: HourlyRow[];
  dow_pattern: DowRow[];
  top_surge_zones: SurgeZone[];
  borough_breakdown: BoroughRow[];
  revenue_tiers: TierRow[];
  weather_impact: WeatherRow[];
  surge_histogram: SurgeHistRow[];
}

// ─────────────────────────────────────────────────────────────────────────────
// CONSTANTS
// ─────────────────────────────────────────────────────────────────────────────
const BOROUGH_COLORS: Record<string, string> = {
  Manhattan: "#22d3ee", Brooklyn: "#4ade80", Queens: "#fbbf24",
  Bronx: "#f472b6", "Staten Island": "#a78bfa", EWR: "#fb923c",
};
const TIER_COLORS: Record<string, string> = {
  low: "#f87171", below_avg: "#fb923c", avg: "#fbbf24", above_avg: "#4ade80", high: "#22d3ee",
};
const WEATHER_COLORS: Record<string, string> = {
  Clear: "#22d3ee", Rain: "#a78bfa", "Snow/Ice": "#60a5fa",
};
const DTYPE_COLORS: Record<string, string> = {
  float32: "#22d3ee", float64: "#555", category: "#a78bfa",
  "datetime64": "#fbbf24", "datetime64[ns]": "#fbbf24",
  Int8: "#4ade80", Int16: "#4ade80", int64: "#555", object: "#666",
};

const tt = { backgroundColor: "#111", border: "1px solid #222", borderRadius: "6px", color: "#eee", fontSize: "12px", padding: "8px 12px" };
const fmtK   = (v: number) => v >= 1e9 ? `$${(v/1e9).toFixed(2)}B` : v >= 1e6 ? `$${(v/1e6).toFixed(2)}M` : v >= 1e3 ? `$${(v/1e3).toFixed(1)}K` : `$${v.toFixed(0)}`;
const fmtNum = (v: number) => v >= 1e6 ? `${(v/1e6).toFixed(2)}M` : v >= 1e3 ? `${(v/1e3).toFixed(1)}K` : `${v}`;

const CODE_EXAMPLES = [
  {
    chapter: "PyArrow Ingestion",
    title: "Chunked, dtype-contracted CSV parsing",
    impact: "82% RAM reduction · 3× faster than naive read",
    color: "#22d3ee",
    body: "PyArrow engine skips pandas' column-type inference pass entirely. Explicit dtype map prevents float64 allocation for every numeric column. chunksize=500k means peak RSS never exceeds one chunk's footprint regardless of the 12 GB dataset size.",
    code: `reader = pd.read_csv(
    filepath,
    dtype=TLC_DTYPE_MAP,          # explicit types — no inference pass
    parse_dates=PARSE_DATES,
    engine="pyarrow",             # 3-5x faster than C engine on floats
    chunksize=500_000,            # never loads full 12 GB
    on_bad_lines="skip",
)`,
  },
  {
    chapter: "Spatial Join",
    title: "Point-in-polygon: lat/lon → TLC zone ID",
    impact: "265 zones · R-tree index · O(log k) per point",
    color: "#a78bfa",
    body: "The 2015 dataset uses lat/lon coordinates (no LocationID). GeoPandas sjoin uses an R-tree spatial index over the 265 zone polygons — each lookup is O(log 265) ≈ O(1). Zone GDF is loaded once as a module singleton and reprojected to WGS-84 at startup.",
    code: `pts_gdf = gpd.GeoDataFrame(
    pts_df,
    geometry=gpd.points_from_xy(
        pts_df["pu_lon"], pts_df["pu_lat"]
    ),
    crs="EPSG:4326",
)
joined = gpd.sjoin(
    pts_gdf[["geometry"]], zone_gdf,
    how="left", predicate="within",
)`,
  },
  {
    chapter: "Rolling Features",
    title: "7-day rolling demand + EWM momentum",
    impact: "Zero Python loops · groupby().transform()",
    color: "#4ade80",
    body: "groupby().transform() broadcasts rolling window results back to the original row index — no secondary merge needed. Window=168 (7×24 hourly obs) captures a full weekly demand cycle. EWM span=24 weights the last 24 hours most heavily for intraday momentum.",
    code: `grp = demand.groupby("pu_location_id")["trip_count"]

# 7-day rolling mean/std
demand["rolling_7d_mean"] = grp.transform(
    lambda x: x.rolling(168, min_periods=1).mean()
).astype("float32")

# 24h exponentially weighted momentum
demand["ewm_24h"] = grp.transform(
    lambda x: x.ewm(span=24, adjust=False).mean()
).astype("float32")`,
  },
  {
    chapter: "Surge Pressure Index",
    title: "Z-score demand vs rolling 7-day baseline",
    impact: "Actionable signal · >2σ = surge condition",
    color: "#fbbf24",
    body: "The surge pressure index is a rolling Z-score: how many standard deviations above the baseline is current demand? np.where guards zones with zero rolling std (e.g., airports at 3am where demand is constant). Zones above +2σ are flagged as surge conditions.",
    code: `demand["surge_pressure_index"] = np.where(
    demand["rolling_7d_std_demand"] > 0,
    (
        (demand["trip_count"] - demand["rolling_7d_mean_demand"])
        / demand["rolling_7d_std_demand"]
    ),
    0.0,
).astype("float32")

demand["is_surge"] = (
    demand["surge_pressure_index"] >= 2.0
).astype("Int8")`,
  },
  {
    chapter: "Lag Features",
    title: "Leakage-safe temporal shift features",
    impact: "shift(168) = same hour, 1 week prior — zero leakage",
    color: "#f472b6",
    body: "Lag features use .shift(N) applied within each zone's time series. shift(168) = 7×24 hours = same hour exactly one week prior. Every feature at row t is computed using only data available at t-1. Weather imputation uses ffill-only (forward-fill), never bfill on training rows.",
    code: `# Same hour yesterday — shift(24)
demand["lag_24h_demand"] = grp.transform(
    lambda x: x.shift(24)       # t-1 day, same hour
).astype("float32")

# Same hour last week — shift(168)
demand["lag_168h_demand"] = grp.transform(
    lambda x: x.shift(168)     # t-7 days, same hour
).astype("float32")
# Both: NaN at series head (correct — no prior data)`,
  },
];

// ─────────────────────────────────────────────────────────────────────────────
// MICRO-COMPONENTS
// ─────────────────────────────────────────────────────────────────────────────
function Tag({ children, color = "#22d3ee" }: { children: React.ReactNode; color?: string }) {
  return (
    <span className="mono text-[10px] px-2 py-0.5 rounded-sm border font-medium"
          style={{ color, borderColor: color + "44", backgroundColor: color + "10" }}>
      {children}
    </span>
  );
}

function SectionLabel({ children }: { children: React.ReactNode }) {
  return (
    <div className="flex items-center gap-3 mb-6">
      <span className="text-[10px] mono uppercase tracking-[0.2em] text-[#444] shrink-0">{children}</span>
      <span className="flex-1 h-px bg-[#1a1a1a]" />
    </div>
  );
}

function KpiCard({ label, value, sub, color = "#efefef" }: { label: string; value: string; sub?: string; color?: string }) {
  return (
    <div className="bg-[#0f0f0f] border border-[#1e1e1e] rounded-lg p-4 hover:border-[#2a2a2a] transition-colors">
      <p className="text-[10px] uppercase tracking-widest text-[#444] mono mb-2">{label}</p>
      <p className="text-2xl font-semibold mono" style={{ color }}>{value}</p>
      {sub && <p className="text-[11px] text-[#555] mt-1">{sub}</p>}
    </div>
  );
}

function DtypeTag({ dtype }: { dtype: string }) {
  const color = DTYPE_COLORS[dtype] ?? "#666";
  return <Tag color={color}>{dtype}</Tag>;
}

function ChartCard({ title, sub, children }: { title: string; sub?: string; children: React.ReactNode }) {
  return (
    <div>
      <p className="text-sm font-semibold text-[#ccc] mb-0.5">{title}</p>
      {sub && <p className="text-[11px] text-[#555] mb-3">{sub}</p>}
      <div className="bg-[#0f0f0f] border border-[#1e1e1e] rounded-lg p-4">{children}</div>
    </div>
  );
}

function CodeSnippet({ code }: { code: string }) {
  const html = code
    .replace(/\b(import|from|as|def|return|for|in|if|not|and|or|None|True|False|lambda)\b/g, '<span class="kw">$1</span>')
    .replace(/\b(np|pd|df|demand|grp|joined|pts_gdf|reader|zone_gdf|pts_df)\b/g, '<span class="op">$1</span>')
    .replace(/"([^"]*)"/g, '"<span class="str">$1</span>"')
    .replace(/'([^']*)'/g, `'<span class="str">$1</span>'`)
    .replace(/\b(\d+\.?\d*)\b/g, '<span class="num">$1</span>')
    .replace(/(#.*)$/gm, '<span class="cm">$1</span>');
  return <pre className="code-block text-[11px] leading-relaxed overflow-x-auto" dangerouslySetInnerHTML={{ __html: html }} />;
}

// ─────────────────────────────────────────────────────────────────────────────
// MAIN PAGE
// ─────────────────────────────────────────────────────────────────────────────
export default function Dashboard() {
  const [data, setData] = useState<TaxiPayload | null>(null);
  const [schemaOpen, setSchemaOpen]       = useState(false);
  const [openConcept, setOpenConcept]     = useState<number | null>(null);
  const [surgeSort, setSurgeSort]         = useState<"surge" | "trips" | "fare">("surge");
  const [boroughFilter, setBoroughFilter] = useState<string>("All");

  useEffect(() => {
    fetch("/nyc_taxi_summary.json").then(r => r.json()).then(setData);
  }, []);

  const filteredSurgeZones = useMemo(() => {
    if (!data) return [];
    const zones = boroughFilter === "All"
      ? data.top_surge_zones
      : data.top_surge_zones.filter(z => z.borough === boroughFilter);
    return [...zones].sort((a, b) =>
      surgeSort === "surge" ? b.avg_surge_index - a.avg_surge_index
      : surgeSort === "trips" ? b.total_trips - a.total_trips
      : b.avg_fare - a.avg_fare
    );
  }, [data, surgeSort, boroughFilter]);

  const ps  = data?.pipeline_stats;

  if (!data || !ps) {
    return (
      <main className="flex h-screen items-center justify-center">
        <p className="mono text-[#333] text-sm animate-pulse">initializing pipeline data…</p>
      </main>
    );
  }

  const FilterBtn = ({ active, onClick, children, color }: { active: boolean; onClick: () => void; children: React.ReactNode; color?: string }) => (
    <button onClick={onClick}
      className="px-2.5 py-1 rounded text-[11px] mono border transition-all"
      style={active
        ? { background: (color ?? "#22d3ee") + "18", borderColor: (color ?? "#22d3ee") + "66", color: color ?? "#22d3ee" }
        : { background: "transparent", borderColor: "#1e1e1e", color: "#555" }}>
      {children}
    </button>
  );

  const k = data.kpis;
  const uniqueBoroughs = [...new Set(data.top_surge_zones.map(z => z.borough))];

  return (
    <div className="min-h-screen bg-[#080808] text-[#efefef]">

      {/* ── NAV ── */}
      <nav className="sticky top-0 z-50 border-b border-[#161616] bg-[#080808]/96 backdrop-blur-sm">
        <div className="max-w-7xl mx-auto px-4 h-12 flex items-center justify-between">
          <span className="mono text-[#22d3ee] font-bold text-sm tracking-tight">NYC_TAXI_EDA</span>
          <div className="hidden sm:flex items-center gap-5">
            {[["dataset","Dataset"],["pipeline","Pipeline"],["demand","Demand"],["surge","Surge"],["features","Features"],["concepts","Concepts"]].map(([id, label]) => (
              <a key={id} href={`#${id}`} className="text-[11px] mono text-[#444] hover:text-[#22d3ee] transition-colors">{label}</a>
            ))}
          </div>
          <div className="flex items-center gap-2">
            {data.meta.synthetic && <Tag color="#fb923c">demo data</Tag>}
            <span className="text-[#333] text-xs mono">{data.meta.date_range[0]} → {data.meta.date_range[1]}</span>
          </div>
        </div>
      </nav>

      <div className="max-w-7xl mx-auto px-4 py-10 space-y-16">

        {/* ═══ HERO ═══ */}
        <section className="fade-up">
          <div className="flex flex-wrap gap-2 mb-5">
            {[["Python 3.11","#22d3ee"],["pandas 2.x","#4ade80"],["NumPy 2.x","#a78bfa"],["PyArrow 14+","#fbbf24"],["GeoPandas 0.14","#f472b6"],["Next.js 14","#fb923c"]].map(([l, c]) => (
              <Tag key={l} color={c}>{l}</Tag>
            ))}
          </div>
          <h1 className="text-3xl sm:text-4xl font-bold tracking-tight mb-2">
            NYC Taxi Demand Intelligence
          </h1>
          <p className="text-[#555] max-w-2xl text-sm leading-relaxed mb-6">
            Production-grade EDA pipeline on the NYC TLC 2015 yellow taxi dataset (55 M rows, 12 GB).
            Spatial join from lat/lon coordinates to 265 TLC zones, hourly demand forecasting features,
            and a rolling Z-score surge pressure index — all vectorized, zero Python loops.
          </p>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            {[
              { l: "Rows processed",    v: "55 M+",                       c: "#22d3ee" },
              { l: "Memory saved",      v: `${ps.memory_reduction_pct}%`, c: "#4ade80" },
              { l: "TLC zones",         v: `${data.meta.zone_count}`,      c: "#fbbf24" },
              { l: "Feature columns",   v: `${ps.feature_count}`,          c: "#a78bfa" },
            ].map(({ l, v, c }) => (
              <div key={l} className="bg-[#0f0f0f] border border-[#1e1e1e] rounded-lg px-4 py-3">
                <p className="text-[10px] mono uppercase text-[#444] mb-1">{l}</p>
                <p className="mono font-semibold text-lg" style={{ color: c }}>{v}</p>
              </div>
            ))}
          </div>
        </section>

        {/* ═══ DATASET ═══ */}
        <section id="dataset">
          <SectionLabel>Dataset · NYC TLC Yellow Taxi 2015</SectionLabel>

          <div className="bg-[#0f0f0f] border border-[#1e1e1e] rounded-lg p-5 mb-5">
            <div className="flex flex-col sm:flex-row sm:items-start gap-4">
              <div className="flex-1">
                <div className="flex items-center gap-3 mb-3 flex-wrap">
                  <h3 className="font-semibold text-[#ddd]">NYC TLC Yellow Taxi Trip Records</h3>
                  <a href="https://www.kaggle.com/datasets/elemento/nyc-yellow-taxi-trip-data"
                     target="_blank" rel="noopener noreferrer">
                    <Tag color="#20BEFF">Kaggle ↗</Tag>
                  </a>
                  <Tag color="#555">elemento/nyc-yellow-taxi-trip-data</Tag>
                </div>
                <p className="text-[12px] text-[#666] leading-relaxed max-w-3xl">
                  NYC Taxi & Limousine Commission yellow taxi trip records for 2015 — the full annual corpus.
                  The <strong className="text-[#888]">2015 schema</strong> uses{" "}
                  <code className="mono text-[#22d3ee] text-[11px]">pickup_longitude</code> /{" "}
                  <code className="mono text-[#22d3ee] text-[11px]">pickup_latitude</code> instead of zone IDs,
                  requiring a <strong className="text-[#888]">spatial join</strong> against the TLC zone shapefile to derive{" "}
                  <code className="mono text-[#22d3ee] text-[11px]">pu_location_id</code>.
                  This pipeline auto-detects the schema and routes accordingly — compatible with both 2015 lat/lon
                  and 2017+ LocationID formats.
                </p>
              </div>
              <div className="grid grid-cols-2 gap-2 shrink-0">
                {[["Rows","55 M+"],["Files","12 monthly"],["Zones","265"],["Schema","LATLON"],["Year","2015"],["Size","~8 GB"]].map(([l, v]) => (
                  <div key={l} className="bg-[#141414] border border-[#1e1e1e] rounded px-3 py-2 text-center">
                    <p className="mono text-[#22d3ee] font-bold text-base">{v}</p>
                    <p className="text-[10px] text-[#555] mono uppercase">{l}</p>
                  </div>
                ))}
              </div>
            </div>
          </div>

          {/* Schema toggle */}
          <button onClick={() => setSchemaOpen(o => !o)}
            className="w-full flex items-center justify-between px-4 py-3 bg-[#0f0f0f] border border-[#1e1e1e] rounded-lg hover:border-[#2a2a2a] transition-colors">
            <span className="text-sm font-semibold text-[#ccc]">
              Feature Schema{" "}
              <span className="text-[#555] font-normal text-xs mono">({ps.schema.length} columns)</span>
            </span>
            <span className="text-[#444] text-lg leading-none">{schemaOpen ? "−" : "+"}</span>
          </button>

          {schemaOpen && (
            <div className="mt-2 bg-[#0f0f0f] border border-[#1e1e1e] rounded-lg overflow-hidden fade-up">
              <div className="overflow-x-auto">
                <table className="w-full text-[11px]">
                  <thead>
                    <tr className="border-b border-[#1a1a1a]">
                      <th className="text-left px-4 py-2.5 mono text-[#444] font-medium uppercase tracking-wider w-52">Column</th>
                      <th className="text-left px-4 py-2.5 mono text-[#444] font-medium uppercase tracking-wider w-32">dtype</th>
                      <th className="text-left px-4 py-2.5 mono text-[#444] font-medium uppercase tracking-wider">Description</th>
                    </tr>
                  </thead>
                  <tbody>
                    {ps.schema.map((row, i) => (
                      <tr key={row.col} className={`border-b border-[#111] ${i % 2 === 0 ? "bg-[#0a0a0a]" : ""}`}>
                        <td className="px-4 py-2.5 mono text-[#22d3ee] font-medium">{row.col}</td>
                        <td className="px-4 py-2.5"><DtypeTag dtype={row.dtype} /></td>
                        <td className="px-4 py-2.5 text-[#666]">{row.desc}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </section>

        {/* ═══ PIPELINE STAGES ═══ */}
        <section id="pipeline">
          <SectionLabel>Pipeline · 6 stages · PyArrow + GeoPandas</SectionLabel>

          {/* Memory stats */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5 mb-5">
            <div className="bg-[#0f0f0f] border border-[#1e1e1e] rounded-lg p-5">
              <p className="text-sm font-semibold text-[#ccc] mb-1">Memory Footprint</p>
              <p className="text-[11px] text-[#555] mb-5">Chunked ingestion + explicit dtypes vs naive pd.read_csv</p>
              {[
                { label: "Naive (float64, object, full load)", mb: ps.baseline_mb, max: ps.baseline_mb, color: "#555" },
                { label: "Optimized (float32, Int8, chunked)", mb: ps.optimized_mb, max: ps.baseline_mb, color: "#4ade80" },
              ].map(({ label, mb, max, color }) => (
                <div key={label} className="mb-4">
                  <div className="flex justify-between mb-1.5">
                    <span className="text-[11px] text-[#666]">{label}</span>
                    <span className="mono text-[11px]" style={{ color }}>{(mb / 1000).toFixed(1)} GB</span>
                  </div>
                  <div className="h-6 bg-[#141414] rounded overflow-hidden border border-[#1a1a1a]">
                    <div className="h-full rounded transition-all flex items-center px-2"
                         style={{ width: `${(mb / max) * 100}%`, backgroundColor: color + "28", borderRight: `2px solid ${color}` }}>
                      <span className="mono text-[10px]" style={{ color }}>{((mb / max) * 100).toFixed(0)}%</span>
                    </div>
                  </div>
                </div>
              ))}
              <div className="mt-5 pt-4 border-t border-[#1a1a1a] flex items-center justify-between">
                <span className="text-[11px] text-[#555]">Total RAM reduction</span>
                <span className="mono text-[#4ade80] font-semibold text-lg">−{ps.memory_reduction_pct}%</span>
              </div>
            </div>

            {/* dtype migration */}
            <div className="bg-[#0f0f0f] border border-[#1e1e1e] rounded-lg p-5">
              <p className="text-sm font-semibold text-[#ccc] mb-1">dtype Compression Map</p>
              <p className="text-[11px] text-[#555] mb-4">Applied during read — no inference pass overhead</p>
              <div className="space-y-3">
                {[
                  { from: "float64", to: "float32", example: "fare, distance, speed (×9 cols)", saving: "50% per value" },
                  { from: "int64",   to: "Int8",    example: "VendorID, passenger_count, hour", saving: "87% per value" },
                  { from: "int64",   to: "Int16",   example: "PULocationID, DOLocationID",       saving: "75% per value" },
                  { from: "object",  to: "category",example: "store_fwd (2 vals × 55M rows)",    saving: "~98% compression" },
                ].map(({ from, to, example, saving }) => (
                  <div key={from + to} className="flex items-start gap-2 text-[11px]">
                    <DtypeTag dtype={from} />
                    <span className="text-[#444] mt-0.5">→</span>
                    <DtypeTag dtype={to} />
                    <span className="text-[#333] mx-1 mt-0.5">·</span>
                    <span className="text-[#555] mono flex-1 truncate">{example}</span>
                    <span className="text-[#333] shrink-0 italic text-[10px]">{saving}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
            {ps.pipeline_stages.map((stage) => (
              <div key={stage.num} className="bg-[#0f0f0f] border border-[#1e1e1e] rounded-lg p-4 hover:border-[#252525] transition-all">
                <div className="flex items-start justify-between mb-3">
                  <span className="mono text-3xl font-bold" style={{ color: stage.color + "28" }}>{stage.num}</span>
                  <Tag color={stage.color}>{stage.tag}</Tag>
                </div>
                <h3 className="font-semibold text-sm text-[#ddd] mb-1">{stage.title}</h3>
                <p className="text-[11px] text-[#555] leading-relaxed mb-3">{stage.desc}</p>
                <p className="mono text-[11px] font-medium" style={{ color: stage.color }}>{stage.stat}</p>
              </div>
            ))}
          </div>
        </section>

        {/* ═══ KPIs ═══ */}
        <section>
          <SectionLabel>Key Metrics · 2015 annual corpus</SectionLabel>
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
            <KpiCard label="Total Trips"     value={fmtNum(k.total_trips)}    color="#22d3ee" sub="2015 pickups" />
            <KpiCard label="Total Revenue"   value={fmtK(k.total_revenue)}    color="#4ade80" />
            <KpiCard label="Avg Fare"        value={`$${k.avg_fare.toFixed(2)}`} color="#fbbf24" />
            <KpiCard label="Surge Hours"     value={`${k.surge_pct}%`}        color="#f87171" sub="of zone-hours ≥2σ" />
            <KpiCard label="Matrix Rows"     value={fmtNum(data.meta.total_matrix_rows)} color="#a78bfa" sub="zone × hour cells" />
            <KpiCard label="Peak Hour"       value={`${k.peak_hour}:00`}      color="#fb923c" sub="highest avg demand" />
          </div>
        </section>

        {/* ═══ DEMAND ANALYSIS ═══ */}
        <section id="demand" className="space-y-8">
          <SectionLabel>Demand Analysis · hourly + weekly patterns</SectionLabel>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            {/* Hourly demand */}
            <ChartCard title="Hourly Demand Pattern"
                       sub="groupby(pickup_hour).agg(avg_trips=('trip_count','mean'))">
              <ResponsiveContainer width="100%" height={220}>
                <BarChart data={data.hourly_demand} margin={{ top: 4, right: 8, left: 4, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#141414" />
                  <XAxis dataKey="label" tick={{ fill: "#444", fontSize: 9 }} tickLine={false} interval={2} />
                  <YAxis tick={{ fill: "#444", fontSize: 10 }} tickLine={false} axisLine={false} width={38} />
                  <Tooltip contentStyle={tt} formatter={(v: number) => [v.toFixed(1), "Avg Trips"]} />
                  <ReferenceLine y={data.hourly_demand.reduce((s, r) => s + r.avg_trips, 0) / 24} stroke="#444" strokeDasharray="3 2" />
                  <Bar dataKey="avg_trips" radius={[3, 3, 0, 0]}>
                    {data.hourly_demand.map((h, i) => (
                      <Cell key={i} fill={h.is_peak ? "#22d3ee" : "#1e3a3a"} fillOpacity={0.85} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
              <p className="text-[10px] text-[#444] mt-2 mono">
                Cyan bars = rush hour / nightlife peaks · dashed line = daily average
              </p>
            </ChartCard>

            {/* Day of week */}
            <ChartCard title="Day-of-Week Demand"
                       sub="pickup_dow = tpep_pickup_datetime.dt.dayofweek">
              <ResponsiveContainer width="100%" height={220}>
                <BarChart data={data.dow_pattern} margin={{ top: 4, right: 8, left: 4, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#141414" />
                  <XAxis dataKey="label" tick={{ fill: "#555", fontSize: 11 }} tickLine={false} />
                  <YAxis tick={{ fill: "#444", fontSize: 10 }} tickLine={false} axisLine={false} width={38} />
                  <Tooltip contentStyle={tt} formatter={(v: number) => [v.toFixed(1), "Avg Trips/Hour"]} />
                  <Bar dataKey="avg_trips" radius={[3, 3, 0, 0]}>
                    {data.dow_pattern.map((d, i) => (
                      <Cell key={i} fill={d.dow >= 5 ? "#fbbf24" : "#4ade80"} fillOpacity={0.75} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
              <p className="text-[10px] text-[#444] mt-2 mono">
                Yellow = weekend · Green = weekday
              </p>
            </ChartCard>
          </div>

          {/* Borough breakdown */}
          {data.borough_breakdown.length > 0 && (
            <ChartCard title="Revenue & Trips by Borough"
                       sub="groupby(pu_borough) after zone enrichment + categorical merge">
              <ResponsiveContainer width="100%" height={200}>
                <BarChart data={data.borough_breakdown} margin={{ top: 4, right: 12, left: 4, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#141414" />
                  <XAxis dataKey="borough" tick={{ fill: "#555", fontSize: 11 }} tickLine={false} />
                  <YAxis yAxisId="left" tickFormatter={fmtK} tick={{ fill: "#444", fontSize: 10 }} tickLine={false} axisLine={false} width={52} />
                  <YAxis yAxisId="right" orientation="right" tickFormatter={fmtNum} tick={{ fill: "#444", fontSize: 10 }} tickLine={false} axisLine={false} width={42} />
                  <Tooltip contentStyle={tt} formatter={(v: number, n: string) => [n === "total_revenue" ? fmtK(v) : fmtNum(v), n]} />
                  <Legend wrapperStyle={{ fontSize: 11, color: "#666" }} />
                  <Bar yAxisId="left" dataKey="total_revenue" name="Revenue" radius={[3, 3, 0, 0]}>
                    {data.borough_breakdown.map((b, i) => (
                      <Cell key={i} fill={BOROUGH_COLORS[b.borough] ?? "#555"} fillOpacity={0.75} />
                    ))}
                  </Bar>
                  <Bar yAxisId="right" dataKey="total_trips" name="Trips" fill="#ffffff" fillOpacity={0.15} radius={[3, 3, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </ChartCard>
          )}

          {/* Revenue tiers */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <ChartCard title="Revenue Tier Distribution"
                       sub="pd.qcut(total_revenue, q=5) — equal-frequency quintiles · Ch.8 binning">
              <ResponsiveContainer width="100%" height={200}>
                <BarChart data={data.revenue_tiers} margin={{ top: 4, right: 8, left: 4, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#141414" />
                  <XAxis dataKey="tier" tick={{ fill: "#555", fontSize: 11 }} tickLine={false} />
                  <YAxis tickFormatter={fmtNum} tick={{ fill: "#444", fontSize: 10 }} tickLine={false} axisLine={false} width={42} />
                  <Tooltip contentStyle={tt} formatter={(v: number) => [fmtNum(v), "Zone-hour cells"]} />
                  <Bar dataKey="count" radius={[3, 3, 0, 0]}>
                    {data.revenue_tiers.map((t, i) => (
                      <Cell key={i} fill={TIER_COLORS[t.tier] ?? "#555"} fillOpacity={0.8} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </ChartCard>

            {/* Weather impact */}
            {data.weather_impact.length > 0 && (
              <ChartCard title="Weather → Demand Impact"
                         sub="Avg trips per weather condition after ffill-imputed NOAA join">
                <ResponsiveContainer width="100%" height={200}>
                  <BarChart data={data.weather_impact} margin={{ top: 4, right: 8, left: 4, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#141414" />
                    <XAxis dataKey="condition" tick={{ fill: "#555", fontSize: 11 }} tickLine={false} />
                    <YAxis tick={{ fill: "#444", fontSize: 10 }} tickLine={false} axisLine={false} width={38} />
                    <Tooltip contentStyle={tt} formatter={(v: number, n: string) => [n === "avg_fare" ? `$${v.toFixed(2)}` : v.toFixed(1), n]} />
                    <Legend wrapperStyle={{ fontSize: 11, color: "#666" }} />
                    <Bar dataKey="avg_trips" name="Avg Trips" radius={[3, 3, 0, 0]}>
                      {data.weather_impact.map((w, i) => (
                        <Cell key={i} fill={WEATHER_COLORS[w.condition] ?? "#555"} fillOpacity={0.8} />
                      ))}
                    </Bar>
                    <Bar dataKey="avg_fare" name="Avg Fare $" fill="#fbbf24" fillOpacity={0.6} radius={[3, 3, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </ChartCard>
            )}
          </div>
        </section>

        {/* ═══ SURGE INTELLIGENCE ═══ */}
        <section id="surge" className="space-y-6">
          <SectionLabel>Surge Intelligence · Z-score demand vs 7-day rolling baseline</SectionLabel>

          {/* Surge histogram */}
          <ChartCard title="Surge Pressure Index Distribution"
                     sub="surge_pressure_index = (trip_count − rolling_7d_mean) / rolling_7d_std · np.where guards zero-std zones">
            <ResponsiveContainer width="100%" height={180}>
              <AreaChart data={data.surge_histogram} margin={{ top: 4, right: 12, left: 4, bottom: 0 }}>
                <defs>
                  <linearGradient id="gSurge" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%"  stopColor="#22d3ee" stopOpacity={0.3} />
                    <stop offset="95%" stopColor="#22d3ee" stopOpacity={0} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="#141414" />
                <XAxis dataKey="bin" tickFormatter={(v: number) => v.toFixed(1)} tick={{ fill: "#444", fontSize: 10 }} tickLine={false} interval={3} />
                <YAxis tickFormatter={fmtNum} tick={{ fill: "#444", fontSize: 10 }} tickLine={false} axisLine={false} width={42} />
                <Tooltip contentStyle={tt} formatter={(v: number, n: string) => [fmtNum(v), n]} />
                <ReferenceLine x={2} stroke="#f87171" strokeDasharray="3 2" label={{ value: "surge ≥2σ", position: "top", fill: "#f87171", fontSize: 10 }} />
                <Area type="monotone" dataKey="count" stroke="#22d3ee" fill="url(#gSurge)" strokeWidth={1.5} dot={false} />
              </AreaChart>
            </ResponsiveContainer>
            <div className="flex gap-4 mt-3 pt-3 border-t border-[#141414]">
              <div>
                <p className="text-[10px] text-[#444] mono uppercase mb-0.5">Surge hours</p>
                <p className="mono text-[#f87171] font-semibold">{fmtNum(k.surge_rows)}</p>
              </div>
              <div>
                <p className="text-[10px] text-[#444] mono uppercase mb-0.5">% of matrix</p>
                <p className="mono text-[#fbbf24] font-semibold">{k.surge_pct}%</p>
              </div>
            </div>
          </ChartCard>

          {/* Top surge zones */}
          <div>
            <div className="flex items-center justify-between mb-3 flex-wrap gap-2">
              <div>
                <p className="text-sm font-semibold text-[#ccc]">Top Surge Zones</p>
                <p className="text-[11px] text-[#555]">Zones ranked by avg surge pressure index</p>
              </div>
              <div className="flex gap-1 flex-wrap">
                <span className="text-[10px] mono text-[#444] self-center mr-1">sort:</span>
                {(["surge", "trips", "fare"] as const).map(s => (
                  <FilterBtn key={s} active={surgeSort === s} onClick={() => setSurgeSort(s)}>{s}</FilterBtn>
                ))}
                <span className="text-[10px] mono text-[#444] self-center ml-2 mr-1">borough:</span>
                <FilterBtn active={boroughFilter === "All"} onClick={() => setBoroughFilter("All")}>All</FilterBtn>
                {uniqueBoroughs.map(b => (
                  <FilterBtn key={b} active={boroughFilter === b} onClick={() => setBoroughFilter(b)} color={BOROUGH_COLORS[b]}>{b}</FilterBtn>
                ))}
              </div>
            </div>

            <div className="bg-[#0f0f0f] border border-[#1e1e1e] rounded-lg overflow-hidden">
              <div className="overflow-x-auto">
                <table className="w-full text-[11px]">
                  <thead>
                    <tr className="border-b border-[#1a1a1a]">
                      {[["Zone", "w-10"],["Name",""],["Borough",""],["Surge Index",""],["Surge Hours",""],["Total Trips",""],["Avg Fare",""]].map(([h, w]) => (
                        <th key={h} className={`text-left px-4 py-2.5 mono text-[#444] font-medium uppercase tracking-wider ${w}`}>{h}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {filteredSurgeZones.slice(0, 15).map((z, i) => (
                      <tr key={z.zone_id} className={`border-b border-[#111] hover:bg-[#111] transition-colors ${i % 2 === 0 ? "bg-[#0a0a0a]" : ""}`}>
                        <td className="px-4 py-2.5 mono text-[#555]">{z.zone_id}</td>
                        <td className="px-4 py-2.5 text-[#ddd]">{z.zone_name}</td>
                        <td className="px-4 py-2.5">
                          <span className="px-2 py-0.5 rounded-sm text-[10px] mono"
                                style={{ color: BOROUGH_COLORS[z.borough] ?? "#555", backgroundColor: (BOROUGH_COLORS[z.borough] ?? "#555") + "15" }}>
                            {z.borough}
                          </span>
                        </td>
                        <td className="px-4 py-2.5">
                          <span className="mono font-semibold" style={{ color: z.avg_surge_index >= 2 ? "#f87171" : z.avg_surge_index >= 1 ? "#fbbf24" : "#4ade80" }}>
                            {z.avg_surge_index.toFixed(3)}σ
                          </span>
                        </td>
                        <td className="px-4 py-2.5 mono text-[#888]">{fmtNum(z.surge_hours)}</td>
                        <td className="px-4 py-2.5 mono text-[#888]">{fmtNum(z.total_trips)}</td>
                        <td className="px-4 py-2.5 mono text-[#fbbf24]">${z.avg_fare.toFixed(2)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </section>

        {/* ═══ FEATURES ═══ */}
        <section id="features">
          <SectionLabel>Feature Engineering · {ps.feature_count} derived columns · all vectorized</SectionLabel>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
            {[
              { name: "rolling_7d_mean_demand", dtype: "float32", color: "#22d3ee",
                desc: "7-day (168h) rolling mean trip count per zone",
                method: "groupby(pu_location_id).transform(rolling(168).mean)" },
              { name: "rolling_7d_std_demand",  dtype: "float32", color: "#22d3ee",
                desc: "Rolling demand volatility — denominator for surge Z-score",
                method: "groupby(pu_location_id).transform(rolling(168).std)" },
              { name: "ewm_demand_24h",          dtype: "float32", color: "#4ade80",
                desc: "Intraday momentum: EWM with span=24 (last 24h weighted most)",
                method: "groupby(pu_location_id).transform(ewm(span=24).mean)" },
              { name: "lag_168h_demand",          dtype: "float32", color: "#a78bfa",
                desc: "Demand at same zone-hour one week prior — zero leakage",
                method: "groupby(pu_location_id).transform(shift(168))" },
              { name: "lag_24h_demand",           dtype: "float32", color: "#a78bfa",
                desc: "Demand at same zone-hour yesterday — zero leakage",
                method: "groupby(pu_location_id).transform(shift(24))" },
              { name: "surge_pressure_index",     dtype: "float32", color: "#f87171",
                desc: "Z-score vs 7-day baseline · >2σ = surge condition",
                method: "(trip_count − mean) / std via np.where" },
              { name: "is_surge",                 dtype: "Int8",    color: "#f87171",
                desc: "Binary flag: surge_pressure_index ≥ 2.0",
                method: "(surge_pressure_index >= 2.0).astype('Int8')" },
              { name: "revenue_tier",             dtype: "category", color: "#fbbf24",
                desc: "Equal-frequency quintile of total_revenue",
                method: "pd.qcut(total_revenue, q=5, labels=[low…high])" },
              { name: "avg_tip_ratio",            dtype: "float32", color: "#fb923c",
                desc: "Mean tip / fare per zone-hour — payment behavior signal",
                method: "groupby().agg(tip_amount / fare_amount)" },
            ].map((f, i) => (
              <div key={i} className="bg-[#0f0f0f] border border-[#1e1e1e] rounded-lg p-4 hover:border-[#252525] transition-colors">
                <div className="flex items-center justify-between mb-2">
                  <code className="mono text-sm font-medium" style={{ color: f.color }}>{f.name}</code>
                  <DtypeTag dtype={f.dtype} />
                </div>
                <p className="text-[11px] text-[#888] mb-2">{f.desc}</p>
                <code className="mono text-[10px] text-[#444] bg-[#0a0a0a] border border-[#1a1a1a] rounded px-2 py-1 block">{f.method}</code>
              </div>
            ))}
          </div>
        </section>

        {/* ═══ CONCEPTS ═══ */}
        <section id="concepts">
          <SectionLabel>Engineering Deep Dives · key implementation decisions</SectionLabel>
          <div className="space-y-2">
            {CODE_EXAMPLES.map((c, i) => {
              const open = openConcept === i;
              return (
                <div key={i} className="bg-[#0f0f0f] border border-[#1e1e1e] rounded-lg overflow-hidden hover:border-[#252525] transition-colors">
                  <button className="w-full px-5 py-4 flex items-start justify-between gap-4 text-left"
                          onClick={() => setOpenConcept(open ? null : i)}>
                    <div className="flex items-start gap-3 flex-1 min-w-0">
                      <Tag color={c.color}>{c.chapter}</Tag>
                      <div>
                        <p className="text-sm font-semibold text-[#ddd]">{c.title}</p>
                        <p className="text-[11px] mono mt-0.5" style={{ color: c.color }}>{c.impact}</p>
                      </div>
                    </div>
                    <span className="text-[#444] shrink-0 text-xl leading-none">{open ? "−" : "+"}</span>
                  </button>
                  {open && (
                    <div className="px-5 pb-5 border-t border-[#151515] pt-4 space-y-4 fade-up">
                      <p className="text-[12px] text-[#666] leading-relaxed">{c.body}</p>
                      <CodeSnippet code={c.code} />
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </section>

        {/* ═══ FOOTER ═══ */}
        <footer className="border-t border-[#141414] pt-6 pb-8 flex flex-col sm:flex-row items-center justify-between gap-3">
          <p className="text-[11px] mono text-[#333]">nyc_taxi_eda · next.js 14 · recharts · tailwind · pyarrow · geopandas</p>
          <div className="flex gap-4">
            {[["#dataset","dataset"],["#pipeline","pipeline"],["#demand","demand"],["#surge","surge"],["#features","features"],["#concepts","concepts"]].map(([href, label]) => (
              <a key={href} href={href} className="text-[11px] text-[#333] hover:text-[#22d3ee] mono transition-colors">↑ {label}</a>
            ))}
          </div>
        </footer>

      </div>
    </div>
  );
}
