import { scaleLinear } from 'd3-scale'

export interface BarSeries { key: string; label: string; color: string; highlightColor?: string }
export interface BarRow { label: string; values: Record<string, number | null>; highlight?: boolean; note?: string }

/** Horizontal bars drawn with HTML, so labels wrap on small screens. Negative values grow to the left of zero. */
export default function BarRows({ rows, series, domain, format = (v) => v.toFixed(2), caption }: {
  rows: BarRow[]; series: BarSeries[]; domain: [number, number]; format?: (v: number) => string; caption?: string
}) {
  const x = scaleLinear().domain(domain).range([0, 100]).clamp(true)
  const zero = x(0)
  return (
    <figure>
      {series.length > 1 && (
        <div className="mb-4 flex flex-wrap gap-4 text-sm text-muted" aria-hidden="true">
          {series.map((s) => (
            <span key={s.key} className="flex items-center gap-2">
              <span className="h-3 w-3 rounded-sm" style={{ background: s.color }} />{s.label}
            </span>
          ))}
        </div>
      )}
      <ul className="space-y-3.5">
        {rows.map((r) => (
          <li key={r.label} className="grid grid-cols-1 gap-1.5 sm:grid-cols-[13rem_1fr] sm:gap-4">
            <span className={`text-[15px] sm:text-right ${r.highlight ? 'font-semibold text-fg' : 'text-muted'}`}>
              {r.label}
              {r.note && <span className="ml-2 rounded-full bg-fg px-2 py-0.5 text-xs font-semibold text-page">{r.note}</span>}
            </span>
            <div className="space-y-1">
              {series.map((s) => {
                const v = r.values[s.key]
                if (v === null || v === undefined) return null
                const left = Math.min(zero, x(v)), width = Math.abs(x(v) - zero)
                return (
                  <div key={s.key} className="relative h-5" aria-label={`${r.label}, ${s.label}: ${format(v)}`} role="img">
                    <div className="absolute inset-y-0 w-px bg-line" style={{ left: `${zero}%` }} />
                    <div className="absolute inset-y-0.5 rounded-sm" style={{ left: `${left}%`, width: `${Math.max(width, 0.4)}%`, background: r.highlight && s.highlightColor ? s.highlightColor : s.color }} />
                    <span className="absolute top-1/2 -translate-y-1/2 whitespace-nowrap text-[13px] font-semibold tnum text-fg"
                      style={v >= 0 ? { left: `calc(${x(v)}% + 6px)` } : { right: `calc(${100 - x(v)}% + 6px)` }}>
                      {format(v)}
                    </span>
                  </div>
                )
              })}
            </div>
          </li>
        ))}
      </ul>
      {caption && <figcaption className="mt-4 text-[15px] text-muted">{caption}</figcaption>}
    </figure>
  )
}
