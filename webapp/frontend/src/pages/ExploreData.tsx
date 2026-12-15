import { ArrowDown, ArrowUp, ArrowUpDown, ChevronLeft, ChevronRight, RotateCcw, Search } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import Scatter from '../components/charts/Scatter'
import { ErrorBox } from '../components/result/ResultPanel'
import { api, type ExploreData as Data, type VideoRow } from '../lib/api'
import { compact, int, pct } from '../lib/format'
import { usePredictor } from '../state/PredictorContext'

const DURATIONS = [
  { key: 'all', label: 'Any length', test: () => true },
  { key: 'short', label: 'Under 4 min', test: (m: number) => m < 4 },
  { key: 'mid', label: '4 to 20 min', test: (m: number) => m >= 4 && m < 20 },
  { key: 'long', label: '20 to 60 min', test: (m: number) => m >= 20 && m < 60 },
  { key: 'xl', label: 'Over 60 min', test: (m: number) => m >= 60 },
]
const SIZES = [
  { key: 'all', label: 'Any size', test: () => true },
  { key: 's', label: 'Under 1M', test: (s: number) => s < 1e6 },
  { key: 'm', label: '1M to 10M', test: (s: number) => s >= 1e6 && s < 1e7 },
  { key: 'l', label: '10M to 50M', test: (s: number) => s >= 1e7 && s < 5e7 },
  { key: 'xl', label: 'Over 50M', test: (s: number) => s >= 5e7 },
]
type SortKey = 'title' | 'category' | 'views' | 'views_per_day' | 'subscribers' | 'duration_min' | 'age_days'
const COLUMNS: { key: SortKey; label: string; numeric: boolean }[] = [
  { key: 'title', label: 'Video', numeric: false },
  { key: 'category', label: 'Category', numeric: false },
  { key: 'views', label: 'Views', numeric: true },
  { key: 'views_per_day', label: 'Per day', numeric: true },
  { key: 'subscribers', label: 'Subscribers', numeric: true },
  { key: 'duration_min', label: 'Length', numeric: true },
  { key: 'age_days', label: 'Age', numeric: true },
]
const PAGE = 25

function corr(rows: VideoRow[]): number {
  const p = rows.filter((r) => r.subscribers && r.views > 0).map((r) => [Math.log10(r.subscribers!), Math.log10(r.views)])
  if (p.length < 3) return NaN
  const mx = p.reduce((a, b) => a + b[0], 0) / p.length, my = p.reduce((a, b) => a + b[1], 0) / p.length
  let sxy = 0, sxx = 0, syy = 0
  for (const [a, b] of p) { sxy += (a - mx) * (b - my); sxx += (a - mx) ** 2; syy += (b - my) ** 2 }
  return sxx && syy ? sxy / Math.sqrt(sxx * syy) : NaN
}

function median(xs: number[]): number {
  if (!xs.length) return NaN
  const s = [...xs].sort((a, b) => a - b), h = Math.floor(s.length / 2)
  return s.length % 2 ? s[h] : (s[h - 1] + s[h]) / 2
}

function ChipToggle({ on, onClick, children, count }: { on: boolean; onClick: () => void; children: string; count?: number }) {
  return (
    <button type="button" aria-pressed={on} onClick={onClick} className={`seg ${on ? 'seg-on' : ''}`}>
      {children}{count !== undefined && <span className={`ml-1.5 tnum ${on ? 'text-page/70' : 'text-muted'}`}>{count}</span>}
    </button>
  )
}

const fmtLen = (m: number) => (m >= 60 ? `${Math.floor(m / 60)}h ${String(Math.round(m % 60)).padStart(2, '0')}m` : `${Math.floor(m)}:${String(Math.round((m % 1) * 60)).padStart(2, '0')}`)

export default function ExploreData() {
  const [data, setData] = useState<Data | null>(null)
  const [failed, setFailed] = useState(false)
  const [cats, setCats] = useState<string[]>([])
  const [dur, setDur] = useState('all')
  const [size, setSize] = useState('all')
  const [q, setQ] = useState('')
  const [sort, setSort] = useState<{ key: SortKey; dir: 1 | -1 }>({ key: 'views', dir: -1 })
  const [page, setPage] = useState(0)
  const { prediction, predictedForm } = usePredictor()

  const load = () => { setFailed(false); api.explore().then(setData).catch(() => setFailed(true)) }
  useEffect(load, [])
  useEffect(() => setPage(0), [cats, dur, size, q, sort])

  const durTest = DURATIONS.find((d) => d.key === dur)!.test
  const sizeTest = SIZES.find((s) => s.key === size)!.test
  const filtered = useMemo(() => (data?.rows ?? []).filter((r) =>
    (cats.length === 0 || cats.includes(r.category)) && durTest(r.duration_min) && (size === 'all' || (r.subscribers !== null && sizeTest(r.subscribers)))),
  [data, cats, durTest, sizeTest, size])
  const searched = useMemo(() => {
    const t = q.trim().toLowerCase()
    return t ? filtered.filter((r) => r.title.toLowerCase().includes(t) || r.channel.toLowerCase().includes(t)) : filtered
  }, [filtered, q])
  const sorted = useMemo(() => [...searched].sort((a, b) => {
    const va = a[sort.key], vb = b[sort.key]
    if (va === null) return 1
    if (vb === null) return -1
    return (typeof va === 'string' ? va.localeCompare(vb as string) : (va as number) - (vb as number)) * sort.dir
  }), [searched, sort])

  const pages = Math.max(1, Math.ceil(sorted.length / PAGE))
  const shown = sorted.slice(page * PAGE, page * PAGE + PAGE)
  const r = corr(filtered)
  const channels = new Set(filtered.map((x) => x.channel)).size
  const med = median(filtered.map((x) => x.views))
  const finding = Number.isNaN(r) ? 'Not enough videos in this selection to see a pattern'
    : r >= 0.5 ? `Bigger channels get more views: correlation ${r.toFixed(2)} on log scales`
    : r >= 0.2 ? `Bigger channels tend to get more views, but loosely: correlation ${r.toFixed(2)}`
    : `In this selection, channel size says little about views: correlation ${r.toFixed(2)}`
  const anyFilter = cats.length > 0 || dur !== 'all' || size !== 'all'
  const you = prediction && predictedForm ? { subscribers: predictedForm.subscribers, views: prediction.views } : null

  const countBy = (pred: (r: VideoRow) => boolean) => (data?.rows ?? []).filter(pred).length

  return (
    <div className="mx-auto max-w-[1280px] px-4 md:px-6 lg:px-8">
      <header className="pt-8 md:pt-12">
        <h1 className="text-[34px] font-semibold leading-tight tracking-tight md:text-5xl">Explore data</h1>
        <p className="mt-2 max-w-3xl text-lg text-muted md:text-xl">
          Every video the models learned from and were tested on{data ? `: ${int(data.total)} videos` : ''}. Filters change the chart and the table.
        </p>
      </header>

      {failed && <div className="mt-8"><ErrorBox onRetry={load} message="We couldn't load the videos. Try again." /></div>}

      <section aria-label="Filters" className="mt-8 space-y-5">
        <fieldset>
          <legend className="label">Category</legend>
          <div className="flex flex-wrap gap-1.5">
            <ChipToggle on={cats.length === 0} onClick={() => setCats([])}>All</ChipToggle>
            {data?.categories.map((c) => (
              <ChipToggle key={c} on={cats.includes(c)} count={countBy((r) => r.category === c)}
                onClick={() => setCats((s) => (s.includes(c) ? s.filter((x) => x !== c) : [...s, c]))}>{c}</ChipToggle>
            ))}
          </div>
        </fieldset>
        <div className="flex flex-col gap-5 lg:flex-row lg:gap-10">
          <fieldset>
            <legend className="label">Duration</legend>
            <div className="flex flex-wrap gap-1.5">
              {DURATIONS.map((d) => <ChipToggle key={d.key} on={dur === d.key} onClick={() => setDur(d.key)}>{d.label}</ChipToggle>)}
            </div>
          </fieldset>
          <fieldset>
            <legend className="label">Channel size</legend>
            <div className="flex flex-wrap gap-1.5">
              {SIZES.map((s) => <ChipToggle key={s.key} on={size === s.key} onClick={() => setSize(s.key)}>{s.label}</ChipToggle>)}
            </div>
          </fieldset>
        </div>
        <div className="flex flex-wrap items-center gap-3 text-muted" aria-live="polite">
          <span><strong className="text-fg tnum">{int(filtered.length)}</strong> videos from <strong className="text-fg tnum">{channels}</strong> channels</span>
          {anyFilter && (
            <button type="button" className="btn-ghost" onClick={() => { setCats([]); setDur('all'); setSize('all') }}>
              <RotateCcw className="h-4 w-4" aria-hidden="true" /> Reset filters
            </button>
          )}
        </div>
      </section>

      <section aria-labelledby="chart-title" className="mt-8 rounded-2xl bg-panel p-4 md:p-6">
        <h2 id="chart-title" className="text-xl font-semibold md:text-2xl">{finding}</h2>
        <p className="mt-1 text-muted">
          {filtered.length > 0 && <>Median {compact(med)} views. </>}Each vertical stripe is one channel: its videos share one subscriber count.
          {you && ' The red dot is your last prediction.'}
        </p>
        <div className="mt-5">
          {data ? (filtered.length ? <Scatter rows={filtered} you={you} /> : (
            <p className="py-16 text-center text-lg text-muted">No videos match these filters. <button type="button" className="font-semibold text-fg underline underline-offset-4" onClick={() => { setCats([]); setDur('all'); setSize('all') }}>Reset filters</button></p>
          )) : <div className="h-[440px] animate-pulse rounded-lg bg-field motion-reduce:animate-none" />}
        </div>
      </section>

      <section aria-labelledby="table-title" className="mt-12">
        <div className="flex flex-col gap-3 md:flex-row md:items-end md:justify-between">
          <h2 id="table-title" className="h-section">Videos</h2>
          <label className="relative block md:w-80">
            <span className="sr-only">Search titles and channels</span>
            <Search className="pointer-events-none absolute left-3.5 top-1/2 h-5 w-5 -translate-y-1/2 text-muted" aria-hidden="true" />
            <input type="search" value={q} onChange={(e) => setQ(e.target.value)} placeholder="Search titles and channels" className="field pl-11" />
          </label>
        </div>
        <div className="mt-4 overflow-x-auto rounded-2xl bg-panel">
          <table className="w-full min-w-[860px] text-left text-[15px] tnum">
            <caption className="sr-only">Videos, sorted by {COLUMNS.find((c) => c.key === sort.key)!.label}, {sort.dir === -1 ? 'descending' : 'ascending'}</caption>
            <thead>
              <tr className="text-sm text-muted">
                {COLUMNS.map((c) => {
                  const active = sort.key === c.key
                  const Icon = active ? (sort.dir === -1 ? ArrowDown : ArrowUp) : ArrowUpDown
                  return (
                    <th key={c.key} scope="col" aria-sort={active ? (sort.dir === -1 ? 'descending' : 'ascending') : 'none'}
                      className={`px-3 py-2 font-medium first:pl-5 last:pr-5 ${c.numeric ? 'text-right' : ''}`}>
                      <button type="button" onClick={() => setSort((s) => ({ key: c.key, dir: s.key === c.key ? (s.dir === 1 ? -1 : 1) : (c.numeric ? -1 : 1) }))}
                        className={`inline-flex min-h-10 items-center gap-1 rounded-md hover:text-fg ${active ? 'text-fg' : ''} ${c.numeric ? 'flex-row-reverse' : ''}`}>
                        {c.label}<Icon className="h-4 w-4" aria-hidden="true" />
                      </button>
                    </th>
                  )
                })}
              </tr>
            </thead>
            <tbody>
              {shown.map((v) => (
                <tr key={v.id} className="border-t border-line align-top">
                  <th scope="row" className="max-w-[360px] py-3 pl-5 pr-3 font-normal">
                    <span className="line-clamp-2 font-medium text-fg">{v.title}</span>
                    <span className="text-muted">{v.channel}</span>
                  </th>
                  <td className="px-3 py-3 text-muted">{v.category}</td>
                  <td className="px-3 py-3 text-right">{int(v.views)}</td>
                  <td className="px-3 py-3 text-right">{compact(v.views_per_day)}</td>
                  <td className="px-3 py-3 text-right">{v.subscribers === null ? '–' : compact(v.subscribers)}</td>
                  <td className="px-3 py-3 text-right">{fmtLen(v.duration_min)}</td>
                  <td className="py-3 pl-3 pr-5 text-right">{int(v.age_days)} d</td>
                </tr>
              ))}
              {data && shown.length === 0 && (
                <tr><td colSpan={COLUMNS.length} className="px-5 py-12 text-center text-muted">No videos match{q ? ` “${q}”` : ' these filters'}.</td></tr>
              )}
            </tbody>
          </table>
        </div>
        <nav aria-label="Table pages" className="mt-4 flex flex-wrap items-center justify-between gap-3 text-muted">
          <span className="tnum">
            {sorted.length ? `Showing ${int(page * PAGE + 1)} to ${int(Math.min(sorted.length, (page + 1) * PAGE))} of ${int(sorted.length)}` : 'No results'}
            {sorted.length > 0 && filtered.length > 0 && ` · ${pct(sorted.length / (data?.total || 1))} of all videos`}
          </span>
          <span className="flex items-center gap-2">
            <button type="button" className="btn-secondary min-h-10 px-3" disabled={page === 0} onClick={() => setPage((p) => p - 1)} aria-label="Previous page">
              <ChevronLeft className="h-5 w-5" aria-hidden="true" />
            </button>
            <span className="tnum text-fg">Page {page + 1} of {pages}</span>
            <button type="button" className="btn-secondary min-h-10 px-3" disabled={page >= pages - 1} onClick={() => setPage((p) => p + 1)} aria-label="Next page">
              <ChevronRight className="h-5 w-5" aria-hidden="true" />
            </button>
          </span>
        </nav>
      </section>
    </div>
  )
}
