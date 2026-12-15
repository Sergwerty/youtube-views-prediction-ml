/** Compact counts as on a video page: 4.9K, 37.9K, 146K, 562K, 2M, 1.2B. */
export function compact(x: number): string {
  const units: [number, string][] = [[1e9, 'B'], [1e6, 'M'], [1e3, 'K']]
  for (const [limit, suffix] of units) {
    if (Math.abs(x) >= limit * 0.9995) {
      const v = x / limit
      const s = v >= 99.95 ? Math.round(v).toString() : v.toFixed(1).replace(/\.0$/, '')
      return s + suffix
    }
  }
  return Math.round(x).toString()
}

/** Round to three significant figures and group digits: 145,993 -> 146,000. */
export function sig3(x: number): string {
  if (x < 1000) return Math.round(x).toLocaleString('en-US')
  const p = Math.pow(10, Math.floor(Math.log10(x)) - 2)
  return (Math.round(x / p) * p).toLocaleString('en-US')
}

export const int = (x: number) => Math.round(x).toLocaleString('en-US')
export const pct = (x: number, digits = 0) => `${(x * 100).toFixed(digits)}%`
export const num = (x: number, digits = 3) => x.toFixed(digits)

/** "15:00" -> 900, "1:02:30" -> 3750, "15" -> 900 (minutes). Returns null when it cannot be read. */
export function parseDuration(text: string): number | null {
  const t = text.trim()
  if (!t) return null
  if (/^\d+(\.\d+)?$/.test(t)) return Math.round(parseFloat(t) * 60)
  const parts = t.split(':')
  if (parts.length < 2 || parts.length > 3 || parts.some((p) => !/^\d+$/.test(p))) return null
  const n = parts.map(Number)
  if (n.length === 2) {
    if (n[1] > 59) return null
    return n[0] * 60 + n[1]
  }
  if (n[1] > 59 || n[2] > 59) return null
  return n[0] * 3600 + n[1] * 60 + n[2]
}

export function formatDuration(seconds: number): string {
  const s = Math.max(0, Math.round(seconds))
  const h = Math.floor(s / 3600)
  const m = Math.floor((s % 3600) / 60)
  const r = s % 60
  return h ? `${h}:${String(m).padStart(2, '0')}:${String(r).padStart(2, '0')}` : `${m}:${String(r).padStart(2, '0')}`
}

/** "2M", "50K", "1.5m", "2,000,000", "2 000 000" -> number. Returns null when it cannot be read. */
export function parseCount(text: string): number | null {
  const t = text.trim().replace(/[,\s_]/g, '').toUpperCase()
  const m = /^(\d+(?:\.\d+)?)([KMB])?$/.exec(t)
  if (!m) return null
  const mult = m[2] === 'K' ? 1e3 : m[2] === 'M' ? 1e6 : m[2] === 'B' ? 1e9 : 1
  return Math.round(parseFloat(m[1]) * mult)
}

export const plural = (n: number, word: string, many = word + 's') => `${int(n)} ${n === 1 ? word : many}`

/** Hashtags as YouTube shows them: # followed by letters, digits or underscores. */
export function findHashtags(text: string): string[] {
  return Array.from(new Set(text.match(/#[\p{L}\p{N}_]+/gu) ?? []))
}

export const WEEKDAYS = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
export const MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September',
  'October', 'November', 'December']

/** Month (1-12) of the day that is `days` before `today`: the model's publish_month. */
export function impliedMonth(days: number, today = new Date()): number {
  const d = new Date(today.getFullYear(), today.getMonth(), today.getDate() - days)
  return d.getMonth() + 1
}
