import { Combobox, ComboboxButton, ComboboxInput, ComboboxOption, ComboboxOptions, Field, Label } from '@headlessui/react'
import { Check, ChevronDown, Hash, X } from 'lucide-react'
import { useId, useMemo, useState, type KeyboardEvent, type ReactNode } from 'react'
import { compact, findHashtags, formatDuration, int, parseCount, parseDuration } from '../../lib/format'

export function FieldError({ id, children }: { id: string; children?: ReactNode }) {
  if (!children) return null
  return (
    <p id={id} className="mt-1.5 flex items-start gap-1.5 text-[15px] font-medium text-fg">
      <span aria-hidden="true" className="mt-[7px] h-2 w-2 shrink-0 rounded-full bg-accent" />
      {children}
    </p>
  )
}

/* ---------------------------------------------------------------- title */
export function TitleField({ value, onChange, error, max }: { value: string; onChange: (v: string) => void; error?: string; max: number }) {
  const id = useId()
  const over = value.length > max
  return (
    <div>
      <div className="flex items-baseline justify-between">
        <label htmlFor={id} className="label">Title</label>
        <span className={`text-sm tnum ${over ? 'font-semibold text-fg' : 'text-muted'}`} aria-live="polite">
          {value.length}/{max}
        </span>
      </div>
      <input
        id={id} className="field" value={value} onChange={(e) => onChange(e.target.value)}
        placeholder="How Black Holes Really Work" autoComplete="off"
        aria-invalid={!!error} aria-describedby={error ? `${id}-err` : undefined}
      />
      <FieldError id={`${id}-err`}>{error}</FieldError>
    </div>
  )
}

/* ---------------------------------------------------------------- category: searchable select */
export function CategoryField({ value, onChange, options, rare, error }: {
  value: string; onChange: (v: string) => void; options: string[]; rare: string[]; error?: string
}) {
  const [query, setQuery] = useState('')
  const filtered = useMemo(
    () => (query ? options.filter((o) => o.toLowerCase().includes(query.toLowerCase())) : options),
    [query, options],
  )
  const errId = useId()
  return (
    <Field>
      <Label className="label">Category</Label>
      <Combobox value={value || null} onChange={(v: string | null) => v && onChange(v)} onClose={() => setQuery('')}>
        <div className="relative">
          <ComboboxInput
            className="field pr-11"
            displayValue={(v: string | null) => v ?? ''}
            onChange={(e) => setQuery(e.target.value)}
            placeholder={options.length ? 'Search categories' : 'Loading categories'}
            aria-invalid={!!error}
            aria-describedby={error ? errId : undefined}
          />
          <ComboboxButton className="absolute inset-y-0 right-0 flex w-11 items-center justify-center text-muted hover:text-fg" aria-label="Show all categories">
            <ChevronDown className="h-5 w-5" aria-hidden="true" />
          </ComboboxButton>
        </div>
        <ComboboxOptions
          anchor="bottom start"
          className="z-40 mt-1.5 max-h-72 w-(--input-width) overflow-auto rounded-xl bg-field p-1.5 shadow-[0_12px_32px_rgba(0,0,0,0.6)] empty:invisible"
        >
          {filtered.length === 0 && <div className="px-3 py-2 text-muted">No category matches “{query}”.</div>}
          {filtered.map((o) => (
            <ComboboxOption key={o} value={o}
              className="group flex cursor-pointer items-center justify-between gap-2 rounded-lg px-3 py-2 text-fg data-focus:bg-line">
              <span>
                {o}
                {rare.includes(o) && <span className="ml-2 text-sm text-muted">few videos</span>}
              </span>
              <Check className="invisible h-4 w-4 group-data-selected:visible" aria-hidden="true" />
            </ComboboxOption>
          ))}
        </ComboboxOptions>
      </Combobox>
      <FieldError id={errId}>{error}</FieldError>
    </Field>
  )
}

/* ---------------------------------------------------------------- duration mm:ss with presets */
const DURATION_PRESETS = [5, 10, 15, 30]
export function DurationField({ value, onChange, error }: { value: string; onChange: (v: string) => void; error?: string }) {
  const id = useId()
  const [touched, setTouched] = useState(false)
  const seconds = parseDuration(value)
  return (
    <div>
      <label htmlFor={id} className="label">Duration</label>
      <div className="flex flex-wrap items-center gap-2">
        <input
          id={id} className="field w-32 tnum" inputMode="numeric" value={value}
          onChange={(e) => onChange(e.target.value)} onBlur={() => { setTouched(true); if (seconds) onChange(formatDuration(seconds)) }}
          placeholder="mm:ss" aria-invalid={!!error && touched} aria-describedby={`${id}-hint${error && touched ? ` ${id}-err` : ''}`}
        />
        <div role="group" aria-label="Duration presets" className="flex flex-wrap gap-1.5">
          {DURATION_PRESETS.map((m) => {
            const on = seconds === m * 60
            return (
              <button key={m} type="button" aria-pressed={on} onClick={() => onChange(`${m}:00`)} className={`seg ${on ? 'seg-on' : ''}`}>
                {m} min
              </button>
            )
          })}
        </div>
      </div>
      <p id={`${id}-hint`} className="hint mt-1.5">Minutes and seconds, like 12:30. Hours work too: 1:05:00.</p>
      <FieldError id={`${id}-err`}>{touched || !seconds ? error : undefined}</FieldError>
    </div>
  )
}

/* ---------------------------------------------------------------- subscribers: log slider + text */
const LOG_MIN = 3   // 1K
const LOG_MAX = 9   // 1B
export function SubscribersField({ value, text, onChange, error }: {
  value: number; text: string; onChange: (value: number, text: string) => void; error?: string
}) {
  const id = useId()
  const [touched, setTouched] = useState(false)
  const pos = Math.min(LOG_MAX, Math.max(LOG_MIN, Math.log10(Math.max(value, 1))))
  const fromSlider = (p: number) => {
    const raw = Math.pow(10, p)
    const step = Math.pow(10, Math.floor(Math.log10(raw)) - 1)   // two significant digits
    const n = Math.round(raw / step) * step
    onChange(n, compact(n))
  }
  return (
    <div>
      <label htmlFor={id} className="label">Subscribers</label>
      <div className="flex items-center gap-4">
        <input
          id={id} className="field w-32 tnum" value={text} inputMode="decimal" autoComplete="off"
          onChange={(e) => { const n = parseCount(e.target.value); onChange(n ?? value, e.target.value) }}
          onBlur={() => { setTouched(true); const n = parseCount(text); if (n !== null) onChange(n, compact(n)) }}
          aria-invalid={!!error && touched} aria-describedby={`${id}-hint${error && touched ? ` ${id}-err` : ''}`}
        />
        <input
          type="range" min={LOG_MIN} max={LOG_MAX} step={0.01} value={pos}
          onChange={(e) => fromSlider(parseFloat(e.target.value))}
          aria-label="Subscribers, logarithmic slider" aria-valuetext={`${int(value)} subscribers`}
          className="vp-range min-w-0 flex-1"
          style={{ ['--fill' as string]: `${((pos - LOG_MIN) / (LOG_MAX - LOG_MIN)) * 100}%` }}
        />
      </div>
      <div className="mt-1 flex justify-between pl-36 text-xs text-muted tnum" aria-hidden="true">
        <span>1K</span><span>100K</span><span>10M</span><span>1B</span>
      </div>
      <p id={`${id}-hint`} className="hint mt-1">Type 2M, 50K or an exact number.</p>
      <FieldError id={`${id}-err`}>{touched ? error : undefined}</FieldError>
    </div>
  )
}

/* ---------------------------------------------------------------- radio group styled as segments */
export function Segments<T extends string | number>({ legend, options, value, onChange, hint, children }: {
  legend: string; options: { value: T; label: string; long?: string }[]; value: T | null; onChange: (v: T) => void
  hint?: ReactNode; children?: ReactNode
}) {
  const name = useId()
  return (
    <fieldset>
      <legend className="label">{legend}</legend>
      <div className="flex flex-wrap gap-1.5">
        {options.map((o) => {
          const on = o.value === value
          return (
            <label key={String(o.value)} className={`seg has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-offset-2 has-[:focus-visible]:outline-white ${on ? 'seg-on' : ''}`}>
              <input type="radio" name={name} className="sr-only" checked={on} onChange={() => onChange(o.value)} />
              <span aria-hidden={o.long ? true : undefined}>{o.label}</span>
              {o.long && <span className="sr-only">{o.long}</span>}
            </label>
          )
        })}
        {children}
      </div>
      {hint && <div className="hint mt-1.5">{hint}</div>}
    </fieldset>
  )
}

/* ---------------------------------------------------------------- tags as removable chips */
export function TagsField({ tags, onChange }: { tags: string[]; onChange: (t: string[]) => void }) {
  const id = useId()
  const [draft, setDraft] = useState('')
  const add = (raw: string) => {
    const parts = raw.split(',').map((t) => t.trim()).filter(Boolean)
    if (!parts.length) return
    const next = [...tags]
    for (const p of parts) if (!next.some((t) => t.toLowerCase() === p.toLowerCase())) next.push(p)
    onChange(next)
    setDraft('')
  }
  const onKey = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.key === 'Enter' || e.key === ',') { e.preventDefault(); add(draft) }
    else if (e.key === 'Backspace' && !draft && tags.length) onChange(tags.slice(0, -1))
  }
  return (
    <div>
      <div className="flex items-baseline justify-between">
        <label htmlFor={id} className="label">Tags</label>
        <span className="text-sm text-muted tnum" aria-live="polite">{tags.length} {tags.length === 1 ? 'tag' : 'tags'}</span>
      </div>
      <div className="flex flex-wrap gap-1.5 rounded-lg bg-field p-2 focus-within:outline-2 focus-within:outline-offset-2 focus-within:outline-white">
        {tags.map((t, i) => (
          <span key={t + i} className="inline-flex items-center gap-1 rounded-full bg-line py-1 pl-3 pr-1 text-[15px]">
            {t}
            <button type="button" onClick={() => onChange(tags.filter((_, j) => j !== i))}
              className="flex h-7 w-7 items-center justify-center rounded-full text-muted hover:bg-page hover:text-fg"
              aria-label={`Remove tag ${t}`}>
              <X className="h-4 w-4" aria-hidden="true" />
            </button>
          </span>
        ))}
        <input
          id={id} value={draft} onChange={(e) => setDraft(e.target.value)} onKeyDown={onKey} onBlur={() => add(draft)}
          className="min-w-[10rem] flex-1 bg-transparent px-1.5 py-1 text-base text-fg outline-none placeholder:text-muted/70"
          placeholder={tags.length ? 'Add another tag' : 'Type a tag and press Enter'} aria-describedby={`${id}-hint`}
        />
      </div>
      <p id={`${id}-hint`} className="hint mt-1.5">Press Enter or a comma after each tag. The model only uses how many there are.</p>
    </div>
  )
}

/* ---------------------------------------------------------------- description with detected hashtags */
export function DescriptionField({ value, title, onChange, error }: { value: string; title: string; onChange: (v: string) => void; error?: string }) {
  const id = useId()
  const tags = findHashtags(value)
  const hashCount = (title + ' ' + value).split('#').length - 1
  return (
    <div>
      <div className="flex items-baseline justify-between">
        <label htmlFor={id} className="label">Description</label>
        <span className="text-sm text-muted tnum">{int(value.length)} characters</span>
      </div>
      <textarea
        id={id} rows={4} value={value} onChange={(e) => onChange(e.target.value)} className="field resize-y"
        placeholder="What the video is about. Add #hashtags if you use them."
        aria-invalid={!!error} aria-describedby={`${id}-tags${error ? ` ${id}-err` : ''}`}
      />
      <div id={`${id}-tags`} className="mt-2 flex flex-wrap items-center gap-1.5 text-[15px]" aria-live="polite">
        <Hash className="h-4 w-4 text-muted" aria-hidden="true" />
        {tags.length === 0 ? (
          <span className="text-muted">No hashtags found.</span>
        ) : (
          <>
            <span className="text-muted">Hashtags found:</span>
            {tags.map((t) => <span key={t} className="rounded-full bg-field px-2.5 py-0.5 text-fg">{t}</span>)}
          </>
        )}
        {hashCount !== tags.length && (
          <span className="text-muted">The model counts every # in the title and description: {hashCount}.</span>
        )}
      </div>
      <FieldError id={`${id}-err`}>{error}</FieldError>
    </div>
  )
}
