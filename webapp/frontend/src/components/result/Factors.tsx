import { ArrowDown, ArrowUp, ChevronDown, Minus } from 'lucide-react'
import { useState } from 'react'
import type { Explanation, Factor, Prediction } from '../../lib/api'
import { num } from '../../lib/format'
import { Segments } from '../form/Fields'

const effectText = (f: Factor, unit: string) => {
  if (!f.used) return '–'
  const e = f.effect
  const s = e >= 10 || e < 0.1 ? e.toFixed(1) : e.toFixed(2)
  return `×${s}${unit === '× odds' ? ' odds' : ''}`
}

function FactorRow({ f, max, unit }: { f: Factor; max: number; unit: string }) {
  const Icon = f.direction === 'raises' ? ArrowUp : f.direction === 'lowers' ? ArrowDown : Minus
  const color = f.direction === 'raises' ? 'text-accent' : f.direction === 'lowers' ? 'text-down' : 'text-muted'
  const bar = f.direction === 'raises' ? 'bg-accent' : 'bg-down'
  const share = max > 0 ? Math.min(1, Math.abs(f.contribution) / max) : 0
  return (
    <li className="grid grid-cols-[28px_1fr_auto] items-start gap-x-3 gap-y-1.5 py-3.5">
      <span className={`flex h-7 w-7 items-center justify-center rounded-full bg-field ${color}`}>
        <Icon className="h-4 w-4" strokeWidth={2.5} aria-hidden="true" />
        <span className="sr-only">{f.direction === 'raises' ? 'Raised' : f.direction === 'lowers' ? 'Lowered' : 'No effect'}:</span>
      </span>
      <span className={`pt-0.5 ${f.used ? 'text-fg' : 'text-muted'}`}>{f.text}</span>
      <span className={`pt-0.5 text-right font-semibold tnum ${f.used ? 'text-fg' : 'text-muted'}`}>{effectText(f, unit)}</span>
      {f.used && f.direction !== 'neutral' && (
        <span className="col-start-2 col-end-4 block h-1.5 rounded-full bg-field" aria-hidden="true">
          <span className={`block h-full rounded-full ${bar} transition-[width] duration-300`} style={{ width: `${Math.max(2, share * 100)}%` }} />
        </span>
      )}
    </li>
  )
}

export default function Factors({ prediction }: { prediction: Prediction }) {
  const [model, setModel] = useState<'views' | 'popularity'>('views')
  const [all, setAll] = useState(false)
  const ex: Explanation = prediction.explanations[model]
  const used = ex.factors.filter((f) => f.used && f.direction !== 'neutral')
  const shown = all ? ex.factors : used.slice(0, 5)
  const max = Math.max(...ex.factors.map((f) => Math.abs(f.contribution)))
  const ignored = ex.factors.filter((f) => !f.used).length

  return (
    <div>
      <Segments
        legend="Explain"
        value={model}
        onChange={(v) => setModel(v)}
        options={[
          { value: 'views', label: 'Views model (Lasso)' },
          { value: 'popularity', label: 'Popularity model (Logistic Regression)' },
        ]}
      />
      <h3 className="mt-6 text-lg font-semibold">
        {all ? 'All factors' : `Top ${Math.min(5, used.length)} factors`} for {model === 'views' ? 'the predicted views' : 'the chance of being popular'}
      </h3>
      <ul className="mt-1 divide-y divide-line">
        {shown.map((f) => <FactorRow key={f.feature} f={f} max={max} unit={ex.effect_unit} />)}
      </ul>
      <button type="button" className="btn-ghost mt-2 -ml-3" aria-expanded={all} onClick={() => setAll((a) => !a)}>
        <ChevronDown className={`h-4 w-4 transition-transform ${all ? 'rotate-180' : ''}`} aria-hidden="true" />
        {all ? 'Show top 5 only' : `Show all ${ex.factors.length} factors`}
      </button>

      <div className="mt-4 space-y-2 text-[15px] text-muted">
        <p>
          {model === 'views'
            ? `The views model predicts log(1 + views), so each factor multiplies the estimate: ×1.50 means 1.5 times what an average video in our data would get on that factor.`
            : `The popularity model works on the log-odds of being popular, so each factor multiplies the odds: ×1.50 odds means the odds of being popular are 1.5 times higher.`}
          {ignored > 0 && ` This model ignores ${ignored} of the ${ex.factors.length} factors.`}
        </p>
        <p className="font-medium text-fg">These are patterns in the data, not guaranteed causes.</p>
      </div>

      <details className="group mt-5 rounded-xl bg-field">
        <summary className="flex cursor-pointer list-none items-center gap-2 rounded-xl px-4 py-3 font-semibold [&::-webkit-details-marker]:hidden">
          <ChevronDown className="h-4 w-4 transition-transform group-open:rotate-180" aria-hidden="true" />
          Raw values
        </summary>
        <div className="overflow-x-auto px-4 pb-4">
          <table className="w-full min-w-[640px] text-left text-[15px] tnum">
            <caption className="mb-2 text-left text-sm text-muted">
              Contribution = coefficient × scaled value, on the {ex.scale} scale. Intercept {num(ex.intercept)}.
              Effect = e<sup>contribution</sup>.
            </caption>
            <thead className="text-sm text-muted">
              <tr>
                <th scope="col" className="py-2 pr-3 font-medium">Factor</th>
                <th scope="col" className="py-2 pr-3 font-medium">Your value</th>
                <th scope="col" className="py-2 pr-3 text-right font-medium">Scaled value</th>
                <th scope="col" className="py-2 pr-3 text-right font-medium">Coefficient</th>
                <th scope="col" className="py-2 pr-3 text-right font-medium">Contribution</th>
                <th scope="col" className="py-2 text-right font-medium">Effect</th>
              </tr>
            </thead>
            <tbody>
              {ex.factors.map((f) => (
                <tr key={f.feature} className="border-t border-line">
                  <th scope="row" className="py-2 pr-3 font-medium">{f.label}</th>
                  <td className="py-2 pr-3 text-muted">{f.value}</td>
                  <td className="py-2 pr-3 text-right">{f.scaled_value === null ? '–' : num(f.scaled_value)}</td>
                  <td className="py-2 pr-3 text-right">{num(f.coefficient)}</td>
                  <td className="py-2 pr-3 text-right">{f.contribution >= 0 ? '+' : ''}{num(f.contribution)}</td>
                  <td className="py-2 text-right">{f.effect.toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </div>
  )
}
