import { Database, Eraser, FlaskConical, Link2, Sigma, Wrench } from 'lucide-react'
import type { ReactNode } from 'react'
import { Link } from 'react-router-dom'
import BarRows, { type BarRow } from '../components/charts/BarRows'
import { ErrorBox } from '../components/result/ResultPanel'
import type { Results, Row } from '../lib/api'
import { compact, int, pct } from '../lib/format'
import { useResults } from '../state/ResultsContext'

const n = (r: Row, k: string) => r[k] as number
const f2 = (v: number) => v.toFixed(2)
const f3 = (v: number) => v.toFixed(3)
const longDate = (iso: string) => new Date(iso + 'T12:00:00').toLocaleDateString('en-GB', { day: 'numeric', month: 'long', year: 'numeric' })

function Section({ id, kicker, title, children }: { id: string; kicker?: string; title: ReactNode; children: ReactNode }) {
  return (
    <section aria-labelledby={id} className="mt-20">
      {kicker && <p className="text-[15px] font-semibold uppercase tracking-[0.08em] text-muted">{kicker}</p>}
      <h2 id={id} className="h-section mt-1 max-w-4xl">{title}</h2>
      <div className="mt-6">{children}</div>
    </section>
  )
}

function ChartBlock({ title, children, note }: { title: string; children: ReactNode; note?: ReactNode }) {
  return (
    <div className="rounded-2xl bg-panel p-5 md:p-7">
      <h3 className="max-w-3xl text-xl font-semibold leading-snug">{title}</h3>
      <div className="mt-5">{children}</div>
      {note && <p className="mt-4 text-[15px] text-muted">{note}</p>}
    </div>
  )
}

function Stat({ value, label }: { value: string; label: string }) {
  return (
    <div>
      <p className="text-5xl font-semibold tracking-tight tnum md:text-6xl">{value}</p>
      <p className="mt-1 text-muted">{label}</p>
    </div>
  )
}

function ModelTable({ rows, chosen, cols, caption, baseline }: {
  rows: Row[]; chosen: string; cols: { key: string; label: string; better: 'high' | 'low' }[]; caption: string; baseline: string
}) {
  const best = Object.fromEntries(cols.map((c) => {
    const vals = rows.filter((r) => r.model !== baseline).map((r) => n(r, c.key))
    return [c.key, c.better === 'high' ? Math.max(...vals) : Math.min(...vals)]
  }))
  return (
    <div className="overflow-x-auto rounded-2xl bg-panel">
      <table className="w-full min-w-[720px] text-left text-[15px] tnum">
        <caption className="px-5 pt-5 text-left text-[15px] text-muted md:px-7">{caption}</caption>
        <thead>
          <tr className="text-sm text-muted">
            <th scope="col" className="px-5 py-3 font-medium md:pl-7">Model</th>
            {cols.map((c) => <th key={c.key} scope="col" className="px-3 py-3 text-right font-medium">{c.label}</th>)}
            <th scope="col" className="px-3 py-3 text-right font-medium md:pr-7">Mean rank</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => {
            const isChosen = r.model === chosen
            return (
              <tr key={String(r.model)} className={`border-t border-line ${isChosen ? 'bg-field' : ''}`}>
                <th scope="row" className={`px-5 py-3 md:pl-7 ${isChosen ? 'font-semibold text-fg' : 'font-normal text-muted'}`}>
                  {String(r.model)}
                  {isChosen && <span className="ml-2 rounded-full bg-fg px-2 py-0.5 text-xs font-semibold text-page">Chosen</span>}
                </th>
                {cols.map((c) => (
                  <td key={c.key} className={`px-3 py-3 text-right ${n(r, c.key) === best[c.key] && r.model !== baseline ? 'font-semibold text-fg underline decoration-2 underline-offset-4' : isChosen ? 'text-fg' : 'text-muted'}`}>
                    {f3(n(r, c.key))}
                  </td>
                ))}
                <td className={`px-3 py-3 text-right md:pr-7 ${isChosen ? 'font-semibold text-fg' : 'text-muted'}`}>
                  {r['Mean rank'] === null ? '–' : (r['Mean rank'] as number).toFixed(2)}
                </td>
              </tr>
            )
          })}
        </tbody>
      </table>
      <p className="px-5 pb-5 pt-3 text-sm text-muted md:px-7">Underlined: best value in the column. Mean rank: the notebook's selection rule, the average rank over four criteria from cross-validation and validation (1 = best).</p>
    </div>
  )
}

function Story({ d }: { d: Results }) {
  const ds = d.dataset
  const reg = d.regression.rows, clf = d.classification.rows
  const train = ds.splits.find((s) => s.split === 'train')!
  const val = ds.splits.find((s) => s.split === 'validation')!
  const test = ds.splits.find((s) => s.split === 'test')!
  const lasso = reg.find((r) => r.model === d.regression.chosen)!
  const logit = clf.find((r) => r.model === d.classification.chosen)!

  // chart 1: random split vs new channels (regression)
  const regModels = reg.filter((r) => r.model !== 'Baseline (mean)')
  const biggestDrop = [...regModels].sort((a, b) => (n(b, 'CV R2 (random)') - n(b, 'CV R2 (channel)')) - (n(a, 'CV R2 (random)') - n(a, 'CV R2 (channel)')))[0]
  const bestRandom = [...regModels].sort((a, b) => n(b, 'CV R2 (random)') - n(a, 'CV R2 (random)'))[0]
  const regRows: BarRow[] = [...regModels].sort((a, b) => n(b, 'CV R2 (channel)') - n(a, 'CV R2 (channel)')).map((r) => ({
    label: String(r.model), highlight: r.model === d.regression.chosen, note: r.model === d.regression.chosen ? 'Chosen' : undefined,
    values: { random: n(r, 'CV R2 (random)'), channel: n(r, 'CV R2 (channel)') },
  }))
  const regTitle = bestRandom.model === biggestDrop.model
    ? `${bestRandom.model} looks best on a random split (R² ${f2(n(bestRandom, 'CV R2 (random)'))}) but falls to ${f2(n(bestRandom, 'CV R2 (channel)'))} on new channels`
    : `${biggestDrop.model} loses the most on new channels: R² ${f2(n(biggestDrop, 'CV R2 (random)'))} to ${f2(n(biggestDrop, 'CV R2 (channel)'))}`

  const clfModels = clf.filter((r) => r.model !== 'Baseline (always not popular)')
  const clfBestRandom = [...clfModels].sort((a, b) => n(b, 'CV PR-AUC (random)') - n(a, 'CV PR-AUC (random)'))[0]
  const clfRows: BarRow[] = [...clfModels].sort((a, b) => n(b, 'Val ROC-AUC') - n(a, 'Val ROC-AUC')).map((r) => ({
    label: String(r.model), highlight: r.model === d.classification.chosen, note: r.model === d.classification.chosen ? 'Chosen' : undefined,
    values: { roc: n(r, 'Val ROC-AUC'), f1: n(r, 'Val F1') },
  }))
  const clfTop = [...clfModels].sort((a, b) => n(b, 'Val ROC-AUC') - n(a, 'Val ROC-AUC'))[0]

  // final test
  const ft = Object.fromEntries(d.final_test.map((r) => [String(r.Model), r]))
  const testLasso = ft['Lasso'], testBase = ft['Baseline (mean)']
  const testLogit = d.final_test.find((r) => String(r.Model).startsWith('Logistic Regression'))!

  // robustness
  const rb = d.robustness
  const robustRows: BarRow[] = rb.map((r) => ({ label: String(r.split), values: { r2: n(r, 'R2 mean'), roc: n(r, 'ROC-AUC mean') } }))
  const chan = rb.find((r) => String(r.split).startsWith('Channel'))!

  // coefficients
  const coefs = d.model.lasso_coefficients.filter((c) => c.coefficient !== 0).sort((a, b) => b.coefficient - a.coefficient)
  const pos = coefs.filter((c) => c.coefficient > 0), neg = [...coefs].reverse().filter((c) => c.coefficient < 0)
  const coefRows: BarRow[] = coefs.map((c) => ({ label: c.label, values: { [c.coefficient > 0 ? 'up' : 'down']: c.coefficient } }))
  const coefMax = Math.max(...coefs.map((c) => Math.abs(c.coefficient)))

  // misses by channel (residual = log actual - log predicted)
  const errs = d.test_errors_by_channel.filter((e) => e.videos >= 5)
  const over = errs.slice(0, 4), under = errs.slice(-3).reverse()
  const missRows: BarRow[] = [...over, ...under].map((e) => ({ label: `${e.channel} (${e.videos})`, values: { r: e.mean_residual_log } }))
  const times = (v: number) => {
    const t = Math.exp(Math.abs(v))
    return `${t >= 10 ? int(t) : t.toFixed(1)}× ${v < 0 ? 'fewer' : 'more'}`
  }
  const missMax = Math.max(...missRows.map((r) => Math.abs(r.values.r as number)))

  return (
    <>
      <Section id="question" kicker="The question" title="Given a video and its channel, can we predict how many views it gets, and whether it becomes popular?">
        <p className="max-w-3xl text-lg text-muted">
          Two models answer two versions of the question. A regression model predicts the number of views. A classifier predicts
          whether a video is “popular”: at least {int(d.model.popular_threshold_views_per_day)} views per day, the top 20% of the training videos.
        </p>
        <div className="mt-10 grid grid-cols-2 gap-x-6 gap-y-8 md:grid-cols-4">
          <Stat value={int(ds.videos)} label="videos, scraped by hand" />
          <Stat value={int(ds.channels)} label="channels" />
          <Stat value={String(ds.categories)} label="categories" />
          <Stat value={String(ds.n_features)} label="features per video" />
        </div>
        <p className="mt-8 max-w-3xl text-muted">
          Collected from public YouTube pages on {ds.scrape_dates.map(longDate).join(' and ')}. Videos were published between{' '}
          {longDate(ds.first_publish)} and {longDate(ds.last_publish)}; {pct(ds.share_published_2026)} of them in 2026.
        </p>
      </Section>

      <Section id="steps" kicker="The steps" title="From web pages to a prediction in five steps">
        <ol className="grid gap-x-8 gap-y-8 md:grid-cols-2 lg:grid-cols-5">
          {[
            { icon: Database, t: 'Collect', b: `${int(ds.raw_videos)} videos scraped with requests and BeautifulSoup, following robots.txt and pausing 2 to 4 seconds between requests.` },
            { icon: Eraser, t: 'Clean', b: `Text such as “67 million views” turned into numbers. ${ds.removed_in_cleaning} invalid videos removed, leaving ${int(ds.videos)}.` },
            { icon: Wrench, t: 'Build features', b: `${ds.n_features} features: log duration, age and subscribers, six title features, tags, description length, hashtags, weekday, month and category.` },
            { icon: Sigma, t: 'Train', b: `${regModels.length} regression and ${clfModels.length} classification models, plus a baseline for each, tuned with grid search and 5-fold cross-validation grouped by channel.` },
            { icon: FlaskConical, t: 'Test', b: `Once, at the end, on ${test.videos} videos from ${test.channels} channels the models had never seen.` },
          ].map(({ icon: Icon, t, b }, i) => (
            <li key={t} className="relative">
              <span className="flex items-center gap-3">
                <span className="flex h-10 w-10 items-center justify-center rounded-full bg-field"><Icon className="h-5 w-5" aria-hidden="true" /></span>
                <span className="text-sm font-semibold text-muted tnum">Step {i + 1}</span>
              </span>
              <h3 className="mt-3 text-xl font-semibold">{t}</h3>
              <p className="mt-1 text-muted">{b}</p>
            </li>
          ))}
        </ol>
      </Section>

      <Section id="channel" kicker="The key finding" title={`The channel explains ${pct(ds.channel_explains_share)} of the variation in views`}>
        <div className="space-y-8">
          <div className="grid gap-x-8 gap-y-4 text-lg text-muted md:grid-cols-2">
            <p>
              Videos of the same channel get similar views. With a random split, the same channels appear in training and testing,
              and a model can simply recognise them. Its score then looks better than it would be for a new channel.
            </p>
            <p>
              So every model was tuned and compared on channels it had not seen. The data was split by channel: {int(train.videos)} training videos
              from {train.channels} channels, {int(val.videos)} validation videos from {val.channels} channels and {int(test.videos)} test videos
              from {test.channels} channels. No channel appears in two sets.
            </p>
          </div>
          <ChartBlock title={regTitle}
            note="Cross-validated R² of every regression model. Higher is better. The flexible models gain the most from recognising channels.">
            <BarRows rows={regRows} domain={[0, 0.8]} format={f2} series={[
              { key: 'random', label: 'Random split (channels shared)', color: '#555555', highlightColor: '#8A8A8A' },
              { key: 'channel', label: 'New channels', color: '#AAAAAA', highlightColor: '#FFFFFF' },
            ]} />
          </ChartBlock>
        </div>
      </Section>

      <Section id="compare-models" kicker="The models" title="All models, compared on channels they had not seen">
        <div className="space-y-6">
          <ModelTable rows={reg} chosen={d.regression.chosen} baseline="Baseline (mean)"
            caption="Regression: predicting log(1 + views). Cross-validation on the training channels and scores on the validation channels."
            cols={[
              { key: 'CV R2 (random)', label: 'CV R² random', better: 'high' },
              { key: 'CV R2 (channel)', label: 'CV R² new channels', better: 'high' },
              { key: 'CV RMSE (channel)', label: 'CV RMSE new channels', better: 'low' },
              { key: 'Val RMSE', label: 'Validation RMSE', better: 'low' },
              { key: 'Val R2', label: 'Validation R²', better: 'high' },
            ]} />
          <ChartBlock
            title={`${clfTop.model} separates popular videos best on the validation channels (ROC-AUC ${f3(n(clfTop, 'Val ROC-AUC'))})`}
            note={`${clfBestRandom.model} has the best PR-AUC on a random split (${f3(n(clfBestRandom, 'CV PR-AUC (random)'))}), but not on new channels.`}>
            <BarRows rows={clfRows} domain={[0, 1]} format={f3} series={[
              { key: 'roc', label: 'Validation ROC-AUC', color: '#AAAAAA', highlightColor: '#FFFFFF' },
              { key: 'f1', label: 'Validation F1', color: '#555555', highlightColor: '#8A8A8A' },
            ]} />
          </ChartBlock>
          <ModelTable rows={clf} chosen={d.classification.chosen} baseline="Baseline (always not popular)"
            caption="Classification: popular or not. Cross-validation on the training channels and scores on the validation channels."
            cols={[
              { key: 'CV PR-AUC (random)', label: 'CV PR-AUC random', better: 'high' },
              { key: 'CV PR-AUC (channel)', label: 'CV PR-AUC new channels', better: 'high' },
              { key: 'Val PR-AUC', label: 'Validation PR-AUC', better: 'high' },
              { key: 'Val ROC-AUC', label: 'Validation ROC-AUC', better: 'high' },
              { key: 'Val F1', label: 'Validation F1', better: 'high' },
            ]} />
        </div>
      </Section>

      <Section id="test" kicker="The final test" title={`On ${test.channels} channels it never saw, Lasso explains ${pct(n(testLasso, 'R2'))} of the variation; the baseline explains none`}>
        <div className="grid gap-x-6 gap-y-8 md:grid-cols-2 lg:grid-cols-4">
          <Stat value={f3(n(testLasso, 'R2'))} label={`Lasso R² (baseline ${f3(n(testBase, 'R2'))})`} />
          <Stat value={f3(n(testLasso, 'RMSE'))} label={`Lasso RMSE in log views (baseline ${f3(n(testBase, 'RMSE'))})`} />
          <Stat value={f3(n(testLogit, 'ROC-AUC'))} label="Logistic Regression ROC-AUC" />
          <Stat value={f3(n(testLogit, 'PR-AUC'))} label={`Logistic Regression PR-AUC (random guessing ${f3(test.popular_share)})`} />
        </div>
        <p className="mt-8 max-w-3xl text-muted">
          Logistic Regression at the 0.56 threshold: F1 {f3(n(testLogit, 'F1'))}, accuracy {f3(n(testLogit, 'Accuracy'))}.
          The test set is the hardest of the channel splits: only {pct(test.popular_share)} of its videos are popular, against {pct(train.popular_share)} in training.
          Test scores exist only for the two chosen models and the baseline, because the test channels were used once, at the very end.
        </p>
        <div className="mt-8">
          <ChartBlock
            title={`Scores drop when the channels are new: R² ${f2(n(rb[0], 'R2 mean'))} on a random split, ${f2(n(chan, 'R2 mean'))} on new channels, ${f2(n(rb[2], 'R2 mean'))} on the newest videos`}
            note={`New channels: average of 20 different channel splits. Across them Lasso's R² ranged from ${f2(n(chan, 'R2 min'))} to ${f2(n(chan, 'R2 max'))}, so the score depends a lot on which channels are tested.`}>
            <BarRows rows={robustRows} domain={[0, 1]} format={f3} series={[
              { key: 'r2', label: 'Lasso R²', color: '#FFFFFF' },
              { key: 'roc', label: 'Logistic Regression ROC-AUC', color: '#AAAAAA' },
            ]} />
          </ChartBlock>
        </div>
      </Section>

      <Section id="why" kicker="The choice" title="Why Lasso and Logistic Regression">
        <div className="grid gap-8 md:grid-cols-2">
          <div>
            <h3 className="text-xl font-semibold">Lasso for views</h3>
            <ul className="mt-3 list-disc space-y-2 pl-5 text-muted marker:text-line">
              <li>Best mean rank ({(lasso['Mean rank'] as number).toFixed(2)}) over the four selection criteria: R² and RMSE on new channels in cross-validation, and on the validation channels.</li>
              <li>Cross-validated R² of {f3(n(lasso, 'CV R2 (channel)'))} on new channels, close to the best ({f3(Math.max(...regModels.map((r) => n(r, 'CV R2 (channel)'))))}), with a validation RMSE of {f3(n(lasso, 'Val RMSE'))}.</li>
              <li>It keeps only the useful features: the final model sets {d.model.lasso_zero_coefficients} of its {d.model.lasso_coefficients.length} coefficients to zero.</li>
              <li>One coefficient per feature, so every prediction can be explained. That is what the factors on the first page show.</li>
            </ul>
          </div>
          <div>
            <h3 className="text-xl font-semibold">Logistic Regression for popularity</h3>
            <ul className="mt-3 list-disc space-y-2 pl-5 text-muted marker:text-line">
              <li>Best mean rank ({(logit['Mean rank'] as number).toFixed(2)}) of the {clfModels.length} classifiers.</li>
              <li>Highest validation ROC-AUC ({f3(n(logit, 'Val ROC-AUC'))}) and F1 ({f3(n(logit, 'Val F1'))}).</li>
              <li>Class weights balance the 20% popular videos, and the decision threshold of {d.model.decision_threshold} was tuned on the validation channels.</li>
              <li>Much faster and easier to read than the ensembles that scored close to it.</li>
            </ul>
          </div>
        </div>
        <div className="mt-10 grid gap-6 lg:grid-cols-2">
          <ChartBlock
            title={`${pos[0]?.label} and ${pos[1]?.label.toLowerCase()} push views up the most; ${neg[0]?.label.toLowerCase()} pulls them down the most`}
            note="Lasso coefficients for a one standard deviation increase, on the log(1 + views) scale. Red raises the prediction, grey lowers it. Features at zero are not shown.">
            <BarRows rows={coefRows} domain={[-coefMax * 1.15, coefMax * 1.15]} format={(v) => (v > 0 ? '+' : '') + f2(v)} series={[
              { key: 'up', label: 'Raises', color: '#FF0033' },
              { key: 'down', label: 'Lowers', color: '#8A8A8A' },
            ]} />
          </ChartBlock>
          <ChartBlock
            title={`The biggest misses are whole channels: ${over[0]?.channel} got ${times(over[0]?.mean_residual_log ?? 0)} views than predicted`}
            note="Average error per test channel (number of test videos in brackets). The model knows how big a channel is, but not how engaged its audience is.">
            <BarRows rows={missRows} domain={[-missMax * 1.6, missMax * 1.6]} format={times} series={[
              { key: 'r', label: 'Actual compared with predicted', color: '#AAAAAA' },
            ]} />
          </ChartBlock>
        </div>
      </Section>

      <Section id="limits" kicker="The limits" title="What this model cannot know">
        <ul className="grid gap-x-8 gap-y-6 md:grid-cols-2">
          {[
            ['A small dataset', `${int(ds.videos)} videos, and the final models learned from ${int(d.model.training_videos)} of them. A few channels can move the scores a lot.`],
            ['A limited set of channels', `${ds.channels} channels, chosen by hand and through YouTube's recommendations. Mostly large channels (median ${compact(ds.median_subscribers)} subscribers) and recent videos.`],
            ['No thumbnail or video quality', 'The model sees numbers about the title, tags and channel. It cannot see the thumbnail, the content, or how well the video is made.'],
            ['Subscribers at scraping time', 'Subscribers were counted on the scraping day, not on the day the video was published.'],
          ].map(([t, b]) => (
            <li key={t}>
              <h3 className="text-xl font-semibold">{t}</h3>
              <p className="mt-1 text-muted">{b}</p>
            </li>
          ))}
        </ul>
        <div className="mt-12 flex flex-wrap gap-3">
          <Link to="/" className="btn-primary">Test your video</Link>
          <Link to="/explore" className="btn-secondary"><Link2 className="h-4 w-4" aria-hidden="true" />Explore the data</Link>
        </div>
      </Section>
    </>
  )
}

export default function HowItWorks() {
  const { data, error, reload } = useResults()
  return (
    <div className="mx-auto max-w-[1280px] px-4 md:px-6 lg:px-8">
      <header className="pt-8 md:pt-12">
        <h1 className="text-[34px] font-semibold leading-tight tracking-tight md:text-5xl">How it works</h1>
        <p className="mt-2 max-w-3xl text-lg text-muted md:text-xl">The machine learning behind the prediction, told with the project's real results.</p>
      </header>
      {error && <div className="mt-8"><ErrorBox onRetry={reload} message="We couldn't load the project results. Try again." /></div>}
      {!data && !error && (
        <div className="mt-12 space-y-4" aria-label="Loading">
          {[0, 1, 2].map((i) => <div key={i} className="h-40 animate-pulse rounded-2xl bg-panel motion-reduce:animate-none" />)}
        </div>
      )}
      {data && <Story d={data} />}
    </div>
  )
}
