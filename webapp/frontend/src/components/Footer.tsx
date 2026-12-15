import { useResults } from '../state/ResultsContext'
import { LogoMark } from './Logo'

const longDate = (iso: string) =>
  new Date(iso + 'T12:00:00').toLocaleDateString('en-GB', { day: 'numeric', month: 'long', year: 'numeric' })

export default function Footer() {
  const { data } = useResults()
  const dates = data?.dataset.scrape_dates.map(longDate)
  return (
    <footer className="mt-24 bg-panel">
      <div className="mx-auto flex max-w-[1280px] flex-col gap-4 px-4 py-10 text-[15px] text-muted md:flex-row md:items-start md:justify-between md:px-6 lg:px-8">
        <div className="flex items-start gap-3">
          <LogoMark className="mt-0.5 h-6 w-6 shrink-0" />
          <div>
            <p className="font-semibold text-fg">YouTube Views Predictor</p>
            <p>Machine learning final project by Seryozha Hayrapetyan, French University in Armenia.</p>
            {dates && <p>Data scraped from public YouTube pages on {dates.join(' and ')}.</p>}
          </div>
        </div>
        <div className="flex flex-col gap-1 md:items-end md:text-right">
          <a
            href="https://github.com/Sergwerty/youtube-views-prediction-ml"
            target="_blank"
            rel="noreferrer"
            className="font-medium text-fg underline decoration-1 underline-offset-4 hover:text-accent"
          >
            Code, data and notebook on GitHub
          </a>
          <p className="font-medium text-fg">Student project. Not affiliated with YouTube.</p>
        </div>
      </div>
    </footer>
  )
}
