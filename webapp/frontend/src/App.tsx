import { lazy, Suspense, useEffect } from 'react'
import { Route, Routes, useLocation } from 'react-router-dom'
import Footer from './components/Footer'
import Header from './components/Header'
import NotFound from './pages/NotFound'
import TestVideo from './pages/TestVideo'
import { PredictorProvider } from './state/PredictorContext'
import { ResultsProvider } from './state/ResultsContext'

const HowItWorks = lazy(() => import('./pages/HowItWorks'))
const ExploreData = lazy(() => import('./pages/ExploreData'))

const TITLES: Record<string, string> = {
  '/': 'Test your video',
  '/how-it-works': 'How it works',
  '/explore': 'Explore data',
}

export default function App() {
  const { pathname } = useLocation()
  useEffect(() => {
    document.title = `${TITLES[pathname] ?? 'Page not found'} · YouTube Views Predictor`
    window.scrollTo(0, 0)
  }, [pathname])

  return (
    <ResultsProvider>
      <PredictorProvider>
        <a href="#main" className="sr-only focus:not-sr-only focus:fixed focus:left-3 focus:top-3 focus:z-50 focus:rounded-lg focus:bg-fg focus:px-4 focus:py-2 focus:text-page">
          Skip to content
        </a>
        <div className="flex min-h-dvh flex-col">
          <Header />
          <main id="main" className="flex-1">
            <Suspense fallback={<div className="mx-auto h-[60vh] max-w-[1280px]" aria-busy="true" />}>
            <Routes>
              <Route path="/" element={<TestVideo />} />
              <Route path="/how-it-works" element={<HowItWorks />} />
              <Route path="/explore" element={<ExploreData />} />
              <Route path="*" element={<NotFound />} />
            </Routes>
            </Suspense>
          </main>
          <Footer />
        </div>
      </PredictorProvider>
    </ResultsProvider>
  )
}
