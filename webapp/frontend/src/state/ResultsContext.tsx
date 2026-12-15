import { createContext, useCallback, useContext, useEffect, useState, type ReactNode } from 'react'
import { api, type Results } from '../lib/api'

interface ResultsState { data: Results | null; error: boolean; reload: () => void }
const Ctx = createContext<ResultsState>({ data: null, error: false, reload: () => {} })

/** /api/results is loaded once and shared by every page. */
export function ResultsProvider({ children }: { children: ReactNode }) {
  const [data, setData] = useState<Results | null>(null)
  const [error, setError] = useState(false)
  const load = useCallback(() => {
    setError(false)
    api.results().then(setData).catch(() => setError(true))
  }, [])
  useEffect(load, [load])
  return <Ctx.Provider value={{ data, error, reload: load }}>{children}</Ctx.Provider>
}

export const useResults = () => useContext(Ctx)
